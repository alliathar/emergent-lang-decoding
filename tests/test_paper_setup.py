"""The paper's agents and learning (Lazaridou et al. 2018): encoders, LSTMs, 0/1-reward REINFORCE."""

import shutil

import numpy as np
import pytest
import torch

import train
from data import visa
from eval import metrics
from models.listener import Listener
from models.speaker import Speaker
from models.vision import PaperConvEncoder, build_encoder

HAVE_VISA = any(visa.DEFAULT_DIR.glob("*_structured_final*.xml"))
needs_visa = pytest.mark.skipif(not HAVE_VISA, reason="VisA XML files not in data/raw/visa/")


# --- encoders and agents ---------------------------------------------------

@pytest.mark.parametrize("size", [64, 124])
def test_paper_cnn_output_shape(size):
    encoder = PaperConvEncoder(out_dim=50, image_size=size).eval()
    assert encoder(torch.rand(2, 3, 3, size, size)).shape == (2, 3, 50)  # keeps leading dims
    assert sum(isinstance(m, torch.nn.Conv2d) for m in encoder.modules()) == 8


def test_mlp_encoder_is_one_sigmoid_layer():
    encoder = build_encoder("mlp", 50, (626,))
    out = encoder(torch.rand(4, 626))
    assert out.shape == (4, 50) and (out > 0).all() and (out < 1).all()
    with pytest.raises(ValueError):
        build_encoder("mlp", 50, (3, 64, 64))


@pytest.mark.parametrize("encoder,shape", [("mlp", (626,)), ("paper", (3, 64, 64)), ("small", (3, 124, 124))])
def test_lstm_agents_on_each_input(encoder, shape):
    speaker = Speaker(100, 5, 50, 50, "paper", rnn="lstm", encoder=encoder, input_shape=shape)
    listener = Listener(100, 50, 50, rnn="lstm", encoder=encoder, input_shape=shape)
    msg = speaker(torch.rand(4, *shape))
    assert msg.symbols.shape == (4, 5) and msg.symbols.max() < 100
    assert listener(msg.onehots, torch.rand(4, 3, *shape)).shape == (4, 3)


# --- learning ---------------------------------------------------------------

@needs_visa
@pytest.mark.parametrize("use_baseline", [False, True])
def test_paper_mode_trains_both_agents_by_reinforce(use_baseline):
    config = train.load_config(train.PROJECT_ROOT / "configs" / "paper_visa.yaml", {"use_baseline": use_baseline})
    splits = train.build_splits(config)
    speaker, listener = train.build_agents(config, tuple(splits["train"].images.shape[1:]))
    optimizer = train.build_optimizer(config, [*speaker.parameters(), *listener.parameters()])
    assert isinstance(optimizer, torch.optim.RMSprop)
    before = [p.detach().clone() for p in (speaker.out.weight, listener.to_feature.weight)]
    rng = np.random.default_rng(0)
    baseline = None
    for _ in range(5):
        _, baseline = train.train_step(speaker, listener, optimizer, splits["train"], config, rng, baseline)
    # Without a baseline nothing is tracked; with one, it is a running mean reward in [0, 1].
    assert (baseline is None) == (not use_baseline)
    assert baseline is None or 0.0 <= baseline <= 1.0
    after = (speaker.out.weight, listener.to_feature.weight)
    assert all(not torch.equal(b, a) for b, a in zip(before, after))


def test_paper_mode_reinforce_learns_an_easy_game():
    """K=2, V=10, one-symbol messages: plain REINFORCE on the 0/1 reward should clearly beat chance."""
    if not HAVE_VISA:
        pytest.skip("VisA XML files not in data/raw/visa/")
    over = dict(n_candidates=2, vocab_size=10, msg_len=1, use_baseline=True, optimizer="adam", lr=1e-3)
    config = train.load_config(train.PROJECT_ROOT / "configs" / "paper_visa.yaml", over)
    train.set_seed(0)
    splits = train.build_splits(config)
    speaker, listener = train.build_agents(config, tuple(splits["train"].images.shape[1:]))
    optimizer = train.build_optimizer(config, [*speaker.parameters(), *listener.parameters()])
    rng, baseline = np.random.default_rng(0), None
    for _ in range(1500):
        _, baseline = train.train_step(speaker, listener, optimizer, splits["train"], config, rng, baseline)
    games = splits["train"].sample_games(1000, 2, False, np.random.default_rng(1))
    assert metrics.play(speaker, listener, splits["train"], *games)["acc"] > 0.6


# --- data ---------------------------------------------------------------------

@needs_visa
def test_visa_filtering_and_splits():
    splits = visa.build_splits(n_test=100, n_chimeras=50, seed=0)
    train_split, test = splits["train"], splits["test"]
    assert len(train_split) + len(test) == 487 and len(test) == 100
    assert train_split.images.shape[1] == 626 and train_split.value_scale == 1.0
    names = {r["concept"] for r in train_split.item_info}
    assert not names & {r["concept"] for r in test.item_info}       # unseen test concepts
    assert not any("_(" in n for n in names) and "bat" not in names  # homonyms dropped
    for kind in ("unigram_chimera", "uniform_chimera"):
        assert len(splits[kind]) == 50 and splits[kind].attrs.sum(axis=1).min() >= 1
    again = visa.build_splits(n_test=100, n_chimeras=50, seed=0)
    assert all(torch.equal(splits[k].images, again[k].images) for k in splits)


# --- metrics ------------------------------------------------------------------

def test_cosine_topsim_and_permutation_test():
    rng = np.random.default_rng(0)
    vectors = rng.integers(0, 2, size=(120, 6))
    vectors[vectors.sum(axis=1) == 0, 0] = 1  # cosine needs non-zero vectors
    structured = vectors  # message symbol j = attribute j: perfectly aligned with the vectors
    random_messages = rng.integers(0, 10, size=(120, 6))
    assert metrics.topographic_similarity(vectors, structured, meaning="cosine") > 0.5
    assert metrics.topsim_permutation_pvalue(vectors, structured, 200, meaning="cosine") < 0.01
    assert metrics.topsim_permutation_pvalue(vectors, random_messages, 200, meaning="cosine") > 0.01


def test_lexicon_stats():
    messages = np.array([[1, 2], [1, 2], [3, 4], [5, 6]])
    stats = metrics.lexicon_stats(messages, reference=np.array([[1, 2]]))
    assert stats == {"n_unique_messages": 3, "items_per_message": round(4 / 3, 3), "alphabet_used": 6,
                     "pct_novel_messages": 50.0}


# --- end to end ---------------------------------------------------------------

@needs_visa
def test_visa_smoke_run():
    over = dict(run_name="pytest_visa", results_dir="results/_pytest_visa", device="cpu",
                epochs=1, steps_per_epoch=50, eval_games=200, n_permutations=20)
    config = train.load_config(train.PROJECT_ROOT / "configs" / "paper_visa.yaml", over)
    final = train.run(config)
    for split in ("train", "test", "unigram_chimera", "uniform_chimera"):
        assert 0.0 <= final[split]["acc"] <= 1.0 and "topsim_p" in final[split]
    assert "pct_novel_messages" in final["test"] and "pct_novel_messages" not in final["train"]
    out = train.PROJECT_ROOT / config["results_dir"] / config["run_name"]
    assert (out / "test" / "examples.csv").exists() and not (out / "test" / "examples.png").exists()
    shutil.rmtree(train.PROJECT_ROOT / config["results_dir"], ignore_errors=True)

# Emergent Language Referential Game — Level 1 (synthetic shapes)

In this level, we have two neural agents, a **speaker** and a **listener**, each with their own CNN trained from
scratch, play a referential game. The speaker sees a target image and sends a message of
`L` symbols from a vocabulary of `V`. The listener reads the message, looks at `K` candidate
images and must pick the target. We study the "language" they invent. The full spec is in
[BRIEF.md](BRIEF.md).

## Setup

```
git clone https://github.com/alliathar/emergent-lang-decoding.git
cd emergent-lang-decoding
pip install -r requirements.txt
python -m pytest        # ~1 minute, includes a short training run
```

For a CPU-only machine, `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
is a much smaller download. A GPU is used automatically when one is available (`--device cpu` forces the CPU).

## Common commands

| What | Command |
|---|---|
| Look at the dataset | `python scripts/show_samples.py` (add `--split heldout`) |
| Default run (V=10, L=3, K=4, gumbel) | `python train.py` |
| Change settings | `python train.py --seed 1 --vocab_size 20 --mode reinforce --hard_distractors true` |
| Use another config | `python train.py --config configs/reinforce.yaml` |
| No-communication baseline | `python train.py --config configs/no_comm.yaml` |
| Sweep (configs × seeds) | `python scripts/sweep.py configs/sweep_vocab_len.yaml` |
| Tests | `python -m pytest` |

Every key in `DEFAULT_CONFIG` ([train.py](train.py)) can be set in a YAML config or as a `--flag`.
`seed` controls training. `data_seed` controls the images and held-out pairs, so every training
seed is evaluated on the same data.

## What a run writes (`results/<run_name>/`)

- `config.yaml`: the exact settings used
- `metrics.csv` and `training_curves.png`: train/val accuracy, loss and speaker entropy per epoch
- `checkpoint.pt`: speaker and listener weights
- `final.json`: the headline numbers for `test` and `heldout`:
  - `acc` vs `chance` (= 1/K)
  - `acc_random_msg`, `acc_fixed_msg`: message ablations; ~chance means the message is really used
  - `topsim`: topographic similarity (Spearman of attribute Hamming vs message edit distance)
  - `n_unique_messages`
- `test/` and `heldout/`:
  - `symbol_attribute_mi.csv/.png`: normalised MI between each message position and each attribute
  - `cooccurrence_pos*.csv/.png`: P(attribute value | symbol) for each position
  - `symbol_table.csv`: the attribute value each (position, symbol) best predicts
  - `examples.csv/.png`: 50 (image, message) pairs

Sweeps write `results/summaries/<name>.csv` (one row per run) and `<name>_agg.csv`
(mean ± std over seeds). Re-running a sweep skips finished runs.

## Splits

- **train / val / test** use the same attribute combinations, with new image instances
  (each image has a random sub-pixel position jitter).
- **heldout** contains only the 4 (shape, colour) pairs (20%) that never appear in training,
  e.g. "red square". It tests whether the language generalises to new combinations.
- **heldout_vs_test** (accuracy metrics only in `final.json`): held-out targets with distractors
  from the test split. The `heldout` games only use held-out distractors, which is an easier game,
  so use this one when comparing against test accuracy.

## Reimplementing Lazaridou et al. 2018

The project proposal reimplements [Lazaridou et al. 2018](Papers/1804.03984v1.pdf). The authors
did not release code or data. [NickLeoMartin/emergent_comm_rl](https://github.com/NickLeoMartin/emergent_comm_rl)
is an unofficial, unfinished reimplementation (symbolic study only) and is the source of our VisA files.

| What | Command |
|---|---|
| Study 1 (VisA, paper settings), one run | `python train.py --config configs/paper_visa.yaml --msg_len 5` |
| Study 1 sweep (lengths 2/5/10 × 3 seeds) | `python scripts/sweep.py configs/sweep_paper_visa.yaml` |
| 3D Shapes (extra pixel dataset) | `python train.py --config configs/3dshapes.yaml` |

New config keys (defaults keep Level 1 unchanged):
- `dataset`: `shapes` | `3dshapes` ([data/shapes3d.py](data/shapes3d.py)) | `visa` ([data/visa.py](data/visa.py))
- `encoder`: `small` (Level 1 CNN) | `paper` (the paper's 8-layer CNN) | `mlp` (symbolic input)
- `rnn`: `gru` | `lstm`; `optimizer`: `adam` | `rmsprop`
- `mode: paper`: both agents are policies trained by REINFORCE on a 0/1 reward, with entropy
  bonuses `entropy_coef` (speaker) and `listener_entropy_coef`. `use_baseline: false` is plain
  REINFORCE, as in the paper.
- `eval_train`, `topsim_meaning` (`hamming` | `cosine`), `n_permutations` (topsim p-value)

Data (not in git, under `data/raw/`):
- VisA: copy the 16 `*_structured_final.us.xml` files from the reference repo's `visa_dataset/US/`
  folder (its top-level copies are only Git LFS pointers) to `data/raw/visa/`.
- 3D Shapes: download https://storage.googleapis.com/3d-shapes/3dshapes.h5 (255 MB) to `data/raw/`.

VisA splits are `train` (387 concepts), `test` (100 unseen concepts), `unigram_chimera` and
`uniform_chimera` (made-up objects, paper Table 2). `final.json` also reports `topsim_p`,
`items_per_message` (ambiguity), `alphabet_used` and `pct_novel_messages`. How our VisA filtering
differs from the paper's is documented at the top of [data/visa.py](data/visa.py).

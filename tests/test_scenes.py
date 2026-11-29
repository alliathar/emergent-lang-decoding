"""Rendered 3D scenes for Study 2 (data/scenes.py). Skipped if MuJoCo is not installed."""

import numpy as np
import pytest
import torch

pytest.importorskip("mujoco")

from data import scenes  # noqa: E402
from data.shapes import ShapeSplit  # noqa: E402

SMALL = dict(size=32, seed=0, n_variations=2)  # 40 combinations x 2 = 80 scenes, two views each


@pytest.fixture(scope="module")
def small():
    return scenes.generate(**SMALL)


def test_generation_is_deterministic_and_labelled(small):
    again = scenes.generate(**SMALL)
    assert all(np.array_equal(small[k], again[k]) for k in small)
    assert small["images"].shape == (80, 32, 32, 3) and small["attrs"].shape == (80, 5)
    # Every (shape, colour) pair appears n_variations times.
    pairs, counts = np.unique(small["attrs"][:, :2], axis=0, return_counts=True)
    assert len(pairs) == 40 and (counts == 2).all()
    xb, yb = scenes.location_bins(small["xy"][:, 0], small["xy"][:, 1])
    assert np.array_equal(small["attrs"][:, 3], xb) and np.array_equal(small["attrs"][:, 4], yb)


def test_listener_view_moves_only_the_object(small):
    assert not np.allclose(small["xy"], small["listener_xy"])
    assert not np.array_equal(small["images"], small["listener_images"])
    # Same scene otherwise: rendering the speaker's own location reproduces its image.
    shape, colour, floor = (list(scenes.ATTRIBUTES[a])[small["attrs"][0, j]] for j, a in enumerate(["shape", "colour", "floor"]))
    x, y = small["xy"][0]
    image = scenes.render_scene(shape, colour, floor, x, y, small["yaw"][0], size=32)
    assert np.array_equal(image, small["images"][0])


def test_distractors_can_share_the_combination_but_are_never_the_target():
    attrs = np.array([[0, 0, 0, 0, 0]] * 3 + [[1, 1, 1, 1, 1]])
    split = ShapeSplit("t", torch.zeros(4, 3, 8, 8, dtype=torch.uint8), attrs, attributes=scenes.ATTRIBUTES,
                       exclude_same_combo=False)
    cand, pos = split.sample_games(500, 2, False, np.random.default_rng(0))
    targets, distractors = cand[np.arange(500), pos], cand[np.arange(500), 1 - pos]
    assert (targets != distractors).all()
    assert (split.combo_ids[targets] == split.combo_ids[distractors]).any()


def test_listener_sees_its_own_view():
    split = ShapeSplit("t", torch.zeros(2, 3, 4, 4, dtype=torch.uint8), np.array([[0] * 5, [1] * 5]),
                       attributes=scenes.ATTRIBUTES, listener_images=torch.full((2, 3, 4, 4), 255, dtype=torch.uint8))
    assert split.float_images([0]).max() == 0 and split.float_images([0], listener=True).min() == 1


@pytest.mark.skipif(not scenes.cache_path(64, 0).exists(), reason="64px scenes not rendered yet")
@pytest.mark.parametrize("game", "ABCD")
def test_games(game):
    splits = scenes.build_splits(game, 64, 0)
    spec = scenes.GAMES[game]
    train, test = splits["train"], splits["test"]
    assert len(train) + len(test) == spec["n_scenes"] and len(train) == round(0.75 * spec["n_scenes"])
    assert (train.listener_images is not None) == spec["viewpoints"]
    assert len(set(train.attrs[:, 1])) == (5 if spec["balanced"] else 8)

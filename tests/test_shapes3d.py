"""3D Shapes loader. Skipped unless data/raw/3dshapes.h5 has been downloaded (see data/shapes3d.py)."""

import numpy as np
import pytest

from data import shapes3d

pytestmark = pytest.mark.skipif(not shapes3d.DEFAULT_PATH.exists(), reason="3dshapes.h5 not downloaded")

SIZES = dict(n_train=300, n_val=50, n_test=100, n_heldout=100)


def test_splits_shapes_and_heldout_pairs():
    splits = shapes3d.build_splits(**SIZES, seed=0)
    assert {name: len(s) for name, s in splits.items()} == {"train": 300, "val": 50, "test": 100, "heldout": 100}
    assert tuple(splits["train"].images.shape[1:]) == (3, 64, 64)

    def pairs(split):
        return {(a[shapes3d.SHAPE_COL], a[shapes3d.COLOUR_COL]) for a in split.attrs}

    assert not pairs(splits["heldout"]) & (pairs(splits["train"]) | pairs(splits["test"]))
    # Every row is a distinct scene, so no image is in two splits.
    ids = np.concatenate([np.ravel_multi_index(s.attrs.T, s.attr_sizes) for s in splits.values()])
    assert len(np.unique(ids)) == len(ids)


def test_deterministic_and_matches_file():
    import h5py

    a = shapes3d.build_splits(**SIZES, seed=1)["test"]
    b = shapes3d.build_splits(**SIZES, seed=1)["test"]  # second call comes from the cache
    assert (a.images == b.images).all() and (a.attrs == b.attrs).all()
    # The file is ordered by factor index, so an image's labels give its row.
    rows = np.ravel_multi_index(a.attrs[:3].T, a.attr_sizes)
    with h5py.File(shapes3d.DEFAULT_PATH, "r") as f:
        for i, row in enumerate(rows):
            assert (f["images"][row] == a.images[i].permute(1, 2, 0).numpy()).all()

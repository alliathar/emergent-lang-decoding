"""DeepMind's 3D Shapes dataset as a harder, more realistic version of the shapes game.

Every image is a rendered 3D scene (64x64 RGB): one object standing in a room, with
lighting, shading and perspective. Unlike data/shapes.py, the object sits on a coloured
floor in front of a coloured wall, so the agents first have to pick the object out of
the scene. The dataset has every combination of six factors (480,000 images), and the
true value of each factor is known, so the same analysis as Level 1 works:

    floor_hue (10), wall_hue (10), object_hue (10), scale (8), shape (4), orientation (15)

This is our stand-in for the MuJoCo scenes in Lazaridou et al. 2018 (Section 4).

Download (about 255 MB, free) to data/raw/3dshapes.h5:
    https://storage.googleapis.com/3d-shapes/3dshapes.h5
Source and licence (Apache 2.0): https://github.com/google-deepmind/3d-shapes

Splits
------
- heldout: whole (shape, object colour) pairs never seen in training, as in Level 1
  (20% of the 4 x 10 = 40 pairs, e.g. "red sphere"). Every shape and every colour still
  appears in training with other partners.
- train / val / test: disjoint random images from the remaining pairs. There is exactly one
  image per factor combination, so test images are new scenes, not new renders of training
  scenes (in Level 1, test reused combinations with new jitter).

Reading the file means decompressing ~6 GB, which takes a while, so the sampled images
are cached in data/raw/cache/ and later runs with the same settings load in a second.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data.shapes import ShapeSplit, choose_heldout_pairs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = PROJECT_ROOT / "data" / "raw" / "3dshapes.h5"
DOWNLOAD_URL = "https://storage.googleapis.com/3d-shapes/3dshapes.h5"

# Hue names are approximate labels for the 10 evenly spaced hues (0.0, 0.1, ..., 0.9).
_HUES = ["red", "orange", "yellow", "lime", "green", "cyan", "azure", "blue", "purple", "pink"]

# Same order as the columns of the file's `labels` array.
ATTRIBUTES: dict[str, list[str]] = {
    "floor_hue": _HUES,
    "wall_hue": _HUES,
    "object_hue": _HUES,
    "scale": [f"{s:.2f}" for s in np.linspace(0.75, 1.25, 8)],
    "shape": ["cube", "cylinder", "sphere", "capsule"],
    "orientation": [f"{a:.0f}" for a in np.linspace(-30, 30, 15)],
}
SHAPE_COL = list(ATTRIBUTES).index("shape")
COLOUR_COL = list(ATTRIBUTES).index("object_hue")
_READ_BLOCK = 20_000  # rows decompressed at a time (~250 MB), so we never hold all 6 GB


def _labels_to_indices(labels: np.ndarray) -> np.ndarray:
    """Float factor values (e.g. hue 0.3) -> integer value indices per column."""
    out = np.empty(labels.shape, dtype=np.int64)
    for a, values in enumerate(ATTRIBUTES.values()):
        uniq, out[:, a] = np.unique(np.round(labels[:, a], 6), return_inverse=True)
        if len(uniq) != len(values):
            raise ValueError(f"expected {len(values)} values in column {a}, found {len(uniq)}")
    return out


def _read_rows(path: Path, rows: np.ndarray) -> np.ndarray:
    """Read the images at sorted `rows`, streaming the file block by block."""
    import h5py  # only needed for this dataset

    out = np.empty((len(rows), 64, 64, 3), dtype=np.uint8)
    with h5py.File(path, "r") as f:
        images = f["images"]
        done = 0
        for start in range(0, len(images), _READ_BLOCK):
            stop = start + _READ_BLOCK
            hi = np.searchsorted(rows, stop)
            if hi > done:
                out[done:hi] = images[start:stop][rows[done:hi] - start]
                done = hi
            if done == len(rows):
                break
    return out


def _sample(path: Path, n: dict[str, int], holdout_frac: float, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Choose the images of each split and read them: {split: (images NHWC, attr indices)}."""
    import h5py

    with h5py.File(path, "r") as f:
        attrs = _labels_to_indices(f["labels"][:])
    heldout_pairs = set(choose_heldout_pairs(
        holdout_frac, seed, n_shapes=len(ATTRIBUTES["shape"]), n_colours=len(ATTRIBUTES["object_hue"])))
    is_heldout = np.array([(s, c) in heldout_pairs for s, c in zip(attrs[:, SHAPE_COL], attrs[:, COLOUR_COL])])

    rng = np.random.default_rng(seed)
    train_pool = rng.permutation(np.flatnonzero(~is_heldout))
    chosen: dict[str, np.ndarray] = {}
    start = 0
    for name in ("train", "val", "test"):
        chosen[name] = train_pool[start:start + n[name]]
        start += n[name]
    if heldout_pairs and n["heldout"] > 0:
        chosen["heldout"] = rng.permutation(np.flatnonzero(is_heldout))[:n["heldout"]]
    if start > len(train_pool):
        raise ValueError(f"asked for {start} train/val/test images, only {len(train_pool)} exist")

    # One pass over the file for every split together.
    all_rows = np.concatenate(list(chosen.values()))
    order = np.argsort(all_rows)
    images = np.empty((len(all_rows), 64, 64, 3), dtype=np.uint8)
    images[order] = _read_rows(path, all_rows[order])
    out, start = {}, 0
    for name, rows in chosen.items():
        out[name] = (images[start:start + len(rows)], attrs[rows])
        start += len(rows)
    return out


def build_splits(
    n_train: int = 20_000,
    n_val: int = 1000,
    n_test: int = 2000,
    n_heldout: int = 2000,
    holdout_frac: float = 0.2,
    seed: int = 0,
    path: Path | str | None = None,
) -> dict[str, ShapeSplit]:
    """Train/val/test/heldout splits of 3D Shapes. Deterministic given the arguments."""
    path = Path(path) if path else DEFAULT_PATH
    if not path.exists():
        raise FileNotFoundError(f"3D Shapes file not found at {path}. Download it from {DOWNLOAD_URL}")
    n = {"train": n_train, "val": n_val, "test": n_test, "heldout": n_heldout}
    cache = path.parent / "cache" / (
        f"3dshapes_tr{n_train}_va{n_val}_te{n_test}_ho{n_heldout}_f{holdout_frac}_s{seed}.npz")
    if cache.exists():
        with np.load(cache) as z:
            data = {name: (z[f"{name}_images"], z[f"{name}_attrs"]) for name in n if f"{name}_images" in z}
    else:
        data = _sample(path, n, holdout_frac, seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{f"{name}_{k}": v for name, (im, at) in data.items() for k, v in (("images", im), ("attrs", at))})

    return {
        name: ShapeSplit(name=name, images=torch.from_numpy(images).permute(0, 3, 1, 2).contiguous(),
                         attrs=attrs.astype(np.int64), attributes=ATTRIBUTES)
        for name, (images, attrs) in data.items()
    }

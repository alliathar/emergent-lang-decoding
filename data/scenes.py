"""3D scenes rendered with MuJoCo: the pixel input of Study 2 in Lazaridou et al. 2018 (Section 4).

The paper's scenes were never released, so we generate our own to its description: RGB images of
one object on a floor, with one of 8 colours (blue, red, white, black, yellow, green, cyan,
magenta) and one of 5 shapes (box, sphere, cylinder, capsule, ellipsoid), giving 40 combinations,
each rendered 100 times with a random floor colour and object location (4000 scenes, 124 x 124).
We also rotate each object by a random angle about the vertical axis.

Games (paper Table 3)
---------------------
    game  distractors  viewpoints  balanced  scenes  train/test
    A     19           same        no        4000    3000/1000
    B     1            same        no        4000    3000/1000
    C     1            different   no        2500    1875/625
    D     1            different   yes       2500    1875/625

- "Different viewpoints": the listener sees each scene with the object moved to another random
  location, so the absolute location no longer identifies the target.
- "Balanced": the paper downsamples from 8 colours to 5 and drops every scene with one of the
  other 3, so there are as many colours as shapes. Which 5 colours is not stated; we pick them at
  random with the data seed.
- The paper uses 2500 scenes for game C as well (1850/650) without saying which; we take a random
  2500. Our splits are 75/25 (1875/625), not the paper's 1850/650.
- Distractors are any other scene, so a distractor can have the target's colour and shape. The
  paper's Table 5 implies this: with 1 distractor, knowing colour and shape gives 98.8%, the
  accuracy you get when 1 distractor in 40 shares both and the listener then guesses.

Attributes for the analysis: shape, colour, floor, and the object's location quantised to a 3 x 3
grid (x: left / centre / right, y: near / middle / far), as in the paper's Section 4.2, which
quantises the real-valued location. With different viewpoints, location refers to the speaker's view.

Not specified by the paper, so chosen here: the floor colours (5 muted colours, none close to an
object colour), the camera, lighting, object sizes and the area objects are placed in.

Rendering needs OpenGL (fine on Windows and macOS; on a headless Linux machine set MUJOCO_GL=egl
or osmesa). The scenes are cached in data/raw/cache/, so other machines (e.g. Kaggle) can be
given the .npz file instead of rendering.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data.shapes import ShapeSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "cache"

COLOURS: dict[str, tuple[float, float, float]] = {
    "blue": (0.05, 0.15, 0.95), "red": (0.9, 0.05, 0.05), "white": (0.95, 0.95, 0.95),
    "black": (0.04, 0.04, 0.04), "yellow": (0.95, 0.9, 0.05), "green": (0.05, 0.75, 0.1),
    "cyan": (0.05, 0.85, 0.9), "magenta": (0.9, 0.05, 0.85),
}
# MuJoCo geom type, size string, height of the centre above the floor (so it rests on it).
SHAPES: dict[str, tuple[str, str, float]] = {
    "box": ("box", "0.11 0.11 0.11", 0.11),
    "sphere": ("sphere", "0.13", 0.13),
    "cylinder": ("cylinder", "0.11 0.12", 0.12),
    "capsule": ("capsule", "0.08 0.1", 0.18),
    "ellipsoid": ("ellipsoid", "0.17 0.1 0.1", 0.1),
}
FLOORS: dict[str, tuple[float, float, float]] = {
    "grey": (0.5, 0.5, 0.5), "sand": (0.7, 0.6, 0.45), "slate": (0.35, 0.45, 0.6),
    "olive": (0.45, 0.5, 0.3), "mauve": (0.55, 0.4, 0.5),
}
X_RANGE, Y_RANGE = (-0.5, 0.5), (-0.4, 0.5)  # where objects are placed on the floor
ATTRIBUTES: dict[str, list[str]] = {
    "shape": list(SHAPES),
    "colour": list(COLOURS),
    "floor": list(FLOORS),
    "x": ["left", "centre", "right"],
    "y": ["near", "middle", "far"],
}
GAMES: dict[str, dict] = {
    "A": dict(n_candidates=20, viewpoints=False, balanced=False, n_scenes=4000),
    "B": dict(n_candidates=2, viewpoints=False, balanced=False, n_scenes=4000),
    "C": dict(n_candidates=2, viewpoints=True, balanced=False, n_scenes=2500),
    "D": dict(n_candidates=2, viewpoints=True, balanced=True, n_scenes=2500),
}
N_VARIATIONS = 100
TRAIN_FRAC = 0.75


def scene_xml(shape: str, colour: str, floor: str, x: float, y: float, yaw: float, size: int) -> str:
    geom, geom_size, z = SHAPES[shape]
    rgb = " ".join(f"{v:.3f}" for v in COLOURS[colour])
    floor_rgb = " ".join(f"{v:.3f}" for v in FLOORS[floor])
    return f"""<mujoco>
  <visual>
    <global offwidth="{size}" offheight="{size}"/>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.4 0.4 0.4"/>
  </visual>
  <worldbody>
    <light pos="0.5 -1 3" dir="-0.2 0.3 -1" diffuse="0.7 0.7 0.7"/>
    <geom type="plane" size="8 8 0.1" rgba="{floor_rgb} 1"/>
    <geom type="{geom}" size="{geom_size}" pos="{x:.4f} {y:.4f} {z}" euler="0 0 {yaw:.2f}" rgba="{rgb} 1"/>
    <camera name="cam" pos="0 -1.35 1.75" xyaxes="1 0 0 0 0.79 0.61" fovy="45"/>
  </worldbody>
</mujoco>"""


class SceneRenderer:
    """Renders scenes of one shape. Building a MuJoCo model and OpenGL context is slow (~150 ms),
    so we build one per shape and only change colours, position and rotation between images."""

    def __init__(self, shape: str, size: int = 124) -> None:
        import mujoco  # only needed to render

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(scene_xml(shape, "red", "grey", 0.0, 0.0, 0.0, size))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, size, size)
        self.z = SHAPES[shape][2]

    def render(self, colour: str, floor: str, x: float, y: float, yaw: float) -> np.ndarray:
        """One (size, size, 3) uint8 image. Geom 0 is the floor, geom 1 the object."""
        m = self.model
        m.geom_rgba[0, :3] = FLOORS[floor]
        m.geom_rgba[1, :3] = COLOURS[colour]
        m.geom_pos[1] = (x, y, self.z)
        half = np.deg2rad(yaw) / 2
        m.geom_quat[1] = (np.cos(half), 0.0, 0.0, np.sin(half))
        self._mujoco.mj_forward(m, self.data)
        self.renderer.update_scene(self.data, camera="cam")
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


def render_scene(shape: str, colour: str, floor: str, x: float, y: float, yaw: float, size: int = 124) -> np.ndarray:
    """One image, for a one-off look (slow; generate() reuses renderers)."""
    r = SceneRenderer(shape, size)
    try:
        return r.render(colour, floor, x, y, yaw)
    finally:
        r.close()


def location_bins(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real-valued locations -> 3 x 3 grid indices."""
    xb = np.clip(((x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * 3).astype(int), 0, 2)
    yb = np.clip(((y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) * 3).astype(int), 0, 2)
    return xb, yb


def generate(size: int = 124, seed: int = 0, n_variations: int = N_VARIATIONS) -> dict[str, np.ndarray]:
    """Render all 40 x 100 scenes twice: the speaker's view and a listener view with the object moved.

    Returns {"images", "listener_images": (N, size, size, 3) uint8, "attrs": (N, 5) int64,
    "xy", "listener_xy": (N, 2) float, "yaw": (N,)}. Deterministic given (size, seed, n_variations).
    """
    rng = np.random.default_rng(seed)
    shapes, colours, floors = list(SHAPES), list(COLOURS), list(FLOORS)
    rows = [(s, c) for s in range(len(shapes)) for c in range(len(colours)) for _ in range(n_variations)]
    n = len(rows)
    floor = rng.integers(0, len(floors), size=n)
    xy = np.stack([rng.uniform(*X_RANGE, n), rng.uniform(*Y_RANGE, n)], axis=1)
    listener_xy = np.stack([rng.uniform(*X_RANGE, n), rng.uniform(*Y_RANGE, n)], axis=1)
    yaw = rng.uniform(0, 360, size=n)
    images = np.empty((n, size, size, 3), dtype=np.uint8)
    listener_images = np.empty_like(images)
    renderers = {name: SceneRenderer(name, size) for name in shapes}
    try:
        for i, (s, c) in enumerate(rows):
            r, args = renderers[shapes[s]], (colours[c], floors[floor[i]])
            images[i] = r.render(*args, *xy[i], yaw[i])
            listener_images[i] = r.render(*args, *listener_xy[i], yaw[i])
    finally:
        for r in renderers.values():
            r.close()
    xb, yb = location_bins(xy[:, 0], xy[:, 1])
    attrs = np.column_stack([[r[0] for r in rows], [r[1] for r in rows], floor, xb, yb]).astype(np.int64)
    return {"images": images, "listener_images": listener_images, "attrs": attrs,
            "xy": xy, "listener_xy": listener_xy, "yaw": yaw}


def cache_path(size: int, seed: int) -> Path:
    return CACHE_DIR / f"scenes_{size}px_s{seed}.npz"


def load_scenes(size: int = 124, seed: int = 0, path: Path | str | None = None) -> dict[str, np.ndarray]:
    """The rendered scenes, from `path` or the cache; renders (about a minute) and caches if missing."""
    path = Path(path) if path else cache_path(size, seed)
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    if path != cache_path(size, seed):
        raise FileNotFoundError(f"scene file not found: {path}")
    scenes = generate(size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **scenes)
    return scenes


def _split(name: str, scenes: dict[str, np.ndarray], idx: np.ndarray, viewpoints: bool) -> ShapeSplit:
    def tensor(key: str) -> torch.Tensor:
        return torch.from_numpy(scenes[key][idx]).permute(0, 3, 1, 2).contiguous()

    return ShapeSplit(
        name=name, images=tensor("images"), attrs=scenes["attrs"][idx], attributes=ATTRIBUTES,
        listener_images=tensor("listener_images") if viewpoints else None,
        exclude_same_combo=False,
    )


def build_splits(game: str = "A", size: int = 124, seed: int = 0, path: Path | str | None = None) -> dict[str, ShapeSplit]:
    """train / val (= train, as the paper has no validation set) / test for one game."""
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}; choose from {sorted(GAMES)}")
    spec = GAMES[game]
    scenes = load_scenes(size, seed, path)
    rng = np.random.default_rng(seed + 100 + ord(game))
    pool = np.arange(len(scenes["attrs"]))
    if spec["balanced"]:
        kept = rng.choice(len(COLOURS), size=len(SHAPES), replace=False)
        pool = pool[np.isin(scenes["attrs"][:, 1], kept)]
    order = rng.permutation(pool)[: spec["n_scenes"]]
    n_train = int(round(TRAIN_FRAC * len(order)))
    train_idx, test_idx = np.sort(order[:n_train]), np.sort(order[n_train:])
    v = spec["viewpoints"]
    return {"train": _split("train", scenes, train_idx, v), "val": _split("val", scenes, train_idx, v),
            "test": _split("test", scenes, test_idx, v)}

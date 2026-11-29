"""Run Study 2 (configs/sweep_scenes_ours.yaml) on a Kaggle GPU notebook. See KAGGLE.md.

Usage, from the repository folder inside the notebook:
    python scripts/kaggle_study2.py --benchmark          # time a few steps per game first
    python scripts/kaggle_study2.py --games A            # run games A for all 3 seeds
    python scripts/kaggle_study2.py --games B C D

It copies the rendered scenes from the attached Kaggle dataset into data/raw/cache/ (Kaggle has
no display, so we do not render there), then runs the sweep with one process per GPU (Kaggle's
"GPU T4 x2" gives two), splitting the seeds between them. Results go to results/scenes_ours/ and
results/summaries/, and everything is zipped to /kaggle/working/study2_results.zip to download.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SWEEP = "configs/sweep_scenes_ours.yaml"
K = {"A": 20, "B": 2, "C": 2, "D": 2}
SEEDS = [0, 1, 2]


def find_scenes() -> None:
    """Copy scenes_124px_s0.npz from /kaggle/input/<any dataset>/ into the cache, if needed."""
    from data import scenes

    target = scenes.cache_path(124, 0)
    if target.exists():
        return
    hits = sorted(Path("/kaggle/input").rglob(target.name)) if Path("/kaggle/input").exists() else []
    if not hits:
        sys.exit(f"{target.name} not found under /kaggle/input. Attach the dataset with it (see KAGGLE.md).")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hits[0], target)
    print(f"copied {hits[0]} -> {target}")


def gpus() -> int:
    import torch

    n = torch.cuda.device_count()
    print(f"GPUs: {n} {[torch.cuda.get_device_name(i) for i in range(n)]}")
    if n == 0:
        sys.exit("No GPU. In the notebook: Settings -> Accelerator -> GPU T4 x2.")
    return n


def benchmark() -> None:
    """Seconds per training step for each game, and the implied time for a 50k-step run."""
    import numpy as np

    import train

    for game, k in K.items():
        config = train.load_config(PROJECT_ROOT / "configs" / "scenes_ours.yaml", {"scene_game": game, "n_candidates": k})
        splits = train.build_splits(config)
        device = train.pick_device("auto")
        for split in splits.values():
            split.to(device)
        speaker, listener = train.build_agents(config, tuple(splits["train"].images.shape[1:]))
        speaker, listener = speaker.to(device), listener.to(device)
        optimizer = train.build_optimizer(config, [*speaker.parameters(), *listener.parameters()])
        rng, baseline = np.random.default_rng(0), None
        for i in range(60):
            if i == 10:
                import torch
                torch.cuda.synchronize()
                start = time.time()
            _, baseline = train.train_step(speaker, listener, optimizer, splits["train"], config, rng, baseline)
        import torch
        torch.cuda.synchronize()
        per_step = (time.time() - start) / 50
        hours = per_step * config["epochs"] * config["steps_per_epoch"] / 3600
        print(f"game {game}: {per_step * 1000:.0f} ms/step -> {hours:.1f} h per run, {3 * hours:.1f} h for 3 seeds", flush=True)


def run(games: list[str], n_gpus: int) -> None:
    """One sweep process per GPU, each with a share of the seeds; then the combined summary."""
    for game in games:
        groups = [SEEDS[i::n_gpus] for i in range(n_gpus)]
        procs = []
        for gpu, seeds in enumerate(groups):
            if not seeds:
                continue
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            log = open(PROJECT_ROOT / "results" / "logs" / f"kaggle_scenes_{game}_gpu{gpu}.log", "w")
            cmd = [sys.executable, "scripts/sweep.py", SWEEP, "--seeds", *map(str, seeds),
                   "--only", f"scene_game={game}"]
            print(f"game {game}, GPU {gpu}, seeds {seeds}: {' '.join(cmd)}", flush=True)
            procs.append(subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()
        failed = [p.args for p in procs if p.returncode != 0]
        if failed:
            print(f"FAILED: {failed}; see results/logs/kaggle_scenes_{game}_gpu*.log", flush=True)


def summarise_and_zip() -> None:
    # Re-running the sweep without --seeds skips finished runs and writes the summary tables.
    subprocess.run([sys.executable, "scripts/sweep.py", SWEEP], cwd=PROJECT_ROOT, check=False)
    out = Path("/kaggle/working/study2_results") if Path("/kaggle/working").exists() else PROJECT_ROOT / "study2_results"
    archive = shutil.make_archive(str(out), "zip", PROJECT_ROOT, "results")
    print(f"results zipped to {archive}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--games", nargs="+", choices=sorted(K), default=[])
    args = parser.parse_args()
    (PROJECT_ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    find_scenes()
    n_gpus = gpus()
    if args.benchmark:
        benchmark()
    if args.games:
        run(args.games, n_gpus)
        summarise_and_zip()


if __name__ == "__main__":
    main()

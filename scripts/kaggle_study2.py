"""Run Study 2 on a Kaggle GPU notebook ("GPU T4 x2"). See KAGGLE.md.

Usage, from the repository folder inside the notebook:
    python scripts/kaggle_study2.py --benchmark     # time a few steps per game
    python scripts/kaggle_study2.py --job 1         # first background job  (~7 h)
    python scripts/kaggle_study2.py --job 2         # second background job (~5 h)

The work is split into two jobs so each fits in one Kaggle session (12 h limit) with both GPUs busy:

    job 1, GPU 0: Gumbel games B, C, D, seeds 0-2 (9 runs, ~0.75 h each)
    job 1, GPU 1: one long REINFORCE run (game B, 150k steps, ~2.3 h), then Gumbel game A seed 0 (~4.7 h)
    job 2, GPU 0: Gumbel game A seed 1
    job 2, GPU 1: Gumbel game A seed 2

The script copies the rendered scenes from the attached Kaggle dataset into data/raw/cache/ (Kaggle
has no display, so we do not render there). At the end it writes the summary tables of whatever has
finished and zips results/ to /kaggle/working/study2_results.zip, the file to download.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SWEEP = "configs/sweep_scenes_gumbel.yaml"
K = {"A": 20, "B": 2, "C": 2, "D": 2}


def sweep(game: str, seeds: list[int]) -> list[str]:
    return [sys.executable, "scripts/sweep.py", SWEEP, "--only", f"scene_game={game}",
            "--seeds", *map(str, seeds)]


# REINFORCE as in the paper (with our baseline and Adam), sigmoid-bounded CNN features (the variant
# whose listener scores stayed bounded in the pilots), trained 10x longer than the 15k-step pilots.
REINFORCE_LONG = [sys.executable, "train.py", "--config", "configs/scenes_ours.yaml", "--scene_game", "B",
                  "--n_candidates", "2", "--encoder_sigmoid", "true", "--epochs", "150", "--n_permutations", "50",
                  "--results_dir", "results/scenes_reinforce_long"]

JOBS: dict[int, dict[int, list[list[str]]]] = {
    1: {0: [sweep("B", [0, 1, 2]), sweep("C", [0, 1, 2]), sweep("D", [0, 1, 2])],
        1: [REINFORCE_LONG, sweep("A", [0])]},
    2: {0: [sweep("A", [1])], 1: [sweep("A", [2])]},
}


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
    print(f"copied {hits[0]} -> {target}", flush=True)


def gpus() -> int:
    import torch

    n = torch.cuda.device_count()
    print(f"GPUs: {n} {[torch.cuda.get_device_name(i) for i in range(n)]}", flush=True)
    if n == 0:
        sys.exit("No GPU. In the notebook: Settings -> Accelerator -> GPU T4 x2.")
    return n


def benchmark() -> None:
    """Seconds per training step for each game, and the implied time for a 50k-step run."""
    import numpy as np
    import torch

    import train

    for game, k in K.items():
        config = train.load_config(PROJECT_ROOT / "configs" / "scenes_gumbel.yaml", {"scene_game": game, "n_candidates": k})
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
                torch.cuda.synchronize()
                start = time.time()
            _, baseline = train.train_step(speaker, listener, optimizer, splits["train"], config, rng, baseline)
        torch.cuda.synchronize()
        per_step = (time.time() - start) / 50
        hours = per_step * config["epochs"] * config["steps_per_epoch"] / 3600
        print(f"game {game}: {per_step * 1000:.0f} ms/step -> {hours:.1f} h per run", flush=True)


def run_job(job: int, n_gpus: int) -> None:
    """Each GPU works through its queue of commands in order; the two queues run side by side."""
    if n_gpus < 2:
        sys.exit("These jobs are planned for two GPUs (GPU T4 x2).")
    logs = PROJECT_ROOT / "results" / "logs"
    scripts = []
    for gpu, queue in JOBS[job].items():
        # One shell per GPU runs its commands one after another; `;` keeps going if one fails.
        lines = [f"export CUDA_VISIBLE_DEVICES={gpu}"]
        for i, cmd in enumerate(queue):
            log = f"results/logs/kaggle_job{job}_gpu{gpu}_{i}.log"  # relative to the project folder
            lines.append(f"echo {shlex.quote(f'[GPU {gpu}] start: ' + ' '.join(cmd[1:4]))}; "
                         f"{shlex.join(cmd)} > {log} 2>&1; echo \"[GPU {gpu}] exit $?: {log}\"")
        scripts.append("\n".join(lines))
    procs = [subprocess.Popen(["bash", "-c", script], cwd=PROJECT_ROOT) for script in scripts]
    while any(p.poll() is None for p in procs):
        time.sleep(600)  # progress every 10 minutes: the last epoch line of every log
        for log in sorted(logs.glob(f"kaggle_job{job}_gpu*.log")):
            lines = [l for l in log.read_text(errors="ignore").splitlines() if l.startswith(("epoch", "Traceback", "["))]
            print(f"{log.name}: {lines[-1] if lines else '(starting)'}", flush=True)
        print(flush=True)


def summarise_and_zip() -> None:
    subprocess.run([sys.executable, "scripts/sweep.py", SWEEP, "--summary_only"], cwd=PROJECT_ROOT, check=False)
    out = Path("/kaggle/working/study2_results") if Path("/kaggle/working").exists() else PROJECT_ROOT / "study2_results"
    archive = shutil.make_archive(str(out), "zip", PROJECT_ROOT, "results")
    print(f"results zipped to {archive}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--job", type=int, choices=sorted(JOBS))
    args = parser.parse_args()
    (PROJECT_ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    find_scenes()
    n_gpus = gpus()
    if args.benchmark:
        benchmark()
    if args.job:
        run_job(args.job, n_gpus)
        summarise_and_zip()


if __name__ == "__main__":
    main()

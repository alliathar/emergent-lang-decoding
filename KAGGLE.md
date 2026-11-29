# Running Study 2 on Kaggle

Study 2 (the paper's 8-layer CNN on 124×124 scenes) is too slow for a laptop CPU: game A takes
about 5 s per training step, so ~74 h per run. Kaggle's free GPUs (about 30 GPU-hours per week)
are the plan. Everything below is done in the browser; nothing needs installing locally.

## One-time setup

1. **Account.** Sign in at https://www.kaggle.com and **verify your phone number**
   (Settings → Phone verification). Without it, GPUs and internet access stay disabled in notebooks.
2. **Upload the rendered scenes as a private dataset.** Kaggle has no display, so we render
   locally and upload the result.
   - The file is `data/raw/cache/scenes_124px_s0.npz` (~50 MB). If it is missing, make it with
     `python -c "from data import scenes; scenes.load_scenes(124, 0)"` (about a minute).
   - Kaggle → Create → New Dataset → upload that file → name it e.g. `study2-scenes` → keep it
     **Private** → Create.
3. **Push the code.** The notebook clones the `paper-reimplementation` branch from GitHub, so it
   has to be pushed first: `git push -u origin paper-reimplementation`.

## Running the two background jobs

Study 2 is split into two jobs that each fill one Kaggle session (both GPUs busy, under the 12-hour
limit). Run them as **background versions**, so the browser does not need to stay open:

| Job | GPU 0 | GPU 1 | Time |
|---|---|---|---|
| 1 | Gumbel games B, C, D × 3 seeds | REINFORCE long run (game B, 150k steps), then Gumbel game A seed 0 | ~7 h |
| 2 | Gumbel game A seed 1 | Gumbel game A seed 2 | ~5 h |

For each job:
1. Open your notebook. Check the right panel: your `study2-scenes` dataset under Input,
   **Accelerator: GPU T4 x2**, **Internet: On**.
2. **Delete every other cell** (a background run re-runs the whole notebook) and leave one cell:
   ```
   !git clone -q -b paper-reimplementation https://github.com/alliathar/emergent-lang-decoding.git
   %cd emergent-lang-decoding
   !python scripts/kaggle_study2.py --job 1
   ```
   (`--job 2` for the second job.)
3. **Save Version** (top right) → **Save & Run All (Commit)** → Save. You can close the tab.
4. To watch it: your notebook page → **Versions** → the running version → **Log**. Every 10 minutes
   it prints the latest epoch of each run.
5. When it finishes: open that version → **Output** → download `study2_results.zip`. Unzip it into the
   project folder (it contains `results/`), or send it over to be merged.

Run job 2 after job 1 finishes (free accounts usually get one GPU session at a time). Check your
remaining GPU quota on your Kaggle profile first; if `GPU T4 x2` counts double, the two jobs use about
24 of the weekly ~30 hours.

To time things first: `!python scripts/kaggle_study2.py --benchmark` in an interactive session.

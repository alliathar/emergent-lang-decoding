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

## Each session

1. Kaggle → Create → New Notebook.
2. Right panel: **Add Input** → your `study2-scenes` dataset. **Settings → Accelerator → GPU T4 x2**,
   **Internet → On**.
3. In a code cell:
   ```
   !git clone -b paper-reimplementation https://github.com/alliathar/emergent-lang-decoding.git
   %cd emergent-lang-decoding
   !python scripts/kaggle_study2.py --benchmark
   ```
   The benchmark prints the time per step and per run for each game. Send those numbers back so
   we can plan the sessions (a session stops after 12 hours).
4. Then run games, for example:
   ```
   !python scripts/kaggle_study2.py --games B C D
   ```
   Each game runs its 3 seeds split over the two GPUs. Runs that already finished are skipped, so
   if a session times out, start a new one and run the same command (but note results only
   survive if you download them; see below).
5. **Download the results** before the session ends: the script writes
   `/kaggle/working/study2_results.zip` (right panel → Output). Unzip it into the project folder
   so `results/scenes_ours/` and `results/summaries/scenes_ours*.csv` land in place.

Tips: "Save Version → Save & Run All (Commit)" runs the notebook in the background even if you close
the browser, and keeps `/kaggle/working` as the version's output. Interactive sessions stop after
some idle time.

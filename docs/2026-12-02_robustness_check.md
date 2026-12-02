## Plan

1. **Branch.**
   - I work on `robustness_check` and create no new branch.
   - Every run uses the cumulative protocol, and no run uses a single-class protocol.
2. **Code changes.**
   - 2.1. Save the final weights of every run in its run file, with a test.
   - 2.2. Add a width parameter to `src/runs/undated-leakage_open_interval-grid.py`. I remove its 8 main-comparison launches, so it keeps only the grid and bisection launches (6 per width). I also update its run-count test.
   - 2.3. Add a driver script for the main runs over widths 4–12.
   - 2.4. Add plot code for Goals 1, 2, 3, 5 and 6, and extend the existing Goal 4 plot to all scanned widths.
3. **Main runs (Goals 1, 2, 3, 5).**
   - 9 widths × 3 networks (FCNN, unrolled ai2, leaky ai2 at decay 0.99) × 10 seeds = 270 runs.
   - Settings: `relu_sigmoid`, the mixed dataset, cumulative protocol with `full_pass` epochs (growing sample counts, as in the width-8 result), 5 epochs per stage, 16 workers and MLflow on.
   - The 10 seeds are the 5 existing ones plus 5 new fixed ones. Each launch's `--code-changes` text records this in the lab book.
   - Every run saves its final weights and its final-test neuron activity (mean and variance).
4. **Leakage scans (Goals 4 and 6).**
   - Widths 7, 8, 9, 10, 11 and 12, each with the prepared grid and bisection, 50 runs per width, so 300 runs at 6000 examples per epoch.
   - Cumulative protocol only, 16 workers, MLflow on.
5. **Plots.** All plots use the setup plot util for colourmaps and scaling. Value ranges are bounded by domain limits (accuracy 0 to 1) and shared across plots of the same kind. Text is sized to stay readable in a single column of a double-column A4 report.
   - 5.1. **Goal 1:** accuracy against width for widths 4–12, mean ± sd over seeds, one line per network.
   - 5.2. **Goal 2:** heatmap with network kind on x, width on y and the variance of final accuracy over the 10 seeds as colour.
   - 5.3. **Goal 3:** for each FCNN run below the lowest ai2 mean at its width, a heatmap of accuracy (colour) with class on y and epoch on x.
   - 5.4. **Goal 4:** leakage (x) against accuracy (y), one curve per scanned width.
   - 5.5. **Goal 5:**
     - I pick the width where the mean over seeds of (mean of unrolled and leaky accuracy) minus FCNN accuracy is largest.
     - At that width, network plots for 5 seeds per network, with disc area for activity, colour for relative variance, and edge thickness proportional to edge weight.
     - The 5 seeds come from a seeded random draw (`numpy.random.default_rng(0)`, 5 of the 10 seeds), made before I look at any results. The same 5 seeds are shown for all three networks, so the rows are comparable (Proposed (agent decision, unconfirmed)).
   - 5.6. **Goal 6:** best leakage value (y) against width (x) for widths 7–12, from the scans. The best value is the one with the highest mean accuracy over 5 seeds.
     - Earlier scans showed a plateau of equal accuracy from 0.96 to 0.99 within seed spread, so the "best" value may be noisy. The caption says so.
6. **MLflow access from the host.**
   - Start `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000` in the container.
   - Forward port 5000 (VS Code Ports tab), then open `http://localhost:5000` on the host.
7. **Cost.**
   - Weights add about 7 MB across the 270 main runs.
   - Total compute is 570 runs. I estimate 4–10 hours (about 50% confidence), because past timings came from different hardware.
8. **REDTEAM workflow.** After the plan stage and the implementation stage, each gets red-team subagent passes as in `CLAUDE.md`. I list all rejected findings in the final reply.

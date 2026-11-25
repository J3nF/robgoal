# Lab book

Run log: one entry per launch of `src/run_experiments.py`, appended automatically by
`run_store.begin_launch` (append-only; never edit past entries). Each entry is the launch's
`launch_id`, its provenance, and the `--goal`, `--method` and `--code-changes` text given at
launch. The research reasoning lives in `old-lab-book.md`.

## legacy-import

- **Started:** 2026-10-14T13:36:12+00:00
- **Branch:** pipeline-infrastructure
- **Commit:** cc6136233bbc83646019fd268a326bc6c6b54da6
- **Scan:** legacy
- **Planned runs:** 574
- **Dataset:** mnist + fashion_mnist
- **Seeds:** as recorded in file names
- **Results:** `results/legacy-import/`

Command:

```sh
legacy import script (throwaway, scratchpad), PYTHONPATH=src
```

### Goal

Import pre-pipeline results.

### Method

One-off script outside the repo (not committed): rebuilt each results/\*.json file's config from its name with sweep.build_configs() / size_scan.build_size_scan_configs(), converted the string-digit accuracy dicts to the (stage, digit) `accuracy` array, computed metrics with metrics.py, and wrote one HDF5 file per JSON into results/legacy-import/ via run_store.
Originals in results/*.json are untouched.
Every file's meta_json has `legacy: true` and an `inferred_fields` list.

### Code changes

n/a

### Notes

Lost in the import: per-epoch `train_loss` and `y_self` histories of these runs exist only in the gitignored `mlflow.db` / `mlartifacts/`, which are the only copy and must not be deleted.
The commit and `initial_classes` of legacy runs are inferred or unknown: the 14 flat files (2026-08-25) use commit b5b169174cd004feafab0149cf756321c2896a39 (from MLflow tags) and lr=0.001; the 560 size-scan files (2026-10-13) have commit null (the scan ran on a dirty tree) and lr=0.1; initial_classes was inferred from the stage count (10 stages -> 1, 6 -> 5) with classes_per_stage=1 assumed.
Environment fields (hostname, versions, device) and train_seconds are unknown.

## 2026-10-27-03-54_5254e48

- **Started:** 2026-10-27T03:54:51+00:00
- **Branch:** alternation-studies
- **Commit:** 5254e48232edb837264cc58e70339efb724a1e51
- **Scan:** weights
- **Planned runs:** 140
- **Dataset:** mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** off
- **Results:** `results/2026-10-27-03-54_5254e48/`

Command:

```sh
python src/run_experiments.py --scan weights --dataset mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --workers 12 --no-mlflow --goal 'Check whether ai2 inhibition and output switch each other on and off across unroll steps (Q1), and whether activity or input-dependent signal shrinks with depth because of ai2 versus the w=0 control (Q2).' --method '28 configs (2 variants x 2 schemes x 7 ai2_weight values), T=5, four hidden layers of width 32, 5 epochs per stage, 1 initial class and 1 class per stage, 5 random seeds, MNIST.' --code-changes 'ai2_weight in AutapticLayer/FCNN_AI2/RunConfig, per-epoch accuracy array (epoch, digit), unroll trace arrays stored per run, --scan weights, weight-scan plotting.'
```

### Goal

Check whether ai2 inhibition and output switch each other on and off across unroll steps (Q1), and whether activity or input-dependent signal shrinks with depth because of ai2 versus the w=0 control (Q2).

### Method

28 configs (2 variants x 2 schemes x 7 ai2_weight values), T=5, four hidden layers of width 32, 5 epochs per stage, 1 initial class and 1 class per stage, 5 random seeds, MNIST.

### Code changes

ai2_weight in AutapticLayer/FCNN_AI2/RunConfig, per-epoch accuracy array (epoch, digit), unroll trace arrays stored per run, --scan weights, weight-scan plotting.

## 2026-10-27-04-51_5254e48

- **Started:** 2026-10-27T04:51:13+00:00
- **Branch:** alternation-studies
- **Commit:** 5254e48232edb837264cc58e70339efb724a1e51
- **Scan:** weights
- **Planned runs:** 140
- **Dataset:** fashion_mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** off
- **Results:** `results/2026-10-27-04-51_5254e48/`

Command:

```sh
python src/run_experiments.py --scan weights --dataset fashion_mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --workers 12 --no-mlflow --goal 'Check whether ai2 inhibition and output switch each other on and off across unroll steps (Q1), and whether activity or input-dependent signal shrinks with depth because of ai2 versus the w=0 control (Q2).' --method '28 configs (2 variants x 2 schemes x 7 ai2_weight values), T=5, four hidden layers of width 32, 5 epochs per stage, 1 initial class and 1 class per stage, 5 random seeds, FashionMNIST.' --code-changes 'Same code as the MNIST launch of the same scan (commit unchanged).'
```

### Goal

Check whether ai2 inhibition and output switch each other on and off across unroll steps (Q1), and whether activity or input-dependent signal shrinks with depth because of ai2 versus the w=0 control (Q2).

### Method

28 configs (2 variants x 2 schemes x 7 ai2_weight values), T=5, four hidden layers of width 32, 5 epochs per stage, 1 initial class and 1 class per stage, 5 random seeds, FashionMNIST.

### Code changes

Same code as the MNIST launch of the same scan (commit unchanged).

## 2026-11-17-14-47_6996f49

- **Started:** 2026-11-17T14:47:16+00:00
- **Branch:** in_the_weeds
- **Commit:** 6996f49b381e76b4c348522ebf7beeb216e8c2d9
- **Scan:** width
- **Planned runs:** 105
- **Dataset:** mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-14-47_6996f49/`

Command:

```sh
python src/run_experiments.py --scan width --widths 2 4 8 16 32 64 128 --dataset mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 1 --split-seeds --workers 12 --goal 'Step 1 size pilot (coarse: 1 epoch per stage): find the FCNN width W where catastrophic interference is neither present everywhere nor absent everywhere, using FCNN controls (T=1, both schemes) and matched CNN controls.' --method '7 widths (2, 4, 8, 16, 32, 64, 128), four equal hidden layers, 2 FCNN controls + 1 CNN control with matched channels per width, MNIST, 1 initial class and 1 class per stage, 1 epoch per stage (coarse), 5 random seeds, every seed its own job.' --code-changes 'New: LeakyLayer, mixed dataset helpers, per-layer inhibition recording, --scan width/incremental, --split-seeds, --epochs-per-stage, --train-fraction, num_classes in models.'
```

### Goal

Step 1 size pilot (coarse: 1 epoch per stage): find the FCNN width W where catastrophic interference is neither present everywhere nor absent everywhere, using FCNN controls (T=1, both schemes) and matched CNN controls.

### Method

7 widths (2, 4, 8, 16, 32, 64, 128), four equal hidden layers, 2 FCNN controls + 1 CNN control with matched channels per width, MNIST, 1 initial class and 1 class per stage, 1 epoch per stage (coarse), 5 random seeds, every seed its own job.

### Code changes

New: LeakyLayer, mixed dataset helpers, per-layer inhibition recording, --scan width/incremental, --split-seeds, --epochs-per-stage, --train-fraction, num_classes in models.

### Outcome note (appended by hand)

Aborted run, no valid result beyond the first 12 runs.
The agent edited tracked files in the working tree while the launch was running, so every later job refused to start (the launcher's per-job clean-tree check).
12 of 105 runs finished (width 2 FCNN controls and CNN controls); 93 jobs failed with `DirtyTreeError`.
The pilot is relaunched from a clean detached worktree of the same repository (`/home/vscode/runner`, symlinked to the same `results/`), so development no longer touches the launched tree.

## 2026-11-17-14-54_02ca940

- **Started:** 2026-11-17T14:54:09+00:00
- **Branch:** detached
- **Commit:** 02ca94006525d58b72ed78f1261f2fea2ca22eb6
- **Scan:** width
- **Planned runs:** 105
- **Dataset:** mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-14-54_02ca940/`

Command:

```sh
python src/run_experiments.py --scan width --widths 2 4 8 16 32 64 128 --dataset mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 1 --split-seeds --workers 12 --goal 'Step 1 size pilot (coarse: 1 epoch per stage), relaunch of an aborted launch: find the FCNN width W where catastrophic interference is neither present everywhere nor absent everywhere, using FCNN controls (T=1, both schemes) and matched CNN controls.' --method '7 widths (2, 4, 8, 16, 32, 64, 128), four equal hidden layers, 2 FCNN controls + 1 CNN control with matched channels per width, MNIST, 1 initial class and 1 class per stage, 1 epoch per stage (coarse), 5 random seeds, every seed its own job. Launched from a detached worktree (/home/vscode/runner) so development edits cannot dirty the launched tree.' --code-changes 'Same code as the aborted launch 2026-11-17-14-47_6996f49 (plus analysis and plotting modules that the pilot does not run): LeakyLayer, mixed dataset helpers, per-layer inhibition recording, --scan width/incremental, --split-seeds, --epochs-per-stage, --train-fraction, num_classes in models.'
```

### Goal

Step 1 size pilot (coarse: 1 epoch per stage), relaunch of an aborted launch: find the FCNN width W where catastrophic interference is neither present everywhere nor absent everywhere, using FCNN controls (T=1, both schemes) and matched CNN controls.

### Method

7 widths (2, 4, 8, 16, 32, 64, 128), four equal hidden layers, 2 FCNN controls + 1 CNN control with matched channels per width, MNIST, 1 initial class and 1 class per stage, 1 epoch per stage (coarse), 5 random seeds, every seed its own job. Launched from a detached worktree (/home/vscode/runner) so development edits cannot dirty the launched tree.

### Code changes

Same code as the aborted launch 2026-11-17-14-47_6996f49 (plus analysis and plotting modules that the pilot does not run): LeakyLayer, mixed dataset helpers, per-layer inhibition recording, --scan width/incremental, --split-seeds, --epochs-per-stage, --train-fraction, num_classes in models.

## 2026-11-17-15-15_f7ca382

- **Started:** 2026-11-17T15:15:43+00:00
- **Branch:** detached
- **Commit:** f7ca382fb86dfb107a4112b022f7485fbfc9473d
- **Scan:** incremental
- **Planned runs:** 35
- **Dataset:** mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-15-15_f7ca382/`

Command:

```sh
python src/run_experiments.py --scan incremental --width 12 --leaky-decays 0.9 --dataset mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 1 --split-seeds --workers 12 --goal 'Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, mnist, width 12.' --method 'Coarse: 1 epoch per stage (exhaustive uses 5), mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.' --code-changes 'Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.'
```

### Goal

Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, mnist, width 12.

### Method

Coarse: 1 epoch per stage (exhaustive uses 5), mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.

### Code changes

Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.

## 2026-11-17-15-22_f7ca382

- **Started:** 2026-11-17T15:22:42+00:00
- **Branch:** detached
- **Commit:** f7ca382fb86dfb107a4112b022f7485fbfc9473d
- **Scan:** incremental
- **Planned runs:** 35
- **Dataset:** fashion_mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-15-22_f7ca382/`

Command:

```sh
python src/run_experiments.py --scan incremental --width 12 --leaky-decays 0.9 --dataset fashion_mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 1 --split-seeds --workers 12 --goal 'Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, fashion_mnist, width 12.' --method 'Coarse: 1 epoch per stage (exhaustive uses 5), fashion_mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.' --code-changes 'Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.'
```

### Goal

Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, fashion_mnist, width 12.

### Method

Coarse: 1 epoch per stage (exhaustive uses 5), fashion_mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.

### Code changes

Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.

## 2026-11-17-15-29_f7ca382

- **Started:** 2026-11-17T15:29:47+00:00
- **Branch:** detached
- **Commit:** f7ca382fb86dfb107a4112b022f7485fbfc9473d
- **Scan:** incremental
- **Planned runs:** 35
- **Dataset:** mixed
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-15-29_f7ca382/`

Command:

```sh
python src/run_experiments.py --scan incremental --width 12 --leaky-decays 0.9 --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 1 --split-seeds --workers 12 --train-fraction 0.25 --goal 'Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, mixed, width 12.' --method 'Coarse: 1 epoch per stage (exhaustive uses 5), 25 percent of every stage training set (exhaustive uses all), mixed, 1 initial class and 1 class per stage in a random order per seed (20 stages), width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.' --code-changes 'Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.'
```

### Goal

Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, mixed, width 12.

### Method

Coarse: 1 epoch per stage (exhaustive uses 5), 25 percent of every stage training set (exhaustive uses all), mixed, 1 initial class and 1 class per stage in a random order per seed (20 stages), width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.

### Code changes

Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.

## 2026-11-17-16-00_ef03c45

- **Started:** 2026-11-17T16:00:37+00:00
- **Branch:** detached
- **Commit:** ef03c454b43189709167b42623f1373173615ee1
- **Scan:** incremental
- **Planned runs:** 55
- **Dataset:** mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-16-00_ef03c45/`

Command:

```sh
python src/run_experiments.py --scan incremental --width 12 --leaky-decays 0.5 0.9 0.99 --dataset mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 5 --split-seeds --workers 12 --goal 'Exhaustive run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.5, 0.9, 0.99) against FCNN and CNN controls, mnist, width 12, regenerating the coarse figures with full training.' --method 'Exhaustive: 5 epochs per stage, all training examples, mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 11 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 6 leaky), 5 random seeds shared by all configs, every seed its own job.' --code-changes 'Launched from a detached worktree at the commit recorded here; code as in the coarse launches (LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan) plus figure and documentation changes.'
```

### Goal

Exhaustive run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.5, 0.9, 0.99) against FCNN and CNN controls, mnist, width 12, regenerating the coarse figures with full training.

### Method

Exhaustive: 5 epochs per stage, all training examples, mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 11 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 6 leaky), 5 random seeds shared by all configs, every seed its own job.

### Code changes

Launched from a detached worktree at the commit recorded here; code as in the coarse launches (LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan) plus figure and documentation changes.

## 2026-11-17-16-44_ef03c45

- **Started:** 2026-11-17T16:44:47+00:00
- **Branch:** detached
- **Commit:** ef03c454b43189709167b42623f1373173615ee1
- **Scan:** incremental
- **Planned runs:** 55
- **Dataset:** fashion_mnist
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-16-44_ef03c45/`

Command:

```sh
python src/run_experiments.py --scan incremental --width 12 --leaky-decays 0.5 0.9 0.99 --dataset fashion_mnist --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 5 --split-seeds --workers 12 --goal 'Exhaustive run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.5, 0.9, 0.99) against FCNN and CNN controls, fashion_mnist, width 12, regenerating the coarse figures with full training.' --method 'Exhaustive: 5 epochs per stage, all training examples, fashion_mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 11 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 6 leaky), 5 random seeds shared by all configs, every seed its own job.' --code-changes 'Launched from a detached worktree at the commit recorded here; code as in the coarse launches (LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan) plus figure and documentation changes.'
```

### Goal

Exhaustive run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.5, 0.9, 0.99) against FCNN and CNN controls, fashion_mnist, width 12, regenerating the coarse figures with full training.

### Method

Exhaustive: 5 epochs per stage, all training examples, fashion_mnist, 1 initial class and 1 class per stage, width 12 from the size pilot (four equal hidden layers), 11 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 6 leaky), 5 random seeds shared by all configs, every seed its own job.

### Code changes

Launched from a detached worktree at the commit recorded here; code as in the coarse launches (LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan) plus figure and documentation changes.

## 2026-11-17-17-28_ef03c45

- **Started:** 2026-11-17T17:28:55+00:00
- **Branch:** detached
- **Commit:** ef03c454b43189709167b42623f1373173615ee1
- **Scan:** incremental
- **Planned runs:** 55
- **Dataset:** mixed
- **Seeds:** 5 random seeds per config
- **Initial classes / classes per stage:** 1 / 1
- **Workers:** 12
- **MLflow:** on
- **Results:** `results/2026-11-17-17-28_ef03c45/`

Command:

```sh
python src/run_experiments.py --scan incremental --width 12 --leaky-decays 0.5 0.9 0.99 --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --epochs-per-stage 5 --split-seeds --workers 12 --goal 'Exhaustive run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.5, 0.9, 0.99) against FCNN and CNN controls, mixed, width 12, regenerating the coarse figures with full training.' --method 'Exhaustive: 5 epochs per stage, all training examples, mixed, 1 initial class and 1 class per stage in a random order per seed (20 stages), width 12 from the size pilot (four equal hidden layers), 11 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 6 leaky), 5 random seeds shared by all configs, every seed its own job.' --code-changes 'Launched from a detached worktree at the commit recorded here; code as in the coarse launches (LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan) plus figure and documentation changes.'
```

### Goal

Exhaustive run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.5, 0.9, 0.99) against FCNN and CNN controls, mixed, width 12, regenerating the coarse figures with full training.

### Method

Exhaustive: 5 epochs per stage, all training examples, mixed, 1 initial class and 1 class per stage in a random order per seed (20 stages), width 12 from the size pilot (four equal hidden layers), 11 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 6 leaky), 5 random seeds shared by all configs, every seed its own job.

### Code changes

Launched from a detached worktree at the commit recorded here; code as in the coarse launches (LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan) plus figure and documentation changes.

### Outcome note (hand-written, 2026-11-17-17-28_ef03c45)

The launch ended at about 20:12 UTC with exit status 1.
MLflow raised "database is locked" in 7 of the 55 jobs (the first at 17:30), and the launcher then continued those jobs without MLflow, so the `.h5` files are the record for them.
All 55 `.h5` files exist and each holds 100 epochs of per-class accuracy (20 stages × 5 epochs).
Because of the non-zero exit, the chain script did not plot; the figures in `results/plots/exhaustive/*_mixed*` were made by hand with `src/plot_incremental.py`.

## 2026-11-24-18-18_e0da58e

- **Started:** 2026-11-24T18:18:56+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 25
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-18-18_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.0 0.25 0.5 0.75 0.99 --goal 'Leakage search, step 1: accuracy of the leaky-integrate ai2 network over a decay grid, to find the best-neighbour pair for bisection.' --method 'Leaky ai2, relu_sigmoid, decay in [0.0, 0.25, 0.5, 0.75, 0.99] (0.99 stands in for 1, which the layer forbids), W=12, four equal hidden layers, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, step 1: accuracy of the leaky-integrate ai2 network over a decay grid, to find the best-neighbour pair for bisection.

### Method

Leaky ai2, relu_sigmoid, decay in [0.0, 0.25, 0.5, 0.75, 0.99] (0.99 stands in for 1, which the layer forbids), W=12, four equal hidden layers, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-18-21_e0da58e

- **Started:** 2026-11-24T18:21:32+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 25
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-18-21_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.0 0.25 0.5 0.75 0.99 --goal 'Leakage search, step 1: accuracy of the leaky-integrate ai2 network over a decay grid, to find the best-neighbour pair for bisection.' --method 'Leaky ai2, relu_sigmoid, decay in [0.0, 0.25, 0.5, 0.75, 0.99] (0.99 stands in for 1, which the layer forbids), W=12, four equal hidden layers, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, step 1: accuracy of the leaky-integrate ai2 network over a decay grid, to find the best-neighbour pair for bisection.

### Method

Leaky ai2, relu_sigmoid, decay in [0.0, 0.25, 0.5, 0.75, 0.99] (0.99 stands in for 1, which the layer forbids), W=12, four equal hidden layers, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-18-55_e0da58e

- **Started:** 2026-11-24T18:55:39+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 5
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-18-55_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.87 --goal 'Leakage search, bisection step 1 of 5: accuracy at the midpoint 0.870000 of [0.75, 0.99].' --method 'Leaky ai2, relu_sigmoid, decay 0.870000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, bisection step 1 of 5: accuracy at the midpoint 0.870000 of [0.75, 0.99].

### Method

Leaky ai2, relu_sigmoid, decay 0.870000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-19-05_e0da58e

- **Started:** 2026-11-24T19:05:01+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 5
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-19-05_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.9299999999999999 --goal 'Leakage search, bisection step 2 of 5: accuracy at the midpoint 0.930000 of [0.87, 0.99].' --method 'Leaky ai2, relu_sigmoid, decay 0.930000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, bisection step 2 of 5: accuracy at the midpoint 0.930000 of [0.87, 0.99].

### Method

Leaky ai2, relu_sigmoid, decay 0.930000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-19-14_e0da58e

- **Started:** 2026-11-24T19:14:04+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 5
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-19-14_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.96 --goal 'Leakage search, bisection step 3 of 5: accuracy at the midpoint 0.960000 of [0.9299999999999999, 0.99].' --method 'Leaky ai2, relu_sigmoid, decay 0.960000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, bisection step 3 of 5: accuracy at the midpoint 0.960000 of [0.9299999999999999, 0.99].

### Method

Leaky ai2, relu_sigmoid, decay 0.960000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-19-23_e0da58e

- **Started:** 2026-11-24T19:23:17+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 5
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-19-23_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.975 --goal 'Leakage search, bisection step 4 of 5: accuracy at the midpoint 0.975000 of [0.96, 0.99].' --method 'Leaky ai2, relu_sigmoid, decay 0.975000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, bisection step 4 of 5: accuracy at the midpoint 0.975000 of [0.96, 0.99].

### Method

Leaky ai2, relu_sigmoid, decay 0.975000, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-19-32_e0da58e

- **Started:** 2026-11-24T19:32:30+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 5
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-19-32_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --models leaky --leaky-decays 0.9824999999999999 --goal 'Leakage search, bisection step 5 of 5: accuracy at the midpoint 0.982500 of [0.975, 0.99].' --method 'Leaky ai2, relu_sigmoid, decay 0.982500, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Leakage search, bisection step 5 of 5: accuracy at the midpoint 0.982500 of [0.975, 0.99].

### Method

Leaky ai2, relu_sigmoid, decay 0.982500, W=12, mixed 20-class dataset, cumulative protocol, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-19-41_e0da58e

- **Started:** 2026-11-24T19:41:40+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-19-41_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 2 --leaky-decays 0.99 --protocol cumulative --goal 'Main comparison, cumulative protocol, W=2: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 2, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, cumulative protocol, W=2: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 2, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-20-05_e0da58e

- **Started:** 2026-11-24T20:05:41+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-20-05_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 4 --leaky-decays 0.99 --protocol cumulative --goal 'Main comparison, cumulative protocol, W=4: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 4, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, cumulative protocol, W=4: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 4, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-20-30_e0da58e

- **Started:** 2026-11-24T20:30:18+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-20-30_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 8 --leaky-decays 0.99 --protocol cumulative --goal 'Main comparison, cumulative protocol, W=8: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 8, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, cumulative protocol, W=8: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 8, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-20-56_e0da58e

- **Started:** 2026-11-24T20:56:30+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** cumulative
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-20-56_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --leaky-decays 0.99 --protocol cumulative --goal 'Main comparison, cumulative protocol, W=12: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 12, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, cumulative protocol, W=12: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 12, mixed 20-class dataset, 1 initial class and 1 class per stage, cumulative, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-21-24_e0da58e

- **Started:** 2026-11-24T21:24:06+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** single_class
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-21-24_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 2 --leaky-decays 0.99 --protocol single_class --goal 'Main comparison, single_class protocol, W=2: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 2, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, single_class protocol, W=2: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 2, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-21-33_e0da58e

- **Started:** 2026-11-24T21:33:11+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** single_class
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-21-33_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 4 --leaky-decays 0.99 --protocol single_class --goal 'Main comparison, single_class protocol, W=4: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 4, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, single_class protocol, W=4: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 4, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-21-42_e0da58e

- **Started:** 2026-11-24T21:42:15+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** single_class
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-21-42_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 8 --leaky-decays 0.99 --protocol single_class --goal 'Main comparison, single_class protocol, W=8: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 8, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, single_class protocol, W=8: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 8, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

## 2026-11-24-21-51_e0da58e

- **Started:** 2026-11-24T21:51:42+00:00
- **Branch:** single_class_learning
- **Commit:** e0da58e07beaa00fa46b69818bb360f0f88c64d4
- **Scan:** incremental
- **Planned runs:** 20
- **Dataset:** mixed
- **Seeds:** explicit seeds [972702667, 713491465, 1550456259, 1028926849, 1495001594] per config
- **Initial classes / classes per stage:** 1 / 1
- **Protocol:** single_class
- **Workers:** 24
- **MLflow:** off
- **Results:** `results/2026-11-24-21-51_e0da58e/`

Command:

```sh
python src/run_experiments.py --scan incremental --schemes relu_sigmoid --dataset mixed --initial-classes 1 --classes-per-stage 1 --num-seeds 5 --seeds 972702667 713491465 1550456259 1028926849 1495001594 --epochs-per-stage 5 --split-seeds --workers 24 --no-mlflow --width 12 --leaky-decays 0.99 --protocol single_class --goal 'Main comparison, single_class protocol, W=12: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.' --method 'Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 12, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.' --code-changes 'Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.'
```

### Goal

Main comparison, single_class protocol, W=12: final accuracy and per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN.

### Method

Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay 0.990000, tuned at W=12 only), FCNN control and CNN control with matched channels, relu_sigmoid, four hidden layers of width 12, mixed 20-class dataset, 1 initial class and 1 class per stage, single_class, 5 epochs per stage, 5 seeds.

### Code changes

Single-class protocol (--protocol single_class), per-neuron activity-rate recording (activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental scan, and the leakage-search driver scripts/run_all_launches.py.

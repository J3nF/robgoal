# Single-class learning, leakage search and activity rates: status

Status on 2026-11-24: steps 1-4 are done, the launch machinery and the plotting code are done and
tested on synthetic data, and **no launch has been run in this workspace**, so there are no
results, figures or findings yet. The 14 launches (about 10 h) are meant to be run by the user
with `scripts/run_all_launches.py`.

## Step 1: is single-class learning in the repository?

Not before commit `73a4706`; every stage was cumulative.

- `src/data.py:81-88`: `Stage.train_subset` holds "every digit in `digits_seen`".
- `src/data.py:163-196`: `build_stages` accumulates `digits_seen |= new_digits`, and `_build_stage`
  indexes the training data by all of `digits_seen`.
- `src/train.py:50`: training iterates `stage.train_subset`, with no other protocol.
- `docs/old-lab-book.md:131-133` documents the protocol as cumulative ("not a replacement").
- `TRIAGE.md:72-84` names the cumulative replay as a problem and proposes a replay-free mode as
  follow-up, "not yet done". `scan-list.md` and the other docs have no such protocol.

The option now exists: `--protocol single_class` and `data.restrict_to_new_classes`
(`src/data.py:229`), with tests in `tests/test_single_class.py`.

## Step 2: past single-class runs

None. The search covered `docs/lab-book.md`, `docs/old-lab-book.md` and `results/*/`. Every
launch before this branch used `build_stages`, so even "1 initial class, 1 per stage" runs
(for example `2026-11-17-17-28_ef03c45`) are cumulative. Older run files carry no `protocol` key.

## Figures to be produced

`uv run --extra cpu python src/plot_study.py <8 main launch dirs> --leakage results/leakage_search.json --out-dir results/plots/single_class_study`

| Figure files | Step | Content |
| --- | --- | --- |
| `{protocol}_layer_hist_w{W}` | 7.1 | per-layer neuron activity rates, train and test, shared y |
| `{protocol}_network_hist_w{W}` | 7.2 | overall rates per network, shared y |
| `{protocol}_gini_mean`, `{protocol}_gini_var` | 7.3, 7.4 | Gini heat maps, width x network |
| `{protocol}_accuracy`, `{protocol}_accuracy_variance` | 7.5 | final accuracy and between-seed variance |
| `{protocol}_inhibition_correlation` | 8 | accuracy ratio against final inhibition, with Pearson and Spearman |
| `leakage_bisection_steps`, `leakage_all_decays` | 5 | bisection step and every tested decay against accuracy |

## Findings

None yet; they need the run data. The write-up must give numbers with seed intervals (n=5, no
significance claims), say that 0.99 stands in for n/4 = 1 and that the best decay was tuned at W=12
only, and state plainly whether inhibition and accuracy loss are correlated.

## Deviations, skipped steps and caveats

- Steps 5-8 are not run: the launches (step 5, 6) have not been executed here, so steps 5, 7 and 8
  have code and synthetic-data tests only.
- The launcher labels runs with the decay rounded to 3 decimals, so late bisection midpoints can
  share a label; the recorded config keeps the exact value.
- The CNN hook tells `conv1` from `conv2` by pooled size (14 vs 7); it breaks silently if the input
  size or pooling changes.
- Training-phase activity rates are collected while the weights change within each stage.

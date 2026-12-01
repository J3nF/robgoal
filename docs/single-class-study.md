# Single-class learning, leakage search and activity rates

All 14 launches of `src/runs/2026-11-24-single_class_learning-all_launches.py` finished (launch ids in `results/pipeline_state.json`,
lab-book entries `2026-11-24-18-21_e0da58e` to `2026-11-24-21-51_e0da58e`), each with all 5 seeds in
every cell (`results/plots/2026-11-24-single_class_study/completeness.txt` says "complete"). Seeds are the five of the
17 Nov launches; n=5, so the numbers below are seed intervals, not significance claims. "sd" is the
population standard deviation over seeds, except in the leakage table (sample std, as the driver wrote it).

## Step 1: is single-class learning in the repository?

Not before commit `73a4706`; every stage was cumulative.

- `src/lib/data.py:81-88`: `Stage.train_subset` holds "every digit in `digits_seen`".
- `src/lib/data.py:163-196`: `build_stages` accumulates `digits_seen |= new_digits`, and `_build_stage`
  indexes the training data by all of `digits_seen`.
- `src/lib/train.py:50`: training iterates `stage.train_subset`, with no other protocol.
- `docs/old-lab-book.md:131-133` documents the protocol as cumulative ("not a replacement").
- `TRIAGE.md:72-84` names the cumulative replay as a problem and proposes a replay-free mode as
  follow-up, "not yet done". `scan-list.md` and the other docs have no such protocol.

The option now exists: `--protocol single_class` and `data.restrict_to_new_classes`
(`src/lib/data.py:229`), with tests in `tests/test_single_class.py`.

## Step 2: past single-class runs

None. The search covered `docs/lab-book.md`, `docs/old-lab-book.md` and `results/*/`. Every
launch before this branch used `build_stages`, so even "1 initial class, 1 per stage" runs
(for example `2026-11-17-17-28_ef03c45`) are cumulative. Older run files carry no `protocol` key.

## Figures

Made by `src/plots/plot_study.py` into `results/plots/2026-11-24-single_class_study/` (PNG and PDF of each).

| Figure files | Step | Content |
| --- | --- | --- |
| `{protocol}_layer_hist_w{W}` | 7.1 | per-layer neuron activity rates, train and test, shared y |
| `{protocol}_network_hist_w{W}` | 7.2 | overall rates per network, shared y |
| `{protocol}_gini_mean`, `{protocol}_gini_var` | 7.3, 7.4 | Gini heat maps, width x network |
| `{protocol}_accuracy`, `{protocol}_accuracy_variance` | 7.5 | final accuracy and between-seed variance |
| `{protocol}_inhibition_correlation` | 8 | accuracy ratio against final inhibition, Pearson and Spearman |
| `leakage_bisection_steps`, `leakage_all_decays` | 5 | bisection step and every tested decay against accuracy |

`correlations.json` holds every coefficient and p-value.

## Findings

### Leakage search (step 5, W=12, cumulative)

Best decay: **0.99**, final accuracy 0.865 (seeds 0.858 to 0.869). 0.99 stands in for n/4 = 1, which the
layer forbids. The decay was tuned at W=12 only and is used at all widths.

| decay | mean | std | seed range |
| --- | --- | --- | --- |
| 0 | 0.548 | 0.041 | 0.490-0.600 |
| 0.25 | 0.464 | 0.097 | 0.363-0.613 |
| 0.5 | 0.670 | 0.047 | 0.619-0.735 |
| 0.75 | 0.785 | 0.029 | 0.739-0.817 |
| 0.87 (step 1) | 0.819 | 0.011 | 0.806-0.828 |
| 0.93 (step 2) | 0.847 | 0.011 | 0.829-0.855 |
| 0.96 (step 3) | 0.856 | 0.009 | 0.846-0.868 |
| 0.975 (step 4) | 0.859 | 0.006 | 0.852-0.869 |
| 0.9825 (step 5) | 0.853 | 0.005 | 0.847-0.859 |
| 0.99 | 0.865 | 0.004 | 0.858-0.869 |

The best-neighbour pair was (0.75, 0.99). Accuracy rises with decay from 0.25 up, and the best value is the
upper edge of the searched range, so the bisection found nothing better than the grid point. Decays 0.96 to
0.99 overlap within seed spread. The search says "more leakage memory is better up to the largest allowed
value", not that 0.99 is a sharp optimum.

### Cumulative protocol (step 7.5)

Final accuracy, mean (sd) over 5 seeds:

| W | unrolled ai2 | leaky ai2 (0.99) | FCNN control | CNN control |
| --- | --- | --- | --- | --- |
| 2 | 0.081 (0.041) | 0.084 (0.068) | 0.116 (0.056) | 0.878 (0.013) |
| 4 | 0.166 (0.112) | 0.265 (0.198) | 0.316 (0.192) | 0.914 (0.002) |
| 8 | 0.788 (0.017) | 0.770 (0.070) | 0.691 (0.263) | 0.928 (0.003) |
| 12 | 0.869 (0.007) | 0.865 (0.004) | 0.867 (0.008) | 0.933 (0.006) |

- At W=2 and W=4 every FCNN-type network is near collapse with large seed spread, and none of the ai2
  networks is better than the FCNN control: the differences are inside the seed spread.
- At W=8 the ai2 networks have a higher mean than the FCNN control (0.79 and 0.77 against 0.69), but the control's
  sd is 0.26 (some seeds learn, some collapse), so with 5 seeds this is not a clear advantage.
- At W=12 all three FCNN-type networks are indistinguishable (0.865 to 0.869).
- The CNN control is best at every width, including W=2 (0.878). Its matched channels give it far more
  neurons than the FCNN-type networks (294 to 1,470 per run against 8 to 48).

### Single-class protocol (steps 7.5 and 8)

**Every network is at chance.** Final accuracy is 0.050 for all four networks at every width, except
CNN W=8 0.052 (sd 0.004), CNN W=12 0.054 (0.007) and unrolled W=12 0.058 (0.017; one seed reached 0.092).
The final average accuracy is the mean over the 20 classes. For the unrolled W=12 run I checked that the
last stage's class has accuracy 1 and all other classes 0, which gives exactly 1/20 = 0.05: with no replay each
network forgets all earlier classes completely and predicts only the last one. The protocol therefore
separates none of the networks on final accuracy, and the accuracy and accuracy-variance heat maps for it are
nearly constant.

Consequences:
- The accuracy ratio ai2/FCNN is exactly or almost exactly 1 for every run, so the correlation with inhibition is
  **NaN (constant ratio) at W=2, 4 and 8 and for every leaky row**. Defined rows: W=12 with both types pooled
  (r = -0.29, p = 0.42, n = 10), W=12 unrolled (r = 0.29, p = 0.64, n = 5), and over all widths both types (r = -0.08,
  p = 0.61, n = 40) and unrolled (r = -0.01, p = 0.95, n = 20). The only variation behind them is the one W=12 seed
  that reached 0.092. The single-class step 8 figure is not informative, and I make no claim from it.
- The single-class Gini values describe networks that all collapsed to the same failure, not different
  strategies. Gini of mean activity grows with width for every network (0.64 to 0.67 at W=2 to 0.71 to
  0.87 at W=12), and the leaky network has the lowest value at W=12 (0.708 against 0.836 to 0.868). Gini
  of activity variance follows the same order (0.875 leaky against 0.925 to 0.931 for unrolled and FCNN, CNN 0.876).
  With n=5 and sd of 0.02 to 0.06 these are descriptive only.

### Activity-rate inequality, cumulative (steps 7.3 and 7.4)

| W | Gini of mean: unrolled / leaky / FCNN / CNN | Gini of variance: same order |
| --- | --- | --- |
| 2 | 0.61 / 0.66 / 0.58 / 0.29 | 0.73 / 0.77 / 0.72 / 0.45 |
| 4 | 0.76 / 0.62 / 0.55 / 0.38 | 0.86 / 0.75 / 0.67 / 0.50 |
| 8 | 0.35 / 0.33 / 0.43 / 0.39 | 0.42 / 0.56 / 0.48 / 0.52 |
| 12 | 0.30 / 0.24 / 0.29 / 0.40 | 0.32 / 0.36 / 0.33 / 0.55 |

The Gini of the FCNN-type networks is high (0.55 to 0.76) at W=2 and W=4, where they collapse, and falls to 0.24 to 0.35 at
W=12, where they learn; the CNN stays between 0.29 and 0.40. So in this data, high inequality of neuron
activity goes with failed learning at small width. I have not tested whether it is a cause. The per-seed sd at W=2 to 8
is 0.06 to 0.24, so differences between the three FCNN-type networks at one width are within seed spread.

The histograms (e.g. `cumulative_layer_hist_w12`) show FCNN-type activity rates spread over roughly 0 to 10 and
leaky ai2 over a smaller range (0 to about 3.5), consistent with its inhibition. Training and test rates have
similar shapes.

### Inhibition against accuracy ratio (step 8, cumulative)

**No evidence that inhibition and accuracy loss are correlated.** Per width, with both ai2 types pooled (n=10),
Pearson r is 0.16, 0.20, -0.01 and -0.22 (p from 0.55 to 0.97) and Spearman rho is -0.17, 0.11, 0.38 and -0.16
(p from 0.28 to 0.76). Pooled over all widths (n=40): r = 0.12 (p = 0.48), rho = 0.13 (p = 0.43). Separately,
the leaky network pooled over widths has r = 0.36 (p = 0.12), rho = 0.40 (p = 0.08), and the unrolled r = -0.16
(p = 0.50), rho = -0.20 (p = 0.41). The leaky sign is positive, the opposite of "more inhibition, more loss".
Per width and type (n=5) the coefficients change sign between widths with p values of 0.09 or more.

Two cautions: the final inhibition mean separates the networks more than it separates the seeds (about 0.05 for
unrolled and 0.4 to 0.5 for leaky at W>=8), so the x-values cluster by network type. A few ratios of 2 to 5
come from seeds where the FCNN control collapsed (small denominator) and dominate the Pearson coefficients.

## Deviations, skipped steps and caveats

- No step was skipped. The single-class protocol was run and plotted as specified, but it is uninformative:
  all networks end at chance (above), so step 7.5 and step 8 carry no contrast for it.
- The correlation rows for single-class are NaN where the ratio is constant; the code returns NaN instead of
  a coefficient.
- The main comparison used the best decay of 0.99 (the exact value is recorded in each run's config).
- Bisection midpoints are in `leakage_search.json` under rounded-looking keys such as `0.9299999999999999`
  (floating-point midpoint arithmetic); the values are correct.
- The launches were made from commit `e0da58e`, which contains the plotting module, so figures and runs share code.
- The decay was tuned at W=12 with the cumulative protocol only.
- The CNN hook tells `conv1` from `conv2` by pooled size (14 vs 7); it breaks silently if the input size or
  pooling changes. Training-phase activity rates are collected while the weights change within each stage.
- Gini is computed on pooled neurons of all hidden layers of a run, test-phase last stage; the CNN's
  per-position neurons outnumber the FCNN-type ones by a factor of 30 or more, so the Gini of different network
  types is not between equally sized populations.

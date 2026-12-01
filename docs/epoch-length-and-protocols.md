# Epoch Length, Training Protocols, and the Leakage Grid

Status: the epoch rule and the two new protocols are implemented.
The leakage grid is implemented, and no launch has used it yet.

## Notation

- $s$: stage index, counted from 0 in the code.
- $k_s$: number of classes seen at stage $s$.
- $n_\text{ep}$: examples per epoch (`examples_per_epoch`).
- $B$: batch size (`batch_size`, default 128).
- $q$: share of an epoch taken by the classes a stage introduces (`new_class_share`, default 0.8).
- $r$: replay decay of `spaced_new` (`replay_decay`, default 0.5).
- $a$: age of an old class at stage $s$, the number of stages since it was introduced.

## Why Epochs Had to Change

Under the cumulative protocol an epoch used to be one pass over every class seen so far, so epochs grew with the stage.
With one initial class and one class per stage, an MNIST epoch held about 6000 examples at stage 0 and about 60000 at stage 9.
An epoch at stage 9 therefore meant ten times as many gradient steps as at stage 0, and "5 epochs per stage" did not mean the same amount of training at different stages.
The `single_class` protocol had the opposite property: its epochs held one class, between 5421 and 6742 examples for MNIST (counted from `data/MNIST/raw/train-labels-idx1-ubyte`).

Equal epoch length removes this difference, so every epoch in every stage and protocol now shows the same number of examples.

## The Epoch Rule

Every epoch draws $n_\text{ep}$ examples from the stage's training subset, and `RunConfig.examples_per_epoch` records $n_\text{ep}$ in every run file.
The field defaults to `None`, which is the legacy rule (one shuffled pass), so old configs and old run files stay valid.
The command-line option `--examples-per-epoch` takes an integer or `full_pass`, the name of the legacy rule, and its default for new launches is 6000.

The following choices are decisions, not the only possible ones.

1. **Value 6000:** it is about one MNIST class, which is the epoch the single-class protocol already had.
2. **Uniform over examples:** the cumulative draw is proportional to class size, because the sample comes from the pooled subset.
   The alternative, balanced per class, gives small classes a larger share than their data suggests.
3. **Fresh subset per epoch:** each epoch draws without replacement from the subset, so over several epochs the network sees different examples.
   A fixed subset would shrink the effective training set.
4. **Replacement when the subset is smaller:** when a stage holds fewer than $n_\text{ep}$ examples, the whole epoch is drawn with replacement, so duplicates occur.
   This happens for `single_class` in MNIST for the classes with fewer than 6000 examples, such as class 5 with 5421, and at stage 0 for class 0 with 5923.
   Capping the epoch would have broken the rule that every epoch has the same length.

The draw uses the global torch generator, which `torch.manual_seed(seed)` sets at the start of each run, so a seed fixes every epoch's examples.
The last batch of an epoch is partial, so an epoch has $\lceil n_\text{ep} / B \rceil$ gradient steps, which is 47 for 6000 and 128.

## Interaction with the Adaptive Training Specification

`docs/adaptive-training-spec.md` measures training time in units $u$ of a fixed number of gradient steps.
Fixed epoch length does not change that definition, since the step counter already runs across epoch boundaries.
It does make an epoch a constant number of steps, so $u$ can be a whole number of epochs (47 steps at the default) and the epoch counts $n_\text{extra}$ and $n_\text{max}$ mean the same learning at every stage.

The spec's open question is the share of the newest class per unit, which falls as $1/k_s$ under cumulative sampling.
Fixed epoch length does not answer it.
Under the uniform draw the newest class receives about $n_\text{ep} / k_s$ examples per epoch, so the confound is the same per step as before.
Per epoch it is worse than the legacy rule, where the newest class saw all of its roughly 6000 examples in every epoch whatever the stage.
The protocols described below fix the newest class's share and remove the confound for the stages after the first.

## Between Cumulative and Single-Class Training

The cumulative protocol forgets little but shows the newest class only $1/k_s$ of the time, and the single-class protocol shows only the newest class and forgets everything else.
The two new protocols sit between them: every epoch has $n_\text{ep}$ examples, and the stage's data is the cumulative subset, but the classes take fixed shares of each epoch.
Both protocols need an integer `--examples-per-epoch`, because shares of an epoch are meaningless for the legacy pass, and the launcher refuses `full_pass` for them before it creates a launch.

In `mostly_new`, the classes a stage introduces take the share $q$ of every epoch, split evenly among them, and all older classes split $1 - q$ evenly (balanced per class).
Stage 0 has no older classes, so its new classes take everything.
The weight applies to each old class separately, so with several classes introduced in one stage (for example the 5 initial classes), each of them gets the full age weight and that stage takes a proportionally larger part of the old budget.
The shares are computed by `data.get_class_shares`, applied to the stages by `data.apply_class_shares`, and the epoch is drawn by `data.draw_epoch`, which rounds the counts with largest remainders.
At $n_\text{ep} = 6000$ and $q = 0.8$, a stage after the first shows its new class 4800 times and splits 1200 examples over the older classes.
A class whose pool is smaller than its count is drawn with replacement.

In `spaced_new`, the older classes' share $1 - q$ is split by age.
An old class of age $a$ gets the weight $r^{a-1}$, normalised over the old classes, so the budget stays $1 - q$ and older classes appear less often.
The researcher chose this geometric rule with $r = 0.5$ over the Leitner alternative below.
The Leitner rule replays a class only at stages whose age is 1, 2, 4, or 8, and splits the old budget evenly over the classes due at that stage.
It is not implemented.

Both rules are shown below for the default $q = 0.8$ with one class per stage.
Each cell is the percentage of an epoch that one old class of that age takes at that stage (the stage number is $s$, so stage $s$ has the ages 1 to $s$), and the column "New" is the newest class.
The cells are computed from the formulas above, not measured.

Geometric rule, $r = 0.5$ (implemented as `spaced_new`):

| Stage | New | Age 1 | Age 2 | Age 3 | Age 4 | Age 5 | Age 6 | Age 7 | Age 8 | Age 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 80.00 | 20.00 | - | - | - | - | - | - | - | - |
| 2 | 80.00 | 13.33 | 6.67 | - | - | - | - | - | - | - |
| 3 | 80.00 | 11.43 | 5.71 | 2.86 | - | - | - | - | - | - |
| 4 | 80.00 | 10.67 | 5.33 | 2.67 | 1.33 | - | - | - | - | - |
| 5 | 80.00 | 10.32 | 5.16 | 2.58 | 1.29 | 0.65 | - | - | - | - |
| 6 | 80.00 | 10.16 | 5.08 | 2.54 | 1.27 | 0.63 | 0.32 | - | - | - |
| 7 | 80.00 | 10.08 | 5.04 | 2.52 | 1.26 | 0.63 | 0.31 | 0.16 | - | - |
| 8 | 80.00 | 10.04 | 5.02 | 2.51 | 1.25 | 0.63 | 0.31 | 0.16 | 0.08 | - |
| 9 | 80.00 | 10.02 | 5.01 | 2.50 | 1.25 | 0.63 | 0.31 | 0.16 | 0.08 | 0.04 |

Leitner rule (not implemented):

| Stage | New | Age 1 | Age 2 | Age 3 | Age 4 | Age 5 | Age 6 | Age 7 | Age 8 | Age 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 80.00 | 20.00 | - | - | - | - | - | - | - | - |
| 2 | 80.00 | 10.00 | 10.00 | - | - | - | - | - | - | - |
| 3 | 80.00 | 10.00 | 10.00 | 0.00 | - | - | - | - | - | - |
| 4 | 80.00 | 6.67 | 6.67 | 0.00 | 6.67 | - | - | - | - | - |
| 5 | 80.00 | 6.67 | 6.67 | 0.00 | 6.67 | 0.00 | - | - | - | - |
| 6 | 80.00 | 6.67 | 6.67 | 0.00 | 6.67 | 0.00 | 0.00 | - | - | - |
| 7 | 80.00 | 6.67 | 6.67 | 0.00 | 6.67 | 0.00 | 0.00 | 0.00 | - | - |
| 8 | 80.00 | 5.00 | 5.00 | 0.00 | 5.00 | 0.00 | 0.00 | 0.00 | 5.00 | - |
| 9 | 80.00 | 5.00 | 5.00 | 0.00 | 5.00 | 0.00 | 0.00 | 0.00 | 5.00 | 0.00 |

Under the geometric rule the oldest class of stage 9 receives 0.04 % of 6000, about 2.3 examples per epoch, so its count depends on the rounding rule.
Under the Leitner rule a class at age 3 or 5 to 7 receives nothing at all, so it is forgotten between its replays.
The geometric rule keeps every old class in every epoch, but with very small counts for the oldest classes.

For the adaptive specification, both protocols fix the newest class's share per epoch for stages after the first, so the newest class receives $q \, n_\text{ep}$ examples per unit of training at every such stage, whatever $k_s$ is.
The $1/k_s$ confound of the cumulative protocol therefore does not arise.
The newest class is however over-represented in training compared with the validation set, which raises the fraction of inputs the network labels as the newest class, so the pass condition on $\mathrm{F1}$ in that specification starts from a different base rate.

## The Leakage Grid

The leaky layer forgets at a rate set by its decay, and the old grid `(0.0, 0.25, 0.5, 0.75, 0.99)` put two points at the ends of the range.
Decay 0 does not mean "no forgetting": the inhibition is $I_i = a_{i-1}$, a memory of exactly one sample.
Decay 1 is forbidden, since it would freeze $I$ at 0 and switch ai2 off, and values near 1 give a slow running average with a memory of about $1/(1-\text{decay})$ samples.
The old comment that 0.99 stood in for 1 was therefore misleading, because 0.99 remembers about 100 samples and does not switch ai2 off.

The researcher asked for values strictly inside (0, 1), with values equally spaced in how many samples they remember, and with 0.99 included.
Equal spacing in memory length $m = 1/(1-\text{decay})$ needs a lower end and a point count, which the researcher did not state.
Memory 1 is decay 0, so the lowest interior choice with a round number is $m = 2$, which is decay 0.5.
The grid therefore has five points from $m = 2$ to $m = 100$ (Proposed (agent decision, unconfirmed)).

| Memory $m$ | Decay |
| --- | --- |
| 2 | 0.5 |
| 26.5 | 0.96226 |
| 51 | 0.98039 |
| 75.5 | 0.98675 |
| 100 | 0.99 |

Equal spacing in memory is not a spacing of the decay: four of the five points lie above 0.96, and only one covers short memories.
The bisection takes midpoints in memory length as well, so it stays consistent with the grid.
The search functions refuse any value outside (0, 1).
The 2026-11-24 launches keep their old grid in a frozen driver, and their study figures keep frozen copies of the old rules.

# Epoch Length, Training Protocols, and the Leakage Grid

Status: the epoch rule is implemented.
The new protocols and the leakage grid are added by later commits and described in later sections.

## Notation

- $s$: stage index, counted from 0 in the code.
- $k_s$: number of classes seen at stage $s$.
- $n_\text{ep}$: examples per epoch (`examples_per_epoch`).
- $B$: batch size (`batch_size`, default 128).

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
Protocols that fix the newest class's share, described below once implemented, remove the confound for the stages after the first.

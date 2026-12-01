# Adaptive Training Discussion

This document records a discussion about why some `ai2` variant and activation pairs fail, and how a threshold-based training schedule could separate slow learners from non-learners.
It follows the order in which the points arose.
The resulting mechanism is specified in `docs/adaptive-training-spec.md`.

Symbols such as $k_s$, $\tau_F$, and $n_\text{extra}$ are defined in the Notation section of `docs/adaptive-training-spec.md`.
Probability tags have the form "(p=N%, Term)", each followed by a line giving its basis.
All of them are estimates from the discussion, not measurements.
Choices the agent made without confirmation from the researcher are labelled "Proposed (agent decision, unconfirmed)".

## Where the Discussion Started

The single-class study (14 launches listed in `docs/single-class-study.md`, `relu_sigmoid` only) ended with every network at chance under the single-class protocol.
A follow-up question asked which pairs of `ai2` variant and activation scheme work.
The answer comes from `docs/meeting-summary.md` and `docs/old-lab-book.md`, and the raw runs were not re-read.

| Variant | `relu_sigmoid` | `sigmoid` |
| --- | --- | --- |
| Unrolled gate | Works, equal to the FCNN control (MNIST 0.934 against 0.934, mixed 0.868 against 0.865). | Chance on MNIST (0.105) and FashionMNIST (0.100); learns on mixed (0.609 ± 0.120, control 0.798). |
| Leaky layer | Works, slightly below the control (MNIST 0.88 to 0.92, mixed 0.69 to 0.86). | Chance everywhere (0.100 on MNIST and FashionMNIST, 0.050 on mixed, all decays). |

The plain `sigmoid` FCNN control, which has no inhibition, is at chance after 1 epoch per stage (the coarse runs) and reaches 0.65 to 0.80 after 5 epochs per stage (0.65 on MNIST after 50 epochs in total), against 0.93 on MNIST for the `relu_sigmoid` control.
The matched pairs are 0.65 against 0.93 on MNIST, 0.71 against 0.85 on FashionMNIST, and 0.80 against 0.865 on mixed (`docs/meeting-summary.md`).
This last fact matters most below, because it shows that the training budget changes the outcome even without inhibition.

## Two Hypotheses for the Sigmoid Failures

The first hypothesis (H1) says that the inhibition signal under `sigmoid` sits near 0.5 everywhere, which roughly halves every output and compounds over four layers.
A subagent read `src/lib/autapse.py` and reported the following, and a later review confirmed the cited lines (`src/lib/autapse.py:102-105` and `:209-211`).
The magnitude claim, that the signal sits near 0.5, remains unverified for the unrolled gate.
Under `sigmoid` the signal is the layer output itself, in $(0, 1)$.
Under `relu_sigmoid` the layer output is the ReLU, and the signal is $\tanh(y/2)$, which equals $2\sigma(y) - 1$ and is exactly 0 for silent units.
The name `relu_sigmoid` is misleading for this reason: the sigmoid-shaped function squashes the inhibition signal and is not an output activation.
A measured value of 0.5 in the leaky `sigmoid` layers exists in the older lab book, which notes that no test of the cause was run.
The agent first rated H1 at (p=50%, About as likely as not), and the code reading raised it to (p=60%, About as likely as not).
Basis: the agent's judgement that the signal floor is structural; no test was run.

The second hypothesis (H2) says that `sigmoid` networks simply optimise slowly.
It rests on the control without inhibition, which fails the same way at 1 epoch per stage and recovers only partly at 5 epochs per stage.
The agent rates H2 at (p=70%, Likely).
Basis: the control's jump from chance to 0.65 to 0.80 between 1 and 5 epochs per stage; it was not measured against a longer budget.

The red-team of the first reasoning raised these further points.
The measured 0.5 exists only for the leaky layers (0.47 to 0.61 in `docs/meeting-summary.md`).
For the unrolled `sigmoid` gate the same document gives about 0.3 where it sits at chance and 0.06 on mixed, where it learns.
So "always near 0.5" does not describe the unrolled gate, and learning coincides with low inhibition there.
That coincidence is a candidate explanation for the split between mixed and the other datasets, and it is untested.
The agent rates it as the whole explanation at (p=30%, Unlikely).
Basis: a single association over three datasets, with confounds such as dataset difficulty; this is a judgement.
Cells at chance with a standard deviation of 0.000 cannot be told apart, and their backward-transfer values are floor effects.

Two tests would separate the explanations, and the agent proposed both (Proposed (agent decision, unconfirmed)).
Neither has been run.
One runs `sigmoid` `ai2` on MNIST with `ai2_weight` of 0.5 and 0.25, which needs no code change.
The other trains the `sigmoid` networks for 20 epochs per stage.
Swapping the signal formula in `src/lib/autapse.py` changes the model, so it needs the researcher's confirmation first.
An agent estimate that such a swap would make `sigmoid` `ai2` reach the control's accuracy was (p=15%, Unlikely).
Basis: the control without inhibition is already weak, so a weaker signal cannot fix that part; this is a judgement.

## The Adaptive-Training Proposal

The researcher suggested that the speed of learning may bottleneck the `sigmoid` networks, and proposed replacing fixed epochs with a schedule per stage.
Train until a predefined accuracy is reached, train a few more epochs, and stop if a maximum number of epochs passes without the threshold being reached.
Each part has a purpose.
The threshold gives slow networks time to learn, the extra epochs reach a more stable state and record how fast learning continues, and the cap bounds the cost.
The agent judged the schedule useful for separating "cannot learn" from "learns slowly" (p=70%, Likely).
Basis: the evidence in the previous section; it is a judgement and not a measurement.
The researcher accepted the higher compute cost and wants it managed through the choice of thresholds.

## Issues Raised, in Order

Each issue below follows the order problem, tradeoff, alternatives, decision.

### Which Accuracy Triggers the Threshold

The first version was ambiguous between the newest classes and all seen classes.
Accuracy over all seen classes may fall as stages accumulate, which would make any fixed threshold on it harder to meet at late stages.
The researcher chose the newest class, per stage.

### The Validation Split

A threshold checked on test accuracy lets the test data decide how long each network trains, and this favours networks whose test accuracy crosses the line early.
The size of the bias was not measured, but it is systematic.
The researcher agreed that a validation split is required, and none exists in the pipeline today (`src/lib/train.py:50` and `:62`).
The first sketch said to split each stage's training subset.
A reviewer then pointed out that the cumulative protocol rebuilds each stage's subset from the same base data, so a held-out image of an early stage would re-enter the training data later.
The specification therefore defines the split once, as a per-example mask on the base dataset, and drops the held-out images from every stage.

### The Constant Predictor and the Choice of F1

Newest-class recall alone is passed by a network that outputs the newest class for every input, which gives recall 1.
The sigmoid heat maps show networks collapsing onto one class, so this is not a purely theoretical risk.
The agent first recommended the F1 score of the newest class, whose precision exposes the constant predictor, because it scores $2/(k_s+1)$.
It then withdrew the recommendation, because precision falls when old images are labelled as the newest class.
That makes F1 mix interference into the stopping criterion, and an outside reader cannot tell slow learning from poor integration.
The agent proposed recall with a non-constant guard instead, such as requiring more than one predicted class.
The researcher then proposed F1 for stopping plus a separate record of when recall first passes a threshold.
The agent judged this a net improvement (p=70%, Likely).
Basis: the recall record separates the two causes after the run, at the cost of one logged number; this is a judgement.
The F1 criterion tolerates over-prediction of the newest class up to a share of $1.67/k_s$ of all inputs at $\tau_F = 0.75$ and perfect recall.
At two classes the tolerated over-prediction means that two thirds of the old-class images may be mislabelled, so the criterion rejects a constant predictor and not a strongly biased one.
An earlier wording called this tolerance "mild" and said "about a third", and a reviewer showed both were wrong, so the specification states the derivation.
With several new classes per stage, the newest-class F1 is undefined, and the code defaults use 5 initial classes and 1 class per stage, so the rule is specified for one new class per stage (the researcher has not decided how to extend it).

### Forgetting Against Learning

The researcher worried that giving a network time to compensate for forgetting conflicts with measuring catastrophic forgetting.
For a criterion that includes old-class performance, an outside reader cannot tell whether a network trains long because it fails to add knowledge or fails to integrate it.
The researcher then argued that a different question is also legitimate: whether a network reaches a performance threshold while keeping old information.
Under that question, training length is part of the outcome, so the exposure confound arises only for per-step forgetting propensity.
The agent agreed (p=80%, Likely).
Basis: the argument holds when the question is outcome-level, and the agent found no counter-case; this is a judgement.
Comparing old-class accuracy at equal new-class performance is the consequence.
Networks that never reach the threshold are not at equal performance, so they are flagged and left out of that comparison.
A fixed-unit arm remains the clean measure of forgetting per unit of training, and keeping it is Proposed (agent decision, unconfirmed).

### Data per Epoch and the Cumulative Protocol

The researcher wants the amount of data per epoch to be constant.
The cumulative protocol trains each stage on all seen classes, so an epoch at stage 20 holds about twenty times the data of an epoch at stage 1.
Epochs to threshold are then not comparable across stages.
The agent proposed a unit of gradient steps with a check after every unit, which also improves the coarse resolution of crossing times.
A reviewer pointed out that a fixed number of steps still gives the newest class about $1/k_s$ of each batch, so the newest-class data per unit falls as stages accumulate.
Whether to count newest-class samples instead is an open question.

### Where the Cap Applies

The researcher's third rule says to stop at the maximum number of epochs "and" the threshold not being reached.
The agent first read this as a hard cap on the total.
The researcher replied that the wording is a conscious choice, and agreed with the agent's explanation that the cap applies to the search phase only.
The cap applies to the search phase only, extras are always granted after a pass, and the maximum total is $n_\text{max} + n_\text{extra}$.

### The Single-Class Protocol

In the single-class protocol, a stage has one class, and a network that always predicts it scores 100% on it.
A network that forgets all earlier classes and predicts only the newest one has F1 $2/(k_s+1)$ on the seen-class validation set, below $0.75$ for every $k_s \ge 2$.
Every stage from stage 2 onward would run to $n_\text{max}$ units, and the chance-level result of the single-class launches would not change.
A recall-only criterion, which the discussion rejected, would instead pass as soon as recall reaches the threshold.
The researcher asked whether this is mostly a point against combining the two, and the agent agreed (p=80%, Likely).
Basis: the degenerate case is clear on paper but was not tested.
The specification does not apply the rule to the `single_class` protocol, which is Proposed (agent decision, unconfirmed).
A "mostly single-class" run with some replay could combine sensibly with the rule (the agent's expectation, not tested).

### Choosing the Parameters

The researcher always plans to decide the parameters, and asked the agent to note a failure mode: choosing thresholds after seeing the data tailors the result to the outcome.
The agent proposed a pilot on seeds not used in the main runs, with parameters frozen before the main runs.
A reviewer pointed out that the pilot is itself data, and the 14 existing launches were already seen, so the procedure is not strictly blind.
The specification says so openly.
Notice how none of the threshold values is the correct choice, but a choice, and a miscalibrated cap would misclassify slow learners as non-learners.

## Options Withdrawn or Advised Against

- F1 as the first recommendation was withdrawn, then re-adopted in the form the researcher proposed, with a separate recall record.
- Recall plus a non-constant guard remains an alternative in the agent's judgement, and the guard's "more than one predicted class" check was an ad hoc choice and was not tested.
- A newest-class threshold of 0.7 was an arbitrary starting value, and the agent's replacement of about 0.75 rests on the constant predictor at two classes.
- Running every network to the longest stop epoch would equalise exposure fully, and the agent advised against it as too expensive.

## Decisions by Owner and Untested Hypotheses

The basis of every tag in the table is given in the sections above.

| Item | Owner or status |
| --- | --- |
| Adaptive schedule with the cap on the search phase only | User decision |
| Per-stage criterion on the newest class, validation split required | User decision |
| F1 for stopping, recall crossing recorded | User decision |
| Parameters chosen before seeing results, cost accepted, constant data per epoch | User decision |
| $\tau_F \approx 0.75$, unit in gradient steps, one per-example validation mask | Proposed (agent decision, unconfirmed) |
| Fixed-unit arm, pilot with frozen parameters, no rule on `single_class` | Proposed (agent decision, unconfirmed) |
| Tests with `ai2_weight` 0.5 and 0.25, fixed 20 epochs for `sigmoid` networks | Proposed (agent decision, unconfirmed), not run |
| H1: inhibition signal near 0.5 causes the leaky `sigmoid` failure | Untested (p=60%, About as likely as not) |
| H2: slow `sigmoid` optimisation contributes to the failures | Untested (p=70%, Likely) |
| Learning of the unrolled `sigmoid` gate coincides with low inhibition (0.06 on mixed against about 0.3 at chance) | Untested candidate (p=30%, Unlikely, as the whole explanation) |
| Unmasked argmax, check mechanics, final weights, no extras for capped runs, per-check logging, stage-1 flag | Proposed (agent decision, unconfirmed) |


# Adaptive Training Specification

Status: specification only.
No code implements it yet.
`src/lib/train.py` still trains every stage for a fixed `epochs_per_stage` (default 5, `src/lib/train.py:19` and `:55`).

Every element in the summary table at the end carries an owner.
"User decision" records a choice the researcher stated.
"Proposed (agent decision, unconfirmed)" records a choice the agent made while writing the specification, which the researcher has not confirmed.
The notation symbols and the section order are Proposed (agent decision, unconfirmed) as well.
The reasoning behind each element is recorded in `docs/adaptive-training-discussion.md`.

Probability tags have the form "(p=N%, Term)", each followed by a line giving its basis.
All of them are estimates from the discussion, not measurements.

## Purpose

A fixed training budget may drop a network from consideration only because it learns slowly.
The discussion records this as hypothesis H2 (p=70%, Likely).
Basis: the discussion section "Two Hypotheses for the Sigmoid Failures".
The plain `sigmoid` FCNN control is at chance after 1 epoch per stage (the coarse runs) and reaches 0.65 on MNIST after 5 epochs per stage (50 epochs in total over 10 stages), against 0.93 for the `relu_sigmoid` control.
The other datasets show the same direction: FashionMNIST 0.71 against 0.85, and mixed 0.80 against 0.865.
The budget therefore changes the outcome.
The figures come from `docs/meeting-summary.md` ("Read This First" and Phase 2) and `docs/old-lab-book.md:344-347`.
I wish to see whether networks can learn at all and, where they cannot, to nail down why.
The mechanism below gives each network enough time to show that it can learn, then records how it behaves once it has learnt.
It separates slow learners from non-learners, and it does not measure how much a network forgets per gradient step.
That second question needs the fixed-unit arm described in "Two Arms".

## Notation

The symbols are defined once here and reused below.
The prose numbers stages from 1, while the code numbers them from 0.

- $s$: stage index.
- $k_s$: number of classes seen at stage $s$.
- $c_s$: the newest class at stage $s$.
- $u$: the unit of training time, a fixed number of gradient steps.
- $t$: check index; one check runs after every $u$ steps.
- $t^\ast_R$: first check where $R_t \ge \tau_R$.
- $R_t$, $P_t$, $\mathrm{F1}_t$: recall, precision, and F1 score of class $c_s$ on the validation set at check $t$.
- $q_t$: fraction of the seen-class validation inputs that the network labels as $c_s$ at check $t$.
- $\tau_F$: threshold on $\mathrm{F1}_t$ that stops the search phase.
- $\tau_R$: threshold on $R_t$ whose first crossing is recorded.
- $n_\text{extra}$: number of units trained after the search phase passes.
- $n_\text{max}$: maximum number of units in the search phase.

## The Stop Rule

The stop rule is the researcher's three-part rule, applied to each stage separately.
The unit and the F1 criterion are filled in by later sections.

1. **Search phase (user decision):** Train until $\mathrm{F1}_t \ge \tau_F$ at some check $t$.
   Purpose: make sure the network gets enough time to learn, so that a slow learner is not dropped.
2. **Extra phase (user decision):** After the threshold passes, train $n_\text{extra}$ more units.
   Purpose: reach a more stable state, and record how fast the network keeps learning once it has started.
3. **Cap (user decision):** If $n_\text{max}$ units pass without the threshold being reached, stop.
   Purpose: bound the cost of networks that do not learn.

The wording of the cap is deliberate, as the researcher confirmed.
The cap applies to the search phase only.
A network that passes at unit $n_\text{max}$ still gets its $n_\text{extra}$ units, so the maximum total is $n_\text{max} + n_\text{extra}$.
A capped network, which never passed, gets no extra units (Proposed (agent decision, unconfirmed): the researcher's wording implies this, but the case was not discussed explicitly).

The comparison at each check is "greater than or equal to" (Proposed (agent decision, unconfirmed)).

The cap makes the rule fail in one direction: a very slow learner that would pass just after $n_\text{max}$ is classed as a non-learner.
The value of $n_\text{max}$ therefore needs a pilot, described in "Choosing the Parameters".

## Why the F1 Score of the Newest Class

The criterion is computed per stage on the newest class, as the researcher decided.
The stopping measure is the F1 score of that class (user decision), and not its recall alone, because recall alone is passed by a network that has learnt nothing.

A network that outputs $c_s$ for every input has recall 1, because every image of $c_s$ is labelled correctly.
Its precision is only $1/k_s$, since $c_s$ is one of $k_s$ classes.
Its F1 score is therefore $2/(k_s+1)$, which is $0.667$ at $k_s = 2$ and falls as stages accumulate.
This assumes balanced classes.
The class counts were not checked for this document, so every bound below shifts by the actual class imbalance.

The F1 score still lets some over-prediction of $c_s$ pass, and the size of that tolerance follows from the formulas.
With balanced classes, precision is $P_t = R_t / (k_s q_t)$, and $\mathrm{F1}_t = 0$ when the network predicts $c_s$ for no input, so

$$\mathrm{F1}_t = \frac{2 P_t R_t}{P_t + R_t} = \frac{2 R_t}{1 + k_s q_t}.$$

Setting $\mathrm{F1}_t \ge \tau_F$ gives the pass condition

$$q_t \le \frac{2 R_t / \tau_F - 1}{k_s}.$$

The tolerance is largest at $R_t = 1$.
With $\tau_F = 0.75$ it is $q_t \le 1.67 / k_s$, which is 1.67 times the true share $1/k_s$ of $c_s$ in the data.
At $k_s = 2$ a network with perfect recall may label up to 83% of all inputs as $c_s$ and still pass.
Since $c_s$ makes up half of the inputs, labelling 83% of them as $c_s$ means that 0.333 of all inputs are old-class images labelled $c_s$.
That is two thirds of the old-class images.
At $R_t = 0.9$ and $k_s = 2$ the limit is $q_t \le 0.70$.
So the criterion rejects a constant predictor, and it does not reject a network that mislabels a large share of the old classes as the newest one.

The threshold $\tau_F \approx 0.75$ is Proposed (agent decision, unconfirmed).
It leaves a margin of about 0.08 above the constant predictor's $0.667$ at $k_s = 2$, while $0.7$ would leave only 0.03.
Raising it narrows the tolerance above, and it also risks that weak networks never pass.
The `sigmoid` FCNN control's newest-class accuracy at introduction is reported as 0.36 to 0.51 (`docs/meeting-summary.md:19` for the control, and `docs/old-lab-book.md:347` for the learning `sigmoid` models, in the section for 5 epochs per stage, line 332).
A high $\tau_F$ may therefore send such networks to the cap, depending on $n_\text{max}$.

F1 also folds interference into the criterion: precision falls when old images are labelled as the newest class.
A network that overwrites old knowledge therefore trains longer, and an outside reader cannot tell this from slow learning on the logs of the stopping measure alone.
The recorded recall crossing in "What the Run Records" exists to separate the two.

## The Unit of Training Time

I wish the amount of data per epoch to be constant (user decision).
The cumulative protocol violates this for epochs.
`Stage.train_subset` holds every class seen so far (`src/lib/data.py:77-93`, `:191-202`), so an epoch at stage 20 of the 20-class mixed dataset contains about twenty times the data of an epoch at stage 1, assuming equal class sizes.
Epochs to threshold, and $n_\text{extra}$ in epochs, would then not mean the same amount of learning at different stages.

The unit $u$ in gradient steps is Proposed (agent decision, unconfirmed) as the way to meet the requirement.
The researcher has not confirmed it.
$n_\text{extra}$ and $n_\text{max}$ count units, and a check runs after every $u$ steps.
The step counter runs across epoch boundaries, and the data loader reshuffles at its own boundaries.
A small $u$ also improves the resolution of the recorded crossing times, which would otherwise be coarse for fast learners, and extremely coarse in the late stages where epochs are long.

A unit of fixed steps does not fix the newest-class data per unit.
In the cumulative protocol, $c_s$ makes up about $1/k_s$ of each batch, so it receives fewer images per unit as stages accumulate.
Recall-crossing times in units are therefore confounded by $1/k_s$ when compared across stages.
Open question: should the clock count newest-class samples seen instead of gradient steps?

## The Evaluation Data

The stopping rule needs a validation split, because a threshold checked on the test set would let the test data decide how long each network trains.
No validation split exists today: `src/lib/train.py:77` builds the loader over `stage.train_subset` and `src/lib/train.py:67` evaluates on `stage.test_data`.
The split below is Proposed (agent decision, unconfirmed), except that a validation split is required (user decision).

1. **One split for the whole run:** Hold out a fraction of the base training dataset, chosen once as a per-example mask with a fixed seed derived from the run seed and stratified by class.
   The fraction is a parameter whose value is unknown.
   Drop the held-out indices from every stage's `train_subset`.
   Splitting each stage's `train_subset` on its own would put a held-out image of an early stage back into the training data of later stages, which inflates the old-class validation accuracy.
2. **Validation images of seen classes only:** The F1 score needs validation images of old classes as well, because precision counts old images labelled as $c_s$.
   They come from the same fixed mask and stay fixed across checks.
   Held-out images of classes not yet seen are excluded at stage $s$, so $q_t$ is a share of the seen-class validation inputs, and the formulas above apply to that set.
3. **The test set is not used for stopping:** Test accuracy is computed at the comparison points of "Two Arms" and at the end of every stage, and no stopping decision reads it.
   Both arms report old-class accuracy on the test set at the same points, so that the arms are compared on the same split, while the validation values drive the stopping rule and the logs.
4. **Unmasked predictions:** A prediction is the argmax over all outputs, as in `evaluate_per_digit_accuracy` (`src/lib/metrics.py:39`), so a network can predict a class it has not seen.
   Even at stage 1, passing at the first check is therefore not guaranteed.
5. **Fixed batch size and order:** Validation uses one fixed batch size and an unshuffled order at every check, as `TEST_BATCH_SIZE = 256` does for the test set (`src/lib/metrics.py:14`).
   The leaky layer carries state across batches, so the batch composition changes the result.
6. **Check mechanics:** A check runs under `torch.no_grad()` in eval mode and resets only the eval inhibition slot with `reset_state(training=False)`.
   It must restore train mode afterwards.
   `src/lib/train.py:112` calls `model.train()` once per epoch, `src/lib/metrics.py:32` calls `model.eval()` and does not restore it, and the leaky layer picks its carried state by `self.training` (`src/lib/autapse.py:223` and `:230`).
   Without the restoration, every step after a mid-epoch check would run in eval mode until the next `model.train()` call, and it would read and write the eval slot in place of the training carry-over.
   The training slot is cleared at the start of each stage only, and a check must not clear it.
   A check also draws from the global random number generator when its data loader starts (PyTorch seeds each loader iterator from it), which would change later shuffle orders.
   Every evaluation loader built during a stage, for validation and for test values alike, therefore needs its own `torch.Generator`, or the check must save and restore the global generator state (the existing `evaluate_per_digit_accuracy` builds its loader without a generator), so that a fixed-arm run with checks follows the same training path as one without.
7. **Final weights:** The weights at the end of the extra phase are used, with no best-checkpoint selection.
   The extra phase exists to reach a stable state, and selecting the best checkpoint on validation data would add a second selection step.

The held-out data shrinks the training set.
Results from the 14 launches of the single-class study (`docs/single-class-study.md`), which trained on the full set (`src/runs/2026-11-24-single_class_learning-all_launches.py` sets no training fraction), are therefore not directly comparable with results from this rule.

## What the Run Records

The run records the following at every check, for the adaptive arm and the fixed arm alike (Proposed (agent decision, unconfirmed)), the newest-class recall $R_t$, precision $P_t$, and $\mathrm{F1}_t$, the accuracy on old classes (the mean over old classes of the per-class accuracy), and the accuracy on all seen classes.
All of them come from the validation set.

On top of that, the run records the first check $t^\ast_R$ where $R_t \ge \tau_R$ (user decision).
This lets an analysis after the run ask how fast new knowledge was learnt, and the gap between $t^\ast_R$ and the first check where $\mathrm{F1}_t \ge \tau_F$ shows how long integration took.
The gap can be negative: with perfect precision an F1 pass needs a recall of only $\tau_F/(2-\tau_F)$, which is $0.60$ at $\tau_F = 0.75$, so for any $\tau_R$ above that value the recall crossing can come after the F1 pass.
The gap reads as an integration time only for $\tau_R$ at or below that value.
The recall crossing is observable only if it happens before the stop.
With perfect precision, $\mathrm{F1}_t \ge 0.75$ needs a recall of only $0.75/1.25 = 0.60$, so a $\tau_R$ above $0.60$ can still be unmet when the search phase ends.
The extra phase partly covers this, and a capped network, which gets no extras, shows the whole log.
The analysed thresholds are fixed before the analysis, or the full recall curve is reported (Proposed (agent decision, unconfirmed)), because choosing $\tau_R$ after seeing the data tailors the result to the outcome.

Stage 1 has $k_1 = 1$.
With one class, precision is 1 and recall equals the share of validation images that the network labels as that class, so F1 reaches $0.75$ only once recall reaches $0.6$, which is not guaranteed under the unmasked argmax.
Stage 1 therefore costs at least one unit plus $n_\text{extra}$ units if it passes, and $n_\text{max}$ units if it is capped.
Stage 1 is reported and flagged as trivial (Proposed (agent decision, unconfirmed)).
Old-class accuracy is undefined at stage 1, which has no old classes, and is logged as not applicable.
The step and check counters reset at the start of every stage (Proposed (agent decision, unconfirmed)).

The rule is specified for one new class per stage, which is how the study launches ran (1 initial class, 1 class per stage).
The code defaults differ: `initial_classes = 5` and `classes_per_stage = 1` (`src/lib/data.py:35`, `src/lib/run_config.py:77`).
With several new classes in a stage, "newest-class F1" is undefined.
Open question: should it be a macro average over the new classes, the minimum, or a separate rule?

## Two Arms

The adaptive arm answers "can the network learn, and how fast".
The fixed-unit arm answers "how much does it forget", because it gives every network the same exposure.
Keeping both arms is Proposed (agent decision, unconfirmed), and it adds the cost of a second set of runs for every network run in both.

The two arms use the same reduced training set and the same checks every $u$ steps.
The fixed arm trains every stage for the same fixed number of units, set in the pilot (Proposed (agent decision, unconfirmed)), and it records test accuracy at the end of each stage.
This end-of-stage value is its measure of forgetting under equal exposure.
The fixed arm runs the checks without stopping on them.
The checks leave its training path unchanged, provided the generator rule of "The Evaluation Data" holds, since they use no gradient and the separate eval state slot.

The primary comparison point is the first check where $\mathrm{F1}_t \ge \tau_F$, for both arms.
Old-class accuracy at that point answers "how much of the old knowledge is left when the network first meets the requirement on the new class".
F1 at that check is at least $\tau_F$ and overshoots it by an amount that depends on $u$, so the networks are at similar and not identical new-class performance.
The end of the extra phase is a second point, reported for the adaptive arm only.
Networks that never reach $\tau_F$, the capped non-learners, are flagged and left out of this comparison, since they are not at equal new-class performance.
A fixed-arm network that never passes in its log is flagged in the same way.

I hold that longer training is part of the outcome when the question is whether a network reaches a performance threshold while keeping the old information.
The exposure confound then does not arise, because each network is compared at the point where it first meets the requirement on the new class (the comparison point is Proposed (agent decision, unconfirmed)).
It arises only for per-step forgetting propensity.
Per-step forgetting propensity is what the fixed arm measures (Proposed (agent decision, unconfirmed)).
The agent rates this view as (p=80%, Likely) after discussion.
Basis: the agent's judgement of the argument; it was not measured.

## Choosing the Parameters

I always plan to decide the thresholds and caps $\tau_F$, $\tau_R$, $n_\text{extra}$, and $n_\text{max}$ myself.
The unit $u$ and the validation fraction are Proposed (agent decision, unconfirmed), and the researcher has not yet decided them.
The failure mode to avoid is choosing the parameters after seeing the results, which tailors the result to the outcome.

A pilot on seeds not used in the main runs informs the researcher's choice, and the parameters are then frozen before the main runs (Proposed (agent decision, unconfirmed)).
The pilot reads typical learning curves at a few stages and one width.
This is not strictly blind: the pilot data inform the choice, and the 14 existing launches were already seen, so the plausible ranges are not independent of the results.
The document states this openly, and it departs from the strict reading of "before seeing results".
Higher compute cost is accepted (user decision) and is managed through the choice of thresholds.

## Interaction with the Single-Class Protocol

The rule is not applied to the `single_class` protocol (Proposed (agent decision, unconfirmed)).
In the single-class protocol, a network forgets all earlier classes and predicts only the newest class.
On the seen-class validation set such a network has recall 1 and precision $1/k_s$, so its F1 is $2/(k_s+1)$, which is below $\tau_F = 0.75$ for every $k_s \ge 2$.
Every stage from stage 2 onward would therefore run to $n_\text{max}$ units without extras, and the result would stay at chance.
The rule would spend the maximum budget per stage and add no information.
The single-class launches showed this chance level: final accuracy 0.050 for almost every network and width, with a few cells at 0.052 to 0.058 (`docs/single-class-study.md`).
A "mostly single-class" run with some replay could combine sensibly with the rule (the agent's expectation, not tested).
The degenerate case is mostly a point against combining the rule with pure single-class learning (p=80%, Likely).
Basis: the agent's reasoning on the degenerate case; it was not tested.

## Summary of Elements by Owner

| Element | Owner |
| --- | --- |
| Three-part rule with cap on the search phase only, extras always granted after a pass | User decision |
| Per-stage criterion on the newest class | User decision |
| Validation split required | User decision |
| Stop on the F1 score of the newest class | User decision |
| Record the first recall crossing | User decision |
| Parameters chosen before seeing results | User decision |
| Higher compute cost accepted | User decision |
| Notation symbols, section order, and the comparison "greater than or equal to" at checks | Proposed (agent decision, unconfirmed) |
| For the outcome-level question, the exposure confound arises only for per-step propensity | User decision (view; the agent agreed, p=80%, Likely) |
| Constant data per epoch | User decision |
| $\tau_F \approx 0.75$ | Proposed (agent decision, unconfirmed) |
| Unit $u$ in gradient steps, counter across epoch boundaries | Proposed (agent decision, unconfirmed) |
| One per-example validation mask for the whole run, old-class images included | Proposed (agent decision, unconfirmed) |
| Unmasked argmax, fixed validation batch size and order | Proposed (agent decision, unconfirmed) |
| Check mechanics (no_grad, eval slot only, train mode restored, own random generator for the validation loader or save and restore of the global generator) | Proposed (agent decision, unconfirmed) |
| Validation set of seen classes only, stratified mask | Proposed (agent decision, unconfirmed) |
| Fixed arm: same fixed number of units per stage, test accuracy at stage end | Proposed (agent decision, unconfirmed) |
| Final weights, no best-checkpoint selection | Proposed (agent decision, unconfirmed) |
| Capped runs get no extras | Proposed (agent decision, unconfirmed) |
| Per-check logging of five quantities | Proposed (agent decision, unconfirmed) |
| Fixed-unit arm and the comparison at the first passing check | Proposed (agent decision, unconfirmed) |
| Pilot on separate seeds, then frozen parameters | Proposed (agent decision, unconfirmed) |
| Rule not applied to the `single_class` protocol | Proposed (agent decision, unconfirmed) |
| Stage 1 reported and flagged as trivial | Proposed (agent decision, unconfirmed) |
| Validation fraction interacts with any training-fraction setting (not yet decided) | Open |

"""Experiment-run configuration. See old-lab-book.md, "Logging: MLflow".

Split out from `run_experiments.py` so `logged_training.py` can depend on
`RunConfig` without either of those two modules importing each other.
"""

from dataclasses import dataclass
from typing import Literal

from lib.autapse import Activation_Scheme, AI2_Variant, LayerKind
from lib.data import DatasetName, TrainingProtocol

ModelKind = Literal["cnn", "fcnn"]


@dataclass
class RunConfig:
    """One sweep entry: a model config plus everything worth logging about it.

    Attributes:
        name: Run name, also the stem of the run's `.h5` file in its launch directory.
        sweep_axis: Which dimension this config varies relative to the anchor
            config ("base", "T", "epochs_per_stage", "hidden_sizes", "ai2_weight"); logged
            as an MLflow tag, not a param.
        model_kind: Discriminates which model `build_model` constructs.
            Explicit rather than inferred from `ai2_variant is None`, since
            the latter would silently accept a half-specified FCNN config.
        dataset: Which dataset this run trains/evaluates on ("mnist" or
            "fashion_mnist"). Logged like any other param so switching
            datasets never silently collides with a same-named run on the
            other dataset -- see `experiment_jobs.build_seed_variant`.
        initial_classes: How many classes stage 0 introduces, see
            `data.build_stage_digits`. Recorded so a 1-class-start run is never
            confused with a 5-class-start run of the same config.
        classes_per_stage: How many new classes each later stage introduces.
        ai2_variant: `None` for `model_kind="cnn"`; required for `"fcnn"`.
        activation_scheme: `None` for `model_kind="cnn"`; required for `"fcnn"`.
        T: `None` for `model_kind="cnn"`; required for `"fcnn"`.
        hidden_sizes: `None` for `model_kind="cnn"`; required for `"fcnn"`.
        channels: `None` for `model_kind="fcnn"`; optional for `"cnn"` (falls
            back to `models.CNN`'s own default `(16, 32)` when unset).
        ai2_weight: Inhibition weight of every hidden layer, see `autapse.AutapticLayer`;
            ignored for `model_kind="cnn"`.
        capture_y_self_per_epoch: Store a per-neuron y_self history dataset in the run file,
            one snapshot per epoch. See `dynamics_insights.get_y_self_per_neuron`.
        capture_y_self_per_batch: Store a per-neuron y_self history dataset in the run file,
            one snapshot per training batch. Opt-in: on a full sweep this can
            produce large files.
        layer_kind: "unrolled" builds `autapse.AutapticLayer`s, "leaky" builds
            `autapse.LeakyLayer`s (then `T` is unused and may be `None`).
        decay: Per-sample decay of the leaky layers; ignored for `layer_kind="unrolled"`.
        train_fraction: Fraction of every stage's training examples to keep (drawn once per seed),
            below 1 only for coarse runs.
        shuffle_class_order: Draw a random class order from the seed instead of 0, 1, 2, ...
        num_classes: Output width of the model; 20 for the mixed dataset.
        protocol: "cumulative" trains every stage on all classes seen so far; "single_class"
            trains it on the classes that stage introduces only, with no replay; "mostly_new"
            trains on all classes seen, but the classes the stage introduces take
            `new_class_share` of every epoch and the older classes split the rest evenly;
            "spaced_new" splits the older classes' share by age instead (`replay_decay`).
            The last two need `examples_per_epoch`.
        new_class_share: Share of every epoch taken by the classes a stage introduces, for the
            protocols "mostly_new" and "spaced_new" (stage 0 has no older classes and takes all).
        replay_decay: "spaced_new" only: an older class introduced `a` stages ago gets the weight
            `replay_decay**(a - 1)` within the older classes' share.
        examples_per_epoch: Every epoch of every stage shows this many examples, drawn afresh
            from the stage's training subset (uniformly over examples, or by class shares for
            "mostly_new" and "spaced_new"; with replacement only when a pool is smaller). `None` is the legacy rule: one pass over the whole subset, so
            epochs grow with the stage. See `data.draw_epoch_indices`.
    """

    name: str
    sweep_axis: str
    model_kind: ModelKind
    epochs_per_stage: int
    dataset: DatasetName = "mnist"
    initial_classes: int = 5
    classes_per_stage: int = 1
    seed: int = 0
    lr: float = 0.1
    batch_size: int = 128
    ai2_variant: AI2_Variant | None = None
    activation_scheme: Activation_Scheme | None = None
    T: int | None = None
    hidden_sizes: tuple[int, ...] | None = None
    channels: tuple[int, int] | None = None
    capture_y_self_per_epoch: bool = False
    capture_y_self_per_batch: bool = False
    ai2_weight: float = 1.0
    layer_kind: LayerKind = "unrolled"
    decay: float = 0.9
    train_fraction: float = 1.0
    shuffle_class_order: bool = False
    num_classes: int = 10
    protocol: TrainingProtocol = "cumulative"
    examples_per_epoch: int | None = None
    new_class_share: float = 0.8
    replay_decay: float = 0.5


@dataclass(frozen=True)
class MlflowSettings:
    """Where the optional MLflow viewer logs to; carried inside jobs sent to worker processes.

    Attributes:
        tracking_uri: MLflow tracking backend, e.g. `sqlite:///{repo}/mlflow.db`.
        artifact_location: Artifact root given to the experiment the one time it is created.
        experiment_name: MLflow experiment all runs go into.
    """

    tracking_uri: str
    artifact_location: str
    experiment_name: str = "ai2-mnist"

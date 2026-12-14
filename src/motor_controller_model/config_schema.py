"""Pydantic schema for motor controller model configuration."""

import hashlib
import math
from pathlib import Path
from typing import List, Literal, Optional

import structlog
import yaml
from pydantic import BaseModel, ConfigDict, Field

_log = structlog.get_logger("m1_config")


class SimulationConfig(BaseModel):
    """Simulation and environment parameters."""

    rng_seed: int = Field(default=1234, description="Random seed for reproducibility")
    print_time: bool = Field(default=False, description="Print simulation progress")
    total_num_virtual_procs: int = Field(
        default=24, description="Number of virtual processes for NEST"
    )
    step: float = Field(default=1.0, description="Simulation time step (ms)")


class TaskConfig(BaseModel):
    """Task and experiment setup parameters."""

    gradient_batch_size: int = Field(
        default=1, description="Batch size for gradient computation"
    )
    n_iter: int = Field(default=500, description="Number of training iterations")
    input_shift_ms: float = Field(
        default=100.0,
        description="Temporal delay to shift M1 target forward (ms)",
    )
    learning_start_ms: float = Field(
        default=1.0,
        description="Absolute start time (ms) for learning window within each sequence. "
        "This drives the explicit eprop_readout learning-window generator (receptor 1). "
        "E.g. with sequence=1150ms and learning_start_ms=600ms, learning is active "
        "from t=600 to t=1150 within each sequence.",
    )


class TrajectorySpec(BaseModel):
    """One trajectory to train on, specified as start/end angles."""

    init_angle_deg: float
    target_angle_deg: float


class TrainingSamplingConfig(BaseModel):
    """Training trajectory sampling."""

    strategy: Literal[
        "sequential",
        "uniform",
        "shuffled_epochs",
    ] = Field(
        default="shuffled_epochs",
        description="Strategy used to sample trajectories during training.",
    )


class TrainingSignalConfig(BaseModel):
    """Parameters for end-to-end training signal generation."""

    trajectories: List[TrajectorySpec] = Field(
        default_factory=lambda: [
            TrajectorySpec(init_angle_deg=90, target_angle_deg=140),
            TrajectorySpec(init_angle_deg=90, target_angle_deg=20),
        ]
    )
    sampling: TrainingSamplingConfig = Field(default_factory=TrainingSamplingConfig)
    n_input_neurons: int = Field(
        default=200, description="Neurons per channel (pos/neg) for planner input"
    )
    planner_kp: float = Field(
        default=100.0, description="Gain for planner tracking neurons"
    )
    planner_base_rate: float = Field(
        default=5, description="Base rate for planner tracking neurons (Hz)"
    )
    m1_kp: float = Field(
        default=2000.0, description="Gain for M1 target (matches mocked M1)"
    )
    m1_base_rate: float = Field(default=0.0, description="Base rate for M1 target (Hz)")
    inertia: float = Field(
        default=0.00189, description="Moment of inertia for 1-DOF robot (kg·m²)"
    )
    time_prep_ms: float = Field(
        default=650.0, description="Preparation phase duration (ms)"
    )
    time_move_ms: float = Field(
        default=500.0, description="Movement phase duration (ms)"
    )
    time_locked_with_feedback_ms: float = Field(
        default=350.0, description="Movement locked phase duration (ms)"
    )
    time_post_ms: float = Field(
        default=0.0, description="Post-movement phase duration (ms)"
    )

    @property
    def sequence_duration_ms(self) -> float:
        """Total sequence duration in milliseconds."""
        #return self.time_prep_ms + self.time_move_ms + self.time_post_ms
        return self.time_prep_ms + self.time_move_ms + self.time_locked_with_feedback_ms + self.time_post_ms

class InferenceConfig(BaseModel):
    """Parameters for standalone inference evaluation."""

    trajectories: List[TrajectorySpec] = Field(
        default_factory=lambda: [
            TrajectorySpec(init_angle_deg=90, target_angle_deg=140),
            #TrajectorySpec(init_angle_deg=90, target_angle_deg=20),
        ]
    )
    rng_seed: int | None = Field(
        default=None,
        description="Random seed for the inference run (None: use simulation.rng_seed)",
    )


class TrainingTimings(BaseModel):
    """Computed timing parameters for one training run.

    One training iteration corresponds to the presentation of one complete
    trajectory sequence.
    """

    step_ms: float
    sequence_ms: float
    input_shift_ms: float
    learning_window: float
    pool_size: int
    n_samples: int

    @classmethod
    def from_config(cls, config: "MotorControllerConfig") -> "TrainingTimings":
        task = config.task
        step_ms = config.simulation.step
        training = config.training
        sequence_ms = training.sequence_duration_ms
        learning_window = sequence_ms - task.learning_start_ms
        if learning_window <= 0:
            _log.warning(
                "learning_start_ms is at or past the end of sequence; "
                "learning window will be empty or invalid",
                learning_start_ms=task.learning_start_ms,
                sequence_ms=sequence_ms,
            )
        return cls(
            step_ms=step_ms,
            sequence_ms=sequence_ms,
            input_shift_ms=task.input_shift_ms,
            learning_window=learning_window,
            pool_size=len(training.trajectories),
            n_samples=task.n_iter,
        )

    @property
    def n_timesteps_per_sequence(self) -> int:
        return int(round(self.sequence_ms / self.step_ms))

    @property
    def task_ms(self) -> float:
        return self.n_timesteps_per_sequence * self.n_samples * self.step_ms


class RBFSynapseDelaysConfig(BaseModel):
    """Per-synapse RB -> recurrent delays, implemented as parrot-neuron delay lines."""

    uniform_ms: List[float] = Field(
        min_length=2,
        max_length=2,
        description="Range [low, high] of the delays (ms)",
    )
    levels: int = Field(
        default=20,
        ge=1,
        description="Number of distinct delays (one delay line each), "
        "spread evenly in uniform_ms",
    )
    seed: int = Field(
        default=7,
        description="Seed (numpy default_rng) of the per-synapse delay-line draw "
        "and of the RB -> recurrent initial weights",
    )


class RBFConfig(BaseModel):
    """RBF/rb_neuron encoding parameters.

    All parameters for the input layer encoding. When rb_neuron is used (default),
    these configure both the RBF encoding and the rb_neuron model behavior.
    """

    num_centers: int = Field(
        default=15, description="Number of RBF centers for input encoding"
    )
    desired_min_rate: float = Field(
        default=0.0, description="Lower bound of desired-rate linspace (Hz)"
    )
    desired_max_rate: float = Field(
        default=60000.0,
        description="Upper bound of desired-rate linspace (Hz)",
    )

    # rb_neuron model parameters
    kp: float = Field(
        default=1000.0,
        description="Input gain (1000 ensures correct conversion from spikes/ms to spikes/s)",
    )
    base_rate: float = Field(default=0.0, description="Base firing rate in Hz")
    buffer_size: float = Field(
        default=30.0, description="Size of the sliding window in ms"
    )
    sdev_hz: float = Field(
        default=2400.0,
        description="Gaussian width for rb_neurons (Hz). Controls selectivity: "
        "smaller values make each center respond more narrowly to its preferred input rate.",
    )
    max_peak_rate_hz: float = Field(
        default=800.0,
        description="Maximum peak firing rate for rb_neuron (Hz)",
    )
    synapse_delays: RBFSynapseDelaysConfig | None = Field(
        default=None,
        description="Each RB -> recurrent synapse gets one of `levels` delays. "
        "e-prop synapses only take a one-step delay, so each delay is a line of "
        "parrot neurons repeating the RB layer that much later. "
        "None = no delay lines.",
    )


class RecurrentNeuronCommon(BaseModel):
    """Shared fields for recurrent neuron parameter sets.

    This class contains parameters common to both regular and adaptive LIF
    neuron models. Keeping them in a common base makes it easy to reuse and
    instantiate model-specific subclasses while preserving a flat, backward
    compatible configuration surface via `RecurrentNeuronConfig`.
    """

    model_config = ConfigDict(extra="forbid")

    # LIF parameters
    C_m: float = Field(default=250.0, description="Membrane capacitance (pF)")
    E_L: float = Field(default=-70.0, description="Resting membrane potential (mV)")
    I_e: float = Field(default=0.0, description="External current (pA)")
    t_ref: float = Field(default=2.0, description="Refractory period (ms)")
    tau_m: float = Field(default=20.0, description="Membrane time constant (ms)")
    V_m: float = Field(default=0.0, description="Initial membrane potential (mV)")
    V_th: float = Field(default=-50.0, description="Spike threshold (mV)")

    # E-prop specific parameters
    c_reg: float = Field(default=25.0, description="Regularization constant")
    f_target: float = Field(default=10.0, description="Target firing rate (Hz)")
    beta: float = Field(
        default=1.0,
        description="Width scaling for surrogate gradient/pseudo-derivative",
    )
    gamma: float = Field(default=0.3, description="Learning rate scaling factor")
    eligibility_tau_ms: float = Field(
        default=20.0,
        description="Eligibility trace time constant (ms) used to derive kappa",
    )
    tau_reg_ms: float = Field(
        default=20.0,
        description="Regularization trace time constant (ms) used to derive kappa_reg",
    )
    surrogate_gradient_function: str = Field(
        default="piecewise_linear", description="Surrogate gradient function"
    )


class RecurrentNeuronAdaptive(RecurrentNeuronCommon):
    """Adaptive LIF parameters (subtype of RecurrentNeuronCommon)."""

    adapt_beta: float = Field(
        default=1.0,
        description=(
            "Adaptation scaling (dimensionless). Used by LIF-adapt neuron models "
            "to scale the adaptation current."
        ),
    )
    adapt_tau: float = Field(
        default=10.0,
        description=(
            "Adaptation time constant (ms) for LIF-adapt neuron models. Controls "
            "the decay of the adaptation current."
        ),
    )


class RecurrentNeuronConfig(RecurrentNeuronAdaptive):
    """Recurrent neuron parameters (backwards-compatible surface).

    This class remains the configuration object used throughout the codebase
    but exposes convenience accessors to obtain subtype instances suitable for
    model-specific usage (e.g. passing parameters to `eprop_iaf` vs
    `eprop_iaf_adapt`).

    Inherit from `RecurrentNeuronAdaptive` so adaptive keys are part of the
    canonical schema and therefore included in YAML/dict dumps and available
    when creating adaptive neuron populations.
    """

    # Provide properties to access grouped/subtype views without changing
    # how the rest of the code constructs or reads `NeuronsConfig.rec`.
    def as_common(self) -> RecurrentNeuronCommon:
        # Exclude adaptive-only keys so constructing the common view
        # doesn't fail validation when adapt fields are present.
        data = self.model_dump(exclude={"adapt_beta", "adapt_tau"})
        return RecurrentNeuronCommon(**data)

    def as_adaptive(self) -> RecurrentNeuronAdaptive:
        return RecurrentNeuronAdaptive(**self.model_dump())

    def to_nest_params(self, step_ms: float, include_adapt: bool = False) -> dict:
        """
        Produce a NEST-friendly parameter dictionary.

        - Converts `eligibility_tau_ms` and `tau_reg_ms` into `kappa` factors.
        - Excludes `V_m`; recurrent membrane state is initialized explicitly in
          `M1Network.build_network`.
        - When `include_adapt` is False, adaptation keys are removed so the
          resulting dict can be safely passed to non-adaptive neuron models.
        """
        params = self.model_dump(exclude={"eligibility_tau_ms", "tau_reg_ms", "V_m"})
        params["kappa"] = float(math.exp(-step_ms / self.eligibility_tau_ms))
        params["kappa_reg"] = float(math.exp(-step_ms / self.tau_reg_ms))
        if not include_adapt:
            params.pop("adapt_beta", None)
            params.pop("adapt_tau", None)
        return params


class OutputNeuronConfig(BaseModel):
    """Output neuron parameters."""

    C_m: float = Field(default=250.0, description="Membrane capacitance (pF)")
    E_L: float = Field(default=-70.0, description="Resting membrane potential (mV)")
    I_e: float = Field(default=0.0, description="External current (pA)")
    tau_m: float = Field(default=20.0, description="Membrane time constant (ms)")
    V_m: float = Field(default=0.0, description="Initial membrane potential (mV)")


class NeuronsConfig(BaseModel):
    """Neuron parameters."""

    n_rec: int = Field(default=400, description="Number of recurrent neurons")
    n_out: int = Field(default=2, description="Number of output neurons")
    exc_ratio: float = Field(
        default=0.8,
        description="Fraction of excitatory neurons in recurrent population",
    )
    exc_adapt_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of excitatory neurons that should use the eprop_iaf_adapt model"
        ),
    )
    rec: RecurrentNeuronConfig = Field(default_factory=RecurrentNeuronConfig)
    out: OutputNeuronConfig = Field(default_factory=OutputNeuronConfig)

    @property
    def n_exc(self) -> int:
        return int(self.n_rec * self.exc_ratio)

    @property
    def n_exc_adapt(self) -> int:
        return min(
            self.n_exc,
            int(math.floor(self.n_exc * self.exc_adapt_ratio + 0.5)),
        )

    @property
    def n_exc_regular(self) -> int:
        return self.n_exc - self.n_exc_adapt


class OptimizerConfig(BaseModel):
    """Optimizer parameters."""

    type: str = Field(default="gradient_descent", description="Optimizer type.")
    eta: float = Field(default=0.01, description="Learning rate for optimizer")
    Wmin: float = Field(description="Minimum synaptic weight (pA)")
    Wmax: float = Field(description="Maximum synaptic weight (pA)")
    optimize_each_step: bool = Field(
        default=False,
        description="If True, optimize each step, if False once per spike",
    )
    beta_1: Optional[float] = Field(
        default=None,
        description="Adam only: decay rate for the 1st moment (gradient) "
        "estimate. NEST default 0.9. Unset uses NEST's default.",
    )
    beta_2: Optional[float] = Field(
        default=None,
        description="Adam only: decay rate for the 2nd moment (variance) "
        "estimate. NEST default 0.999. Unset uses NEST's default.",
    )
    epsilon: Optional[float] = Field(
        default=None,
        description="Adam only: numerical-stability constant. NEST default "
        "1e-7. Unset uses NEST's default.",
    )


class ExcSynapseConfig(BaseModel):
    """Excitatory synapse parameters."""

    optimizer: OptimizerConfig = Field(
        default_factory=lambda: OptimizerConfig(eta=1.0e-05, Wmin=0.0, Wmax=1000.0)
    )


class InhSynapseConfig(BaseModel):
    """Inhibitory synapse parameters."""

    optimizer: OptimizerConfig = Field(
        default_factory=lambda: OptimizerConfig(eta=1.0e-05, Wmin=-1000.0, Wmax=0.0)
    )
    plastic: bool = Field(
        default=True,
        description="Enable plastic inhibitory recurrent synapses during training",
    )
    weight: float = Field(
        default=-1.0, description="Initial inhibitory synaptic weight (pA)"
    )


class DirectionalSynapseWeightConfig(BaseModel):
    """Directional initial synapse weight."""

    weight: float = Field(
        default=4.0, description="Initial synaptic weight for this projection (pA)"
    )


class BackgroundPoissonConfig(BaseModel):
    """Background Poisson drive into the recurrent population."""

    enabled: bool = Field(
        default=False,
        description="Enable background Poisson drive to recurrent neurons.",
    )
    rate_hz: float | None = Field(
        default=None,
        ge=0.0,
        description="Poisson generator rate in Hz.",
    )
    weight: float = Field(
        default=1.0,
        description="Static synaptic weight.",
    )
    delay: float = Field(
        default=1.0,
        gt=0.0,
        description="Static synaptic delay (ms).",
    )
    start_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Start time (ms).",
    )
    stop_ms: float | None = Field(
        default=None,
        gt=0.0,
        description="Stop time (ms). Defaults to the simulation duration.",
    )


class SynapsesConfig(BaseModel):
    """Synapse parameters."""

    w_input: float = Field(default=1.0, description="Default synaptic weight (pA)")
    w_rec: float = Field(default=4.0, description="Recurrent synaptic weight (pA)")
    g: float = Field(default=4.0, description="Inhibitory/excitatory weight ratio")
    conn_bernoulli_p: float = Field(
        default=0.1, description="Connection probability for recurrent connections"
    )
    static_delay: float = Field(
        default=1.0, description="Delay for static synapses (ms)"
    )
    feedback_delay: float = Field(
        default=1.0, description="Delay for feedback synapses (ms)"
    )
    rate_target_delay: float = Field(
        default=1.0, description="Delay for rate target synapses (ms)"
    )
    receptor_type: int = Field(
        default=2, description="Receptor type for rate target synapses"
    )
    exc: ExcSynapseConfig = Field(default_factory=ExcSynapseConfig)
    inh: InhSynapseConfig = Field(default_factory=InhSynapseConfig)
    rec_out: DirectionalSynapseWeightConfig = Field(
        default_factory=DirectionalSynapseWeightConfig
    )
    out_rec: DirectionalSynapseWeightConfig = Field(
        default_factory=DirectionalSynapseWeightConfig
    )
    out_rec_random: bool = Field(
        default=False,
        description="Draw learning-signal feedback weights from "
        "normal(0, |out_rec.weight|) (random sign) instead of "
        "normal(out_rec.weight, 10%)",
    )


class MultimeterRecConfig(BaseModel):
    """Multimeter recording configuration for recurrent neurons."""

    interval: float = Field(default=1.0, description="Recording interval (ms)")
    record_from: List[str] = Field(
        default=["V_m", "surrogate_gradient", "learning_signal"],
        description="Variables to record from recurrent neurons",
    )


class MultimeterOutConfig(BaseModel):
    """Multimeter recording configuration for output neurons."""

    interval: float = Field(default=1.0, description="Recording interval (ms)")
    record_from: List[str] = Field(
        default=[
            "V_m",
            "readout_signal",
            "target_signal",
            "error_signal",
        ],
        description="Variables to record from output neurons",
    )


class RecordingConfig(BaseModel):
    """Recording parameters."""

    n_record: int = Field(default=2, description="Number of neurons to record")
    n_record_w: int = Field(default=5, description="Number of weights to record")
    mm_rec: MultimeterRecConfig = Field(default_factory=MultimeterRecConfig)
    mm_out: MultimeterOutConfig = Field(default_factory=MultimeterOutConfig)


class PlottingConfig(BaseModel):
    """Plotting parameters."""

    do_plotting: bool = Field(
        default=True,
        description="Enable or disable plotting",
    )

    spikes_plot_n_sequences: int = Field(
        default=1,
        ge=1,
        description="Number of consecutive sequences shown in the spikes-and-dynamics plots.",
    )


class ConvergenceConfig(BaseModel):
    """Post-training convergence verification."""

    enabled: bool = Field(
        default=True, description="Run firing-rate convergence check after training"
    )
    min_firing_rate_hz: float = Field(
        default=5.0,
        description="Below this rate, the recurrent population is considered dead",
    )
    max_firing_rate_hz: float = Field(
        default=50.0,
        description="Above this rate, the recurrent population is considered diverged",
    )


class MotorControllerConfig(BaseModel):
    """Complete configuration for the motor controller model."""

    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    training: TrainingSignalConfig = Field(default_factory=TrainingSignalConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    rbf: RBFConfig = Field(default_factory=RBFConfig)
    neurons: NeuronsConfig = Field(default_factory=NeuronsConfig)
    synapses: SynapsesConfig = Field(default_factory=SynapsesConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    plotting: PlottingConfig = Field(default_factory=PlottingConfig)
    convergence: ConvergenceConfig = Field(default_factory=ConvergenceConfig)
    background: BackgroundPoissonConfig = Field(default_factory=BackgroundPoissonConfig)

    git_commit: str = Field(
        default="unknown", description="Git commit hash of the training code"
    )

    @classmethod
    def from_yaml(cls, path: Path | str) -> "MotorControllerConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Validated MotorControllerConfig instance.
        """
        path = Path(path)
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

    def to_yaml(self, path: Path | str) -> None:
        """Save configuration to a YAML file.

        Args:
            path: Path where the YAML file will be saved.
        """
        path = Path(path)
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)

    def to_dict(self) -> dict:
        """Convert configuration to a dictionary (for backward compatibility).

        Excludes None values to maintain compatibility with existing code that checks
        for key existence rather than None values.

        Returns:
            Dictionary representation of the configuration.
        """
        return self.model_dump(exclude_none=True)

    def hash(self) -> str:
        """
        Compute a SHA256 hash of the configuration for versioning or caching.

        Returns:
            str: The SHA256 hexadecimal digest representing the current configuration state.
        """
        """Compute a SHA256 hash of the configuration for versioning or caching."""
        config_bytes = yaml.dump(self.model_dump(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(config_bytes).hexdigest()

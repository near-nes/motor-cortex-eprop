"""
M1Network: Encapsulates the e-prop M1 network for spike-based input tasks.
"""

from pathlib import Path
from typing import Protocol, Tuple

import nest
import numpy as np
import structlog

from .config_schema import MotorControllerConfig


class M1SubModule(Protocol):
    """Structural interface for M1 submodule implementations."""

    def connect(self, source_population): ...
    def get_output_pops(self) -> Tuple: ...


def get_weights(pop_pre, pop_post):
    """Extract connection weights between two populations as a dictionary."""
    conns = nest.GetConnections(pop_pre, pop_post).get(["source", "target", "weight"])
    if not len(conns["source"]):
        return {
            "source": [],
            "target": [],
            "weight": [],
            "len_source": len(pop_pre),
            "len_target": len(pop_post),
        }
    # consider a more robust global_to_local_ids-like function
    conns["source"] = np.array(conns["source"]) - np.min(conns["source"])
    conns["target"] = np.array(conns["target"]) - np.min(conns["target"])
    conns["len_source"] = len(pop_pre)
    conns["len_target"] = len(pop_post)
    return conns


def line_delays(spec, step_ms):
    """Distinct delay-line delays: spec.levels values spread evenly in spec.uniform_ms,
    rounded to the step (at least one step)."""
    low, high = spec.uniform_ms
    levels = np.linspace(low, high, spec.levels)
    return np.unique(np.maximum(step_ms, np.round(levels / step_ms) * step_ms))


class M1Network:
    def __init__(self, config: MotorControllerConfig):
        self._log: structlog.BoundLogger = structlog.get_logger("m1_network")
        self.config = config
        self.trained = False

        self.nrns_rec = None
        self.nrns_out_p = None
        self.nrns_out_n = None
        self.nrns_rb = None
        self.nrns_parrot = None
        # Population projecting to the recurrent layer: nrns_rb, or its delay lines
        self.nrns_rb_to_rec = None
        self.delay_lines = []

    def save_weights(self, path: Path):
        """Saves trained weights to file and keeps them in memory."""
        nrns_out = self.nrns_out_p + self.nrns_out_n
        self.saved_weights = {
            "rec_rec": get_weights(self.nrns_rec, self.nrns_rec),
            "rec_out": get_weights(self.nrns_rec, nrns_out),
            "rb_rec": get_weights(self.nrns_rb_to_rec, self.nrns_rec),
        }
        np.savez(path, **self.saved_weights)
        self._log.debug("weights saved", path=str(path))

    def load_weights(self, weights_path: Path):
        """Loads weights from file directly into memory."""
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        # Load npz and convert numpy object arrays back to standard dictionaries
        loaded = np.load(weights_path, allow_pickle=True)
        self.saved_weights = {key: loaded[key].item() for key in loaded.files}

        self.trained = True
        self._log.debug("weights loaded", path=str(weights_path))

    def connect(self, source_population, params={}):
        """
        Connect source population (Planner) to this M1 submodule.
        Pipes Planner spikes directly into the M1 RB neurons for inference.
        """
        nest.Connect(
            source_population,
            self.nrns_rb,
            "all_to_all",
            {"synapse_model": "static_synapse", "weight": 1.0, **params},
        )
        return nest.GetConnections(source_population, self.nrns_rb)

    def get_output_pops(self):
        """
        Get the output populations from this M1 submodule.
        Returns the positive and negative readout neuron populations.
        """
        return self.nrns_out_p, self.nrns_out_n

    def build_network(
        self,
        simulation_time_ms: float,
        train: bool = False,
        output_neuron_model: str = "eprop_readout",
        output_neuron_params: dict | None = None,
        n_out: int | None = None,
    ):
        """
        Builds the M1 SNN in NEST.

        When train=False (default): uses saved weights with static synapses for inference.
        When train=True: creates plastic e-prop synapses with random initial weights for training.

        Args:
            simulation_time_ms: Total simulation duration in ms.
            train: If True, build for training with plastic synapses. If False, build for inference.
            output_neuron_model: Neuron model for output layer (ignored when train=True).
            output_neuron_params: Parameters for the output neuron model. If None,
                uses config neurons.out params. ``simulation_steps`` is always
                added automatically.
            n_out: Total number of output neurons (must be even). If None, uses
                config n_out (default 2). When larger than n_out, the trained rec→out
                weights are tiled so each half of the population receives the same
                projection, giving independent Poisson realizations that reduce noise.
        """
        if not train and getattr(self, "saved_weights", None) is None:
            raise ValueError(f"no weights loaded, cannot build network for inference")

        n_out = n_out or self.config.neurons.n_out

        if n_out % 2 != 0:
            raise ValueError(
                f"n_out_pop must be even (got {n_out}), "
                "each half maps to pos/neg output channel"
            )
        if train and n_out != self.config.neurons.n_out:
            raise ValueError(
                "n_out_pop override is only supported for inference, not training"
            )

        self._log.debug(
            "building M1 network", mode="training" if train else "inference"
        )

        step_ms = self.config.simulation.step
        simulation_steps = int(simulation_time_ms / step_ms + 1)
        sequence_duration_ms = self.config.training.sequence_duration_ms

        # 1. Create RB Neurons
        rbf_cfg = self.config.rbf
        n_rb = rbf_cfg.num_centers

        params_rb = {
            "kp": rbf_cfg.kp,
            "base_rate": rbf_cfg.base_rate,
            "buffer_size": rbf_cfg.buffer_size,
            "simulation_steps": simulation_steps,
            "sdev": rbf_cfg.sdev_hz,
            "max_peak_rate": rbf_cfg.max_peak_rate_hz,
        }
        self.nrns_rb = nest.Create("rb_neuron_nestml", n_rb)
        nest.SetStatus(self.nrns_rb, params_rb)

        desired_rates = np.linspace(
            rbf_cfg.desired_min_rate, rbf_cfg.desired_max_rate, n_rb
        )
        for i, nrn in enumerate(self.nrns_rb):
            nest.SetStatus(nrn, {"desired": desired_rates[i]})

        # Optional RB delay lines: one parrot copy of the RB layer per delay
        self.nrns_rb_to_rec = self.nrns_rb
        self.delay_lines = []
        if rbf_cfg.synapse_delays is not None:
            for delay in line_delays(rbf_cfg.synapse_delays, step_ms):
                line = nest.Create("parrot_neuron", n_rb)
                nest.Connect(
                    self.nrns_rb,
                    line,
                    "one_to_one",
                    {
                        "synapse_model": "static_synapse",
                        "weight": 1.0,
                        "delay": float(delay),
                    },
                )
                self.delay_lines.append(line)
            self.nrns_rb_to_rec = self.delay_lines[0]
            for line in self.delay_lines[1:]:
                self.nrns_rb_to_rec += line

        # 2. Create Recurrent & Output Neurons
        n_rec = self.config.neurons.n_rec
        n_per_channel = n_out // 2
        n_exc = self.config.neurons.n_exc
        n_exc_adapt = self.config.neurons.n_exc_adapt
        n_exc_regular = self.config.neurons.n_exc_regular
        n_inh = n_rec - n_exc
        rec_cfg = self.config.neurons.rec
        rec_params_regular = rec_cfg.to_nest_params(step_ms, include_adapt=False)
        rec_params_adapt = rec_cfg.to_nest_params(step_ms, include_adapt=True)

        recurrent_parts = []
        if n_exc_regular:
            recurrent_parts.append(
                nest.Create("eprop_iaf", n_exc_regular, rec_params_regular)
            )
        if n_exc_adapt:
            recurrent_parts.append(
                nest.Create("eprop_iaf_adapt", n_exc_adapt, rec_params_adapt)
            )
        if n_inh:
            recurrent_parts.append(nest.Create("eprop_iaf", n_inh, rec_params_regular))

        self.nrns_rec = recurrent_parts[0]
        for part in recurrent_parts[1:]:
            self.nrns_rec += part
        # Set initial states of recurrent neurons to random values to break symmetry.
        nest.SetStatus(
            self.nrns_rec,
            {
                "V_m": nest.random.normal(
                    mean=self.config.neurons.rec.E_L,
                    std=abs(self.config.neurons.rec.E_L * 0.1),
                ),
            },
        )

        if train:
            out_params = {
                **self.config.neurons.out.model_dump(),
                "eprop_isi_trace_cutoff": sequence_duration_ms,
            }
            self.nrns_out_p = nest.Create(
                "eprop_readout",
                n_per_channel,
                out_params,
            )
            self.nrns_out_n = nest.Create(
                "eprop_readout",
                n_per_channel,
                out_params,
            )
        else:
            out_params = output_neuron_params or self.config.neurons.out.model_dump()
            if output_neuron_model == "eprop_readout":
                out_params = {
                    **out_params,
                    "eprop_isi_trace_cutoff": sequence_duration_ms,
                }
            self.nrns_out_p = nest.Create(output_neuron_model, n_per_channel)
            nest.SetStatus(self.nrns_out_p, out_params)
            self.nrns_out_n = nest.Create(output_neuron_model, n_per_channel)
            nest.SetStatus(self.nrns_out_n, out_params)

        # 3. Create Connections
        if train:
            self._connect_for_training(step_ms, n_exc)
        else:
            self._connect_from_saved_weights()

    def _connect_for_training(self, step_ms, n_exc):
        """Create plastic e-prop connections for training.

        Uses explicit excitatory/inhibitory recurrent populations with
        sign-constrained optimizer bounds. Excitatory and inhibitory recurrent
        projections use separate synapse models. Readout projection and
        learning-signal feedback are applied to excitatory recurrent neurons.
        """
        syn_cfg = self.config.synapses
        n_rec = self.config.neurons.n_rec

        nrns_rec_exc = self.nrns_rec[:n_exc]
        nrns_rec_inh = self.nrns_rec[n_exc:]

        optimizer_exc = syn_cfg.exc.optimizer
        optimizer_inh = syn_cfg.inh.optimizer

        params_syn_eprop_exc = {
            "optimizer": {
                **optimizer_exc.model_dump(exclude_none=True),
                "batch_size": self.config.task.gradient_batch_size,
            },
        }
        nest.CopyModel(
            "eprop_synapse",
            "eprop_synapse_m1_exc",
            params_syn_eprop_exc,
        )
        if syn_cfg.inh.plastic:
            params_syn_eprop_inh = {
                "optimizer": {
                    **optimizer_inh.model_dump(exclude_none=True),
                    "batch_size": self.config.task.gradient_batch_size,
                },
                "weight": syn_cfg.inh.weight,
            }
            nest.CopyModel(
                "eprop_synapse",
                "eprop_synapse_m1_inh",
                params_syn_eprop_inh,
            )
            self._log.info("inhibitory recurrent synapses are plastic during training")
        else:
            self._log.debug("inhibitory recurrent synapses are static during training")

        w_input = syn_cfg.w_input
        w_rec = syn_cfg.w_rec
        w_rec_out = syn_cfg.rec_out.weight
        w_out_rec = syn_cfg.out_rec.weight
        g = syn_cfg.g

        # RB -> Rec
        if self.delay_lines:
            self._connect_rb_delay_lines(
                w_input, optimizer_exc.Wmin, optimizer_exc.Wmax, syn_cfg.static_delay
            )
        else:
            nest.Connect(
                self.nrns_rb,
                self.nrns_rec,
                "all_to_all",
                {
                    "synapse_model": "eprop_synapse_m1_exc",
                    "delay": syn_cfg.static_delay,
                    "weight": nest.math.redraw(
                        nest.random.normal(mean=w_input, std=w_input * 0.1),
                        min=optimizer_exc.Wmin,
                        max=optimizer_exc.Wmax,
                    ),
                },
            )

        params_conn_bernoulli = {
            "rule": "pairwise_bernoulli",
            "p": syn_cfg.conn_bernoulli_p,
            "allow_autapses": False,
        }

        params_syn_rec_exc = {
            "synapse_model": "eprop_synapse_m1_exc",
            "delay": step_ms,
            "weight": nest.math.redraw(
                nest.random.normal(mean=w_rec, std=w_rec * 0.1),
                min=optimizer_exc.Wmin,
                max=optimizer_exc.Wmax,
            ),
        }
        params_syn_rec_inh = {
            "synapse_model": (
                "eprop_synapse_m1_inh" if syn_cfg.inh.plastic else "static_synapse"
            ),
            "delay": step_ms,
            "weight": nest.math.redraw(
                nest.random.normal(mean=-w_rec * g, std=g * w_rec * 0.1),
                min=optimizer_inh.Wmin,
                max=optimizer_inh.Wmax,
            ),
        }
        params_syn_rec_out = {
            "synapse_model": "eprop_synapse_m1_exc",
            "delay": step_ms,
            "weight": nest.math.redraw(
                nest.random.normal(mean=w_rec_out, std=abs(w_rec_out) * 0.1),
                min=optimizer_exc.Wmin,
                max=optimizer_exc.Wmax,
            ),
        }

        # Rec_exc -> Rec, Rec_inh -> Rec
        if len(nrns_rec_exc):
            nest.Connect(
                nrns_rec_exc,
                self.nrns_rec,
                params_conn_bernoulli,
                params_syn_rec_exc,
            )
        if len(nrns_rec_inh):
            nest.Connect(
                nrns_rec_inh,
                self.nrns_rec,
                params_conn_bernoulli,
                params_syn_rec_inh,
            )

        # Readout projection from excitatory recurrent neurons.
        nrns_out = self.nrns_out_p + self.nrns_out_n
        if len(nrns_rec_exc):
            nest.Connect(nrns_rec_exc, nrns_out, "all_to_all", params_syn_rec_out)

        # Learning-signal feedback to recurrent neurons.
        if syn_cfg.out_rec_random:
            # Random sign: each neuron gets its own mix of the two channel errors.
            w_feedback = nest.random.normal(mean=0.0, std=abs(w_out_rec))
        else:
            w_feedback = nest.math.redraw(
                nest.random.normal(mean=w_out_rec, std=abs(w_out_rec) * 0.1),
                min=optimizer_exc.Wmin,
                max=optimizer_exc.Wmax,
            )
        nest.Connect(
            nrns_out,
            self.nrns_rec,
            "all_to_all",
            {
                "synapse_model": "eprop_learning_signal_connection",
                "delay": syn_cfg.feedback_delay,
                "weight": w_feedback,
            },
        )

    def _connect_rb_delay_lines(self, w_input, w_min, w_max, delay):
        """Plastic RB -> Rec synapses through delay lines.

        Each recurrent neuron receives every RB neuron once, from a delay line
        drawn at random per (RB, Rec) pair.
        """
        rng = np.random.default_rng(self.config.rbf.synapse_delays.seed)
        n_rb, n_rec = len(self.nrns_rb), len(self.nrns_rec)
        level = rng.integers(0, len(self.delay_lines), size=(n_rb, n_rec))
        rb_idx, rec_idx = np.meshgrid(
            np.arange(n_rb), np.arange(n_rec), indexing="ij"
        )
        source_ids = np.asarray(self.nrns_rb_to_rec.tolist())
        sources = source_ids[(level * n_rb + rb_idx).ravel()]
        targets = np.asarray(self.nrns_rec.tolist())[rec_idx.ravel()]

        # Initial weights from normal(w_input, 10%), redrawn inside [w_min, w_max]
        weights = rng.normal(w_input, w_input * 0.1, sources.size)
        out_of_bounds = (weights < w_min) | (weights > w_max)
        while out_of_bounds.any():
            weights[out_of_bounds] = rng.normal(
                w_input, w_input * 0.1, out_of_bounds.sum()
            )
            out_of_bounds = (weights < w_min) | (weights > w_max)

        nest.Connect(
            sources,
            targets,
            "one_to_one",
            {
                "synapse_model": "eprop_synapse_m1_exc",
                "delay": np.full(sources.size, float(delay)),
                "weight": weights,
            },
        )

    def _connect_from_saved_weights(self):
        """Inject exact saved topology with static synapses for inference."""

        def apply_saved(pop_pre, pop_post, key):
            w_dict = self.saved_weights.get(key)
            if not w_dict or len(w_dict["source"]) == 0:
                self._log.warning("no weights found", key=key)
                return

            pre_ids = pop_pre.tolist()
            post_ids = pop_post.tolist()
            sources = [pre_ids[s] for s in w_dict["source"]]
            targets = [post_ids[t] for t in w_dict["target"]]
            weights = list(w_dict["weight"])

            nest.Connect(
                sources,
                targets,
                "one_to_one",
                {"synapse_model": "static_synapse", "weight": weights},
            )

        apply_saved(self.nrns_rb_to_rec, self.nrns_rec, "rb_rec")
        apply_saved(self.nrns_rec, self.nrns_rec, "rec_rec")

        # rec→out: tile trained weights across output populations
        w_dict = self.saved_weights.get("rec_out")

        base_sources = np.array(w_dict["source"], dtype=int)
        base_targets = np.array(w_dict["target"], dtype=int)
        base_weights = np.array(w_dict["weight"])
        rec_ids = np.array(self.nrns_rec)
        self.conns_rec_out = []

        for trained_idx, pop in enumerate([self.nrns_out_p, self.nrns_out_n]):
            mask = base_targets == trained_idx
            src = rec_ids[base_sources[mask]]
            wts = base_weights[mask]
            pop_ids = np.array(pop)

            # Each output neuron gets same trained projection:
            # sources: [s0, s1, ..., sK, s0, s1, ..., sK, ...]
            # weights: [w0, w1, ..., wK, w0, w1, ..., wK, ...]
            # targets: [t0, t0, ..., t0, t1, t1, ..., t1, ...]
            nest.Connect(
                np.tile(src, len(pop_ids)),
                np.repeat(pop_ids, len(src)),
                "one_to_one",
                {
                    "synapse_model": "static_synapse",
                    "weight": np.tile(wts, len(pop_ids)),
                },
            )
            # for s, t, w in zip(
            #     np.tile(src, len(pop_ids)).tolist(),
            #     np.repeat(pop_ids, len(src)).tolist(),
            #     np.tile(wts, len(pop_ids)).tolist(),
            # ):
            #     nest.Connect(
            #         [s],
            #         [t],
            #         "one_to_one",
            #         {
            #             "synapse_model": "static_synapse",
            #             "weight": [0],
            #         },
            #     )
            #     self.conns_rec_out.append((s, t, w))

        self._log.debug("M1 network built and ready for integration")

    def connect_rec_out(self):
        self._log.debug("connecting updated weights")
        for s, t, w in self.conns_rec_out:
            conn = nest.GetConnections(
                nest.NodeCollection([s]), nest.NodeCollection([t])
            )
            nest.SetStatus(conn, {"weight": w})
        self._log.debug("connected updated weights rec to out")

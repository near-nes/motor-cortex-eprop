"""
run_m1.py: Script to run M1 training/loading and standalone inference test.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nest
import numpy as np
import structlog

from .config_schema import MotorControllerConfig, TrainingTimings
from .m1_factory import get_m1_or_train
from .m1_network import M1Network
from .signals import generate_training_signals
from .utils import install_nestml_module
from .background import connect_background_poisson

_log = structlog.get_logger("m1_train")


def run_inference_test(
    config: MotorControllerConfig,
    network: M1Network,
    artifacts_dir: Path,
    nest_module: str,
):
    """Run standalone inference using tracking_neuron_nestml as planner input."""
    timings = TrainingTimings.from_config(config)
    rng_seed = config.inference.rng_seed
    if rng_seed is None:
        rng_seed = config.simulation.rng_seed

    nest.ResetKernel()
    nest.SetKernelStatus(
        {
            "resolution": config.simulation.step,
            "total_num_virtual_procs": config.simulation.total_num_virtual_procs,
            "rng_seed": rng_seed,
        }
    )
    np.random.seed(rng_seed)
    install_nestml_module(nest_module)

    training_cfg = config.training
    inference_cfg = config.inference
    step_ms = timings.step_ms

    n_trajectories = len(inference_cfg.trajectories)

    # Run one configured sequence per trajectory.
    n_steps_per_seq = timings.n_timesteps_per_sequence
    sim_time_ms = n_steps_per_seq * n_trajectories * step_ms

    network.build_network(simulation_time_ms=sim_time_ms)
    connect_background_poisson(
        target_population=network.nrns_rec,
        simulation_time_ms=sim_time_ms,
        config=config,
    )

    # Build planner trajectory from configured inference trajectories.
    all_signals = [
        generate_training_signals(
            spec,
            training_cfg,
            step_ms,
            config.task.input_shift_ms,
        )
        for spec in inference_cfg.trajectories
    ]

    full_traj = np.concatenate([sig.input_trajectory for sig in all_signals])
    # Pad trajectory to guarantee it covers the full simulation
    n_sim_steps = int(sim_time_ms / step_ms) + 1
    if len(full_traj) < n_sim_steps:
        full_traj = np.pad(
            full_traj, (0, n_sim_steps - len(full_traj)), constant_values=full_traj[-1]
        )
    sim_steps = len(full_traj)

    n_input = training_cfg.n_input_neurons
    planner_pos = nest.Create("tracking_neuron_nestml", n_input)
    nest.SetStatus(
        planner_pos,
        {
            "kp": training_cfg.planner_kp,
            "base_rate": training_cfg.planner_base_rate,
            "pos": True,
            "traj": full_traj.tolist(),
            "simulation_steps": sim_steps,
        },
    )

    planner_neg = nest.Create("tracking_neuron_nestml", n_input)
    nest.SetStatus(
        planner_neg,
        {
            "kp": training_cfg.planner_kp,
            "base_rate": training_cfg.planner_base_rate,
            "pos": False,
            "traj": full_traj.tolist(),
            "simulation_steps": sim_steps,
        },
    )

    network.connect(planner_pos)
    # network.connect(planner_neg)

    out_pos, out_neg = network.get_output_pops()

    mm_out = nest.Create(
        "multimeter",
        {
            "record_from": ["readout_signal"],
            "interval": step_ms,
            "start": step_ms,
            "stop": sim_time_ms,
        },
    )
    nest.Connect(mm_out, out_pos + out_neg)

    # Keep eprop_readout learning-window gate open during standalone inference.
    gen_learning_window = nest.Create("step_rate_generator", 1)
    nest.SetStatus(
        gen_learning_window[0],
        {
            "amplitude_times": [step_ms],
            "amplitude_values": [1.0],
        },
    )
    nest.Connect(
        gen_learning_window,
        out_pos + out_neg,
        "all_to_all",
        {
            "synapse_model": "rate_connection_delayed",
            "delay": step_ms,
            "receptor_type": 1,
        },
    )

    sr_rb = nest.Create("spike_recorder", {"start": step_ms, "stop": sim_time_ms})
    nest.Connect(network.nrns_rb, sr_rb)

    sr_rec = nest.Create("spike_recorder", {"start": step_ms, "stop": sim_time_ms})
    nest.Connect(network.nrns_rec, sr_rec)

    _log.debug("simulating inference", sim_time_ms=sim_time_ms)
    nest.Simulate(sim_time_ms)

    # Plot
    events = mm_out.get("events")
    idc_pos = events["senders"] == out_pos.tolist()[0]
    idc_neg = events["senders"] == out_neg.tolist()[0]
    events_rb = sr_rb.get("events")
    events_rec = sr_rec.get("events")

    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 10), dpi=300)

    # Row 0: planner input trajectory
    t_traj = np.arange(len(full_traj)) * step_ms
    axs[0].plot(t_traj, np.rad2deg(full_traj), lw=1.5, color="#1f77b4")
    axs[0].set_ylabel("planner (deg)")
    axs[0].grid(True, linestyle="--", alpha=0.3)

    # Row 1: RBF spike raster
    rb_ids = network.nrns_rb.tolist()
    rb_mask = np.isin(events_rb["senders"], rb_ids)
    if np.any(rb_mask):
        axs[1].scatter(
            events_rb["times"][rb_mask],
            events_rb["senders"][rb_mask],
            s=2,
            color="black",
            alpha=0.7,
        )
    axs[1].set_ylabel(r"$z_{rb}$")
    axs[1].grid(True, linestyle="--", alpha=0.3)

    # Row 2: M1 recurrent spike raster, colored by neuron type
    # (nrns_rec is ordered: regular excitatory, adaptive excitatory, inhibitory)
    rec_ids = np.asarray(network.nrns_rec.tolist())
    n_exc_regular = config.neurons.n_exc_regular
    n_exc = config.neurons.n_exc
    rec_types = [
        ("E", rec_ids[:n_exc_regular], "#1b7837"),
        ("E adapt", rec_ids[n_exc_regular:n_exc], "#7fc97f"),
        ("I", rec_ids[n_exc:], "#ff7f0e"),
    ]
    for label, ids, color in rec_types:
        type_mask = np.isin(events_rec["senders"], ids)
        if np.any(type_mask):
            axs[2].scatter(
                events_rec["times"][type_mask],
                events_rec["senders"][type_mask],
                s=2,
                color=color,
                alpha=0.7,
                label=f"{label} ({len(ids)})",
            )
    axs[2].set_ylabel(r"$z_{rec}$")
    axs[2].legend(loc="upper right", markerscale=4, fontsize=8)
    axs[2].grid(True, linestyle="--", alpha=0.3)

    # Row 3: readout signals, with the target signals dashed
    target_pos = np.concatenate([sig.target_rates_pos for sig in all_signals])
    target_neg = np.concatenate([sig.target_rates_neg for sig in all_signals])
    t_target = np.arange(1, len(target_pos) + 1) * step_ms
    axs[3].plot(
        events["times"][idc_pos],
        events["readout_signal"][idc_pos],
        label="Pos Readout",
        color="blue",
        alpha=0.6,
    )
    axs[3].plot(
        events["times"][idc_neg],
        events["readout_signal"][idc_neg],
        label="Neg Readout",
        color="red",
        alpha=0.6,
    )
    axs[3].plot(t_target, target_pos, label="Pos Target", color="navy", ls="--", lw=1.2)
    axs[3].plot(
        t_target, target_neg, label="Neg Target", color="darkred", ls="--", lw=1.2
    )
    axs[3].set_ylabel("Rate Signal")
    axs[3].set_xlabel("Time (ms)")
    axs[3].legend(ncol=2, fontsize=8)
    axs[3].grid(True, linestyle="--", alpha=0.3)

    # Trajectory boundaries
    total_seq_ms = n_steps_per_seq * step_ms
    for i in range(1, n_trajectories):
        for ax in axs:
            ax.axvline(x=i * total_seq_ms, color="gray", linestyle="--", alpha=0.5)

    fig.suptitle(
        f"Standalone Inference Test ({n_trajectories} Trajectories)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()

    plot_path = artifacts_dir / "standalone_inference_test.png"
    fig.savefig(plot_path)
    plt.close(fig)
    _log.debug(f"inference test complete {plot_path}")

    # Return readout arrays for downstream use
    return events["readout_signal"][idc_pos], events["readout_signal"][idc_neg]


def main():
    parser = argparse.ArgumentParser(
        description="Run M1 Network Training + Inference Test"
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force retraining even if cache exists",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to experiment YAML config (default: built-in MotorControllerConfig defaults)",
    )
    default_artifacts = Path(__file__).resolve().parent.parent.parent / "results"
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_artifacts,
        help=f"Directory to save artifacts (default: {default_artifacts})",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run subdirectory name created inside --output-dir",
    )
    parser.add_argument(
        "--nest-module",
        type=str,
        default="motor_neuron_module",
        help="NEST module (default: motor_neuron_module; use custom_stdp_module in controller)",
    )
    args = parser.parse_args()

    if args.config is not None:
        config = MotorControllerConfig.from_yaml(args.config)
    else:
        config = MotorControllerConfig()

    artifacts_dir = (
        args.output_dir / args.run_name if args.run_name else args.output_dir
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    network = get_m1_or_train(
        config,
        artifacts_dir=artifacts_dir,
        force_retrain=args.force_retrain,
        nest_module=args.nest_module,
    )

    run_inference_test(config, network, artifacts_dir, args.nest_module)


if __name__ == "__main__":
    main()

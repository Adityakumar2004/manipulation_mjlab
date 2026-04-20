"""Compute baseline sim-vs-real RMSE using the current XML parameters.

Runs a closed-loop OSC replay for each experiment in logs/ and reports
per-joint and overall RMSE — no CMA-ES, no parameter changes.
Saves one figure per experiment and an aggregate figure to --plot-dir.

Run (must be executed from sysid/ directory):
    cd sysid/
    python cma_es/baseline_rmse.py --logs-dir logs
    python cma_es/baseline_rmse.py --logs-dir logs --osc-backend pinocchio
    python cma_es/baseline_rmse.py --logs-dir logs --max-steps 5000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))

# reuse helpers from run_cmaes
import run_cmaes
from run_cmaes import (
    ARM_JOINT_NAMES,
    MAX_JOINT_TORQUE,
    N_ARM_JOINTS,
    PHYSICS_DT,
    POSTURE_KP, POSTURE_KD, POSTURE_WEIGHT,
    _ASSETS_DIR,
    get_assets,
    kinova_deg_to_rad,
    load_and_resample,
    HOME_DEG,
)
_TORQUE_XML = run_cmaes._TORQUE_XML
from osc_pinocchio import _PinocchioArm, _compute_osc_single


def replay_experiment(
    ed:           dict,
    model_cpu:    mujoco.MjModel,
    arm_dof_ids:  list[int],
    arm_ctrl_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Replay one experiment with current XML params using plain CPU MuJoCo.

    Uses mujoco.MjData + mujoco.mj_step directly — no mjwarp, no GPU overhead.
    OSC torques computed via direct Pinocchio call (no thread pool overhead).

    Returns:
        sim_q:  (T, 7) simulated joint positions (rad)
        real_q: (T, 7) real joint positions (rad, resampled)
    """
    T           = len(ed["t"])
    posture_rad = kinova_deg_to_rad(HOME_DEG)

    # plain CPU MuJoCo data — one copy of the model, direct C calls
    data = mujoco.MjData(model_cpu)
    mujoco.mj_resetData(model_cpu, data)
    for j, dof in enumerate(arm_dof_ids):
        data.qpos[dof] = float(ed["q0"][j])
    mujoco.mj_forward(model_cpu, data)

    # OSC — one Pinocchio arm instance, called directly (no thread pool overhead)
    arm = _PinocchioArm()

    sim_q = np.zeros((T, N_ARM_JOINTS), dtype=np.float32)

    for step in range(T):
        tgt_pos  = ed["tgt_pos"][step]   # (3,)
        tgt_quat = ed["tgt_quat"][step]  # (4,) xyzw

        q_np  = data.qpos[arm_dof_ids].copy()
        dq_np = data.qvel[arm_dof_ids].copy()

        tau_np = _compute_osc_single(
            arm, tgt_pos, tgt_quat, q_np, dq_np, posture_rad
        )   # (7,)

        # record sim q before stepping
        sim_q[step] = q_np

        # apply torques and step
        for j, ctrl_id in enumerate(arm_ctrl_ids):
            data.ctrl[ctrl_id] = float(tau_np[j])
        mujoco.mj_step(model_cpu, data)

    return sim_q, ed["q"][:T]


def plot_experiment(
    exp_name:   str,
    t:          np.ndarray,   # (T,) time in seconds (uniform)
    sim_q:      np.ndarray,   # (T, 7) rad
    real_q:     np.ndarray,   # (T, 7) rad
    out_path:   Path,
) -> None:
    """7-joint overlay + per-joint error plot for one experiment."""
    T = len(t)
    sim_deg  = np.degrees(sim_q)
    real_deg = np.degrees(real_q)
    err_deg  = sim_deg - real_deg
    rmse_per_joint = np.sqrt(np.mean(err_deg**2, axis=0))

    fig, axes = plt.subplots(7, 2, figsize=(14, 18), sharex=True)
    fig.suptitle(f"{exp_name}  —  baseline sim vs real\n"
                 f"overall RMSE {np.sqrt(np.mean(err_deg**2)):.3f} deg", fontsize=13)

    for j in range(7):
        ax_q   = axes[j, 0]
        ax_err = axes[j, 1]

        ax_q.plot(t, real_deg[:, j], color="tab:blue",  lw=1.2, label="real")
        ax_q.plot(t, sim_deg[:, j],  color="tab:orange", lw=1.0, ls="--", label="sim")
        ax_q.set_ylabel(f"j{j+1} (deg)", fontsize=8)
        ax_q.tick_params(labelsize=7)
        if j == 0:
            ax_q.legend(fontsize=7, loc="upper right")

        ax_err.plot(t, err_deg[:, j], color="tab:red", lw=0.9)
        ax_err.axhline(0, color="k", lw=0.5, ls=":")
        ax_err.set_ylabel(f"err j{j+1}\n(deg)", fontsize=8)
        ax_err.tick_params(labelsize=7)
        ax_err.set_title(f"RMSE {rmse_per_joint[j]:.3f} deg", fontsize=8)

    for ax in axes[-1]:
        ax.set_xlabel("time (s)", fontsize=9)

    axes[0, 0].set_title("joint position (deg)", fontsize=9)
    axes[0, 1].set_title("sim − real error (deg)", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_aggregate(
    exp_names:   list[str],
    rmse_joints: np.ndarray,   # (n_exps, 7)
    rmse_overall: np.ndarray,  # (n_exps,)
    rmse_agg_joints: np.ndarray,  # (7,)
    rmse_agg_overall: float,
    out_path:    Path,
) -> None:
    """Bar chart of per-joint RMSE across experiments."""
    n_exps = len(exp_names)
    x      = np.arange(N_ARM_JOINTS)
    width  = 0.8 / (n_exps + 1)
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Baseline sim-vs-real RMSE across experiments", fontsize=12)

    ax = axes[0]
    for i, name in enumerate(exp_names):
        ax.bar(x + i * width, rmse_joints[i], width, label=name,
               color=colors[i % 10], alpha=0.85)
    ax.bar(x + n_exps * width, rmse_agg_joints, width, label="aggregate",
           color="k", alpha=0.6)
    ax.set_xticks(x + width * n_exps / 2)
    ax.set_xticklabels([f"j{j+1}" for j in range(N_ARM_JOINTS)])
    ax.set_ylabel("RMSE (deg)")
    ax.set_title("Per-joint RMSE")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    bars = ax2.bar(exp_names + ["aggregate"],
                   list(rmse_overall) + [rmse_agg_overall],
                   color=[colors[i % 10] for i in range(n_exps)] + ["k"],
                   alpha=0.85)
    ax2.set_ylabel("RMSE (deg)")
    ax2.set_title("Overall RMSE per experiment")
    for bar, val in zip(bars, list(rmse_overall) + [rmse_agg_overall]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline sim-vs-real RMSE")
    parser.add_argument("--logs-dir",    default="logs")
    parser.add_argument("--max-steps",   type=int, default=None,
                        help="cap trajectory length (None = full)")
    parser.add_argument("--plot-dir",    default="cma_es/plots",
                        help="base directory for plots (default: cma_es/plots)")
    parser.add_argument("--run-name",    default=None,
                        help="subdirectory name under plot-dir (e.g. baseline_v1). "
                             "Also used as the log file name. Defaults to timestamp.")
    parser.add_argument("--xml",         default=None,
                        help="XML filename inside assets/kinova_gen3/xmls/ "
                             "(default: gen3_gripper_torque.xml). "
                             "E.g. --xml tuned_gen3_gripper_torque.xml")
    args = parser.parse_args()

    # resolve XML path
    global _TORQUE_XML
    if args.xml is not None:
        _TORQUE_XML = _ASSETS_DIR / "xmls" / args.xml
        if not _TORQUE_XML.exists():
            raise FileNotFoundError(f"XML not found: {_TORQUE_XML}")
        run_cmaes._TORQUE_XML = _TORQUE_XML

    logs_dir = Path(args.logs_dir)
    exp_dirs = sorted([d for d in logs_dir.iterdir()
                       if d.is_dir() and (d / "real.npz").exists()])
    if not exp_dirs:
        raise RuntimeError(f"No experiments found in {logs_dir}")

    run_name = args.run_name or time.strftime("run_%Y%m%d_%H%M%S")
    plot_dir = Path(args.plot_dir) / run_name
    plot_dir.mkdir(parents=True, exist_ok=True)

    log_path = plot_dir / "rmse_log.txt"
    _log_lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        _log_lines.append(msg)

    log(f"Run: {run_name}  |  XML: {_TORQUE_XML.name}  |  {len(exp_dirs)} experiments  |  plots → {plot_dir}\n")

    # build model once
    spec = mujoco.MjSpec.from_file(str(_TORQUE_XML))
    spec.assets = get_assets()
    model_cpu = spec.compile()
    arm_dof_ids  = [mujoco.mj_name2id(model_cpu, mujoco.mjtObj.mjOBJ_JOINT,    n) for n in ARM_JOINT_NAMES]
    arm_ctrl_ids = [mujoco.mj_name2id(model_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES]

    all_sim_q       = []
    all_real_q      = []
    exp_names       = []
    rmse_joints_all = []
    rmse_overall_all = []

    for d in exp_dirs:
        ed = load_and_resample(d / "real.npz")
        if args.max_steps and len(ed["t"]) > args.max_steps:
            for k in ("t", "q", "tgt_pos", "tgt_quat"):
                ed[k] = ed[k][:args.max_steps]
        T = len(ed["t"])

        log(f"Running {d.name}  ({T} steps / {T*PHYSICS_DT:.1f}s)...")
        t0 = time.time()
        sim_q, real_q = replay_experiment(
            ed, model_cpu, arm_dof_ids, arm_ctrl_ids
        )
        log(f"  done in {time.time()-t0:.1f}s")

        rmse_per_joint = np.degrees(np.sqrt(np.mean((sim_q - real_q)**2, axis=0)))
        rmse_overall   = np.degrees(np.sqrt(np.mean((sim_q - real_q)**2)))

        log(f"  per-joint RMSE (deg): " +
            "  ".join(f"j{j+1}={rmse_per_joint[j]:.3f}" for j in range(N_ARM_JOINTS)))
        log(f"  overall RMSE: {rmse_overall:.4f} deg")

        # per-experiment plot
        t_sec = np.arange(T) * PHYSICS_DT
        plot_path = plot_dir / f"baseline_{d.name}.png"
        plot_experiment(
            exp_name = d.name,
            t        = t_sec,
            sim_q    = sim_q,
            real_q   = real_q,
            out_path = plot_path,
        )
        log(f"  saved → {plot_path}")
        log()

        all_sim_q.append(sim_q)
        all_real_q.append(real_q)
        exp_names.append(d.name)
        rmse_joints_all.append(rmse_per_joint)
        rmse_overall_all.append(rmse_overall)

    # aggregate
    all_sim  = np.concatenate(all_sim_q,  axis=0)
    all_real = np.concatenate(all_real_q, axis=0)
    rmse_agg_joints  = np.degrees(np.sqrt(np.mean((all_sim - all_real)**2, axis=0)))
    rmse_agg_overall = np.degrees(np.sqrt(np.mean((all_sim - all_real)**2)))

    log("=" * 60)
    log("Aggregate across all experiments:")
    log("  per-joint RMSE (deg): " +
        "  ".join(f"j{j+1}={rmse_agg_joints[j]:.3f}" for j in range(N_ARM_JOINTS)))
    log(f"  overall RMSE: {rmse_agg_overall:.4f} deg")

    # aggregate bar chart
    agg_path = plot_dir / "baseline_aggregate.png"
    plot_aggregate(
        exp_names        = exp_names,
        rmse_joints      = np.array(rmse_joints_all),
        rmse_overall     = np.array(rmse_overall_all),
        rmse_agg_joints  = rmse_agg_joints,
        rmse_agg_overall = rmse_agg_overall,
        out_path         = agg_path,
    )
    log(f"  saved → {agg_path}")

    # write log file
    log_path.write_text("\n".join(_log_lines) + "\n")
    print(f"\nLog saved → {log_path}")


if __name__ == "__main__":
    main()

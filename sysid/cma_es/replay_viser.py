"""Viser replay of baseline sim-vs-real experiments.

Shows sim (orange) and real (blue) robots overlaid in the same scene.
Side panel has native uPlot charts for joint positions and errors —
no matplotlib rendering, pure numerical data streamed to browser.

Run (from sysid/ directory):
    python cma_es/replay_viser.py
    python cma_es/replay_viser.py --exp exp2
    python cma_es/replay_viser.py --exp exp1 --speed 4.0 --max-steps 5000
"""

from __future__ import annotations

import argparse
import sys
import time
import threading
from pathlib import Path

import mujoco
import numpy as np
import viser
import viser.uplot as uplot

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))

from run_cmaes import (
    ARM_JOINT_NAMES,
    N_ARM_JOINTS,
    PHYSICS_DT,
    _TORQUE_XML,
    get_assets,
    kinova_deg_to_rad,
    load_and_resample,
    HOME_DEG,
)
from osc_pinocchio import _PinocchioArm, _compute_osc_single

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))
from viewer.scene import ViserMujocoScene


# ── FK helper ─────────────────────────────────────────────────────────────────

def set_robot_q(
    model: mujoco.MjModel,
    data:  mujoco.MjData,
    arm_dof_ids: list[int],
    q:     np.ndarray,
) -> None:
    for j, dof in enumerate(arm_dof_ids):
        data.qpos[dof] = float(q[j])
    mujoco.mj_kinematics(model, data)


# ── uPlot helpers ─────────────────────────────────────────────────────────────

# 7 distinct colours for joints
_JOINT_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf",
]

def _make_series(label: str, color: str, dash: bool = False) -> uplot.Series:
    s: uplot.Series = {"label": label, "stroke": color, "width": 1.5}
    if dash:
        s["dash"] = [4, 4]
    return s


def build_position_chart(
    server: viser.ViserServer,
    t:      np.ndarray,   # (T,)
    sim_q:  np.ndarray,   # (T, 7) deg
    real_q: np.ndarray,   # (T, 7) deg
    title:  str,
) -> object:
    """Create a uPlot faceted chart: 7 panels, each real + sim overlay."""
    # data layout: [t, real_j1, sim_j1, real_j2, sim_j2, ..., real_j7, sim_j7]
    data = (t.astype(np.float64),)
    series: list[uplot.Series] = [{"label": "t"}]
    for j in range(7):
        data  += (real_q[:, j].astype(np.float64), sim_q[:, j].astype(np.float64))
        series += [
            _make_series(f"j{j+1} real", _JOINT_COLORS[j]),
            _make_series(f"j{j+1} sim",  _JOINT_COLORS[j], dash=True),
        ]

    return server.gui.add_uplot(
        data   = data,
        series = tuple(series),
        title  = title,
        axes   = (
            {"label": "time (s)"},
            {"label": "position (deg)"},
        ),
        aspect = 3.0,
    )


def build_error_chart(
    server: viser.ViserServer,
    t:      np.ndarray,   # (T,)
    err_q:  np.ndarray,   # (T, 7) deg  (sim - real)
    title:  str,
) -> object:
    """Create a uPlot chart: 7 error series on one panel."""
    data = (t.astype(np.float64),)
    series: list[uplot.Series] = [{"label": "t"}]
    for j in range(7):
        data   += (err_q[:, j].astype(np.float64),)
        rmse    = float(np.sqrt(np.mean(err_q[:, j] ** 2)))
        series += [_make_series(f"j{j+1} RMSE={rmse:.2f}°", _JOINT_COLORS[j])]

    return server.gui.add_uplot(
        data   = data,
        series = tuple(series),
        title  = title,
        axes   = (
            {"label": "time (s)"},
            {"label": "error (deg)"},
        ),
        aspect = 3.0,
    )


# ── Main replay ────────────────────────────────────────────────────────────────

def run_replay(
    ed:           dict,
    model:        mujoco.MjModel,
    arm_dof_ids:  list[int],
    arm_ctrl_ids: list[int],
    exp_name:     str,
    speed:        float,
    server:       viser.ViserServer,
) -> None:
    T           = len(ed["t"])
    posture_rad = kinova_deg_to_rad(HOME_DEG)
    t_sec       = np.arange(T, dtype=np.float64) * PHYSICS_DT

    # ── Simulate ──────────────────────────────────────────────────────────────
    print(f"  Simulating {exp_name} ({T} steps)...", flush=True)
    arm  = _PinocchioArm()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    for j, dof in enumerate(arm_dof_ids):
        data.qpos[dof] = float(ed["q0"][j])
    mujoco.mj_forward(model, data)

    sim_q = np.zeros((T, N_ARM_JOINTS))
    for step in range(T):
        q_np  = data.qpos[arm_dof_ids].copy()
        dq_np = data.qvel[arm_dof_ids].copy()
        tau   = _compute_osc_single(
            arm, ed["tgt_pos"][step], ed["tgt_quat"][step],
            q_np, dq_np, posture_rad,
        )
        sim_q[step] = q_np
        for j, ctrl_id in enumerate(arm_ctrl_ids):
            data.ctrl[ctrl_id] = float(tau[j])
        mujoco.mj_step(model, data)

    real_q  = ed["q"][:T]
    sim_deg  = np.degrees(sim_q)
    real_deg = np.degrees(real_q)
    err_deg  = sim_deg - real_deg
    rmse_overall = float(np.sqrt(np.mean(err_deg ** 2)))
    print(f"  Done. Overall RMSE: {rmse_overall:.3f} deg", flush=True)

    # ── Scene ─────────────────────────────────────────────────────────────────
    scene     = ViserMujocoScene.create(server, model)
    sim_view  = scene.add_robot("sim",  color=(0.95, 0.55, 0.05, 0.85))
    real_view = scene.add_robot("real", color=(0.15, 0.50, 0.90, 0.55))
    scene.create_visualization_gui()

    data_sim  = mujoco.MjData(model)
    data_real = mujoco.MjData(model)

    # ── Playback controls ─────────────────────────────────────────────────────
    with server.gui.add_folder("Replay"):
        gui_step  = server.gui.add_slider("Step", min=0, max=T-1, step=1, initial_value=0)
        gui_time  = server.gui.add_text("Time", initial_value="0.00 s")
        gui_play  = server.gui.add_button("Play / Pause")
        gui_speed = server.gui.add_slider("Speed", min=0.1, max=20.0, step=0.1, initial_value=speed)

    # ── Charts (full trajectory data, browser handles pan/zoom) ───────────────
    with server.gui.add_folder("Joint positions (deg)", expand_by_default=True):
        chart_pos = build_position_chart(
            server, t_sec, sim_deg, real_deg,
            title=f"{exp_name} — real (solid) vs sim (dashed)",
        )

    with server.gui.add_folder("Sim − real error (deg)", expand_by_default=True):
        chart_err = build_error_chart(
            server, t_sec, err_deg,
            title=f"{exp_name} — overall RMSE {rmse_overall:.3f}°",
        )

    # ── Playback loop ─────────────────────────────────────────────────────────
    playing = threading.Event()
    playing.set()

    @gui_play.on_click
    def _(_) -> None:
        if playing.is_set():
            playing.clear()
        else:
            playing.set()

    def update_frame(step: int) -> None:
        set_robot_q(model, data_sim,  arm_dof_ids, sim_q[step])
        sim_view.update(data_sim)
        set_robot_q(model, data_real, arm_dof_ids, real_q[step])
        real_view.update(data_real)
        gui_time.value = f"{t_sec[step]:.2f} s / {t_sec[-1]:.1f} s"

    @gui_step.on_update
    def _(event) -> None:
        update_frame(event.target.value)

    update_frame(0)

    step = 0
    while True:
        if playing.is_set():
            step = (step + 1) % T
            gui_step.value = step
            update_frame(step)
            time.sleep(PHYSICS_DT / gui_speed.value)
        else:
            time.sleep(0.05)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir",  default="logs")
    parser.add_argument("--exp",       default=None,
                        help="experiment name to replay (default: first found)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--speed",     type=float, default=1.0)
    parser.add_argument("--port",      type=int, default=8080)
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    exp_dirs = sorted([d for d in logs_dir.iterdir()
                       if d.is_dir() and (d / "real.npz").exists()])
    if not exp_dirs:
        raise RuntimeError(f"No experiments in {logs_dir}")

    if args.exp:
        matches = [d for d in exp_dirs if d.name == args.exp]
        if not matches:
            raise RuntimeError(f"Experiment '{args.exp}' not found")
        exp_dir = matches[0]
    else:
        exp_dir = exp_dirs[0]

    ed = load_and_resample(exp_dir / "real.npz")
    if args.max_steps and len(ed["t"]) > args.max_steps:
        for k in ("t", "q", "tgt_pos", "tgt_quat"):
            ed[k] = ed[k][:args.max_steps]

    spec = mujoco.MjSpec.from_file(str(_TORQUE_XML))
    spec.assets = get_assets()
    model = spec.compile()
    arm_dof_ids  = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,    n) for n in ARM_JOINT_NAMES]
    arm_ctrl_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES]

    server = viser.ViserServer(port=args.port)
    print(f"Viser at http://localhost:{args.port}  —  replaying {exp_dir.name}")

    run_replay(ed, model, arm_dof_ids, arm_ctrl_ids, exp_dir.name, args.speed, server)


if __name__ == "__main__":
    main()

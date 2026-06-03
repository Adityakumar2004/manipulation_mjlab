"""Viser replay of baseline sim-vs-real experiments.

Shows sim (orange) and real (blue) robots overlaid in the same scene.
Side panel has an experiment selector — switching exp tears down the old
robot views and charts and rebuilds live. Charts grow in real-time with
the playback using native uPlot (no matplotlib).

Run (from sysid/ directory):
    python cma_es/replay_viser.py
    python cma_es/replay_viser.py --speed 4.0
    python cma_es/replay_viser.py --max-steps 5000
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
    HOME_DEG,
    load_and_resample,
    build_base_model,
)

def get_assets():
    assets_dir = _ASSETS_DIR / "xmls" / "assets"
    return {f.name: f.read_bytes() for f in assets_dir.iterdir() if f.is_file()}

def kinova_deg_to_rad(deg):
    s = deg.copy()
    s[s > 180.0] -= 360.0
    return np.deg2rad(s)
_SYSID_DIR  = Path(__file__).parent.parent
_ASSETS_DIR = _SYSID_DIR.parent / "src/kinova_tasks/assets/kinova_gen3"
_TORQUE_XML = _ASSETS_DIR / "xmls" / "tuned_gen3_gripper_torque.xml"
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

_JOINT_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf",
]
_EMPTY = np.zeros(1, dtype=np.float64)


def _make_series(label: str, color: str, dash: bool = False) -> uplot.Series:
    s: uplot.Series = {"label": label, "stroke": color, "width": 1.5}
    if dash:
        s["dash"] = [4, 4]
    return s


def build_joint_charts(server: viser.ViserServer) -> list[viser.GuiUplotHandle]:
    handles = []
    for j in range(7):
        c = _JOINT_COLORS[j]
        handles.append(server.gui.add_uplot(
            data   = (_EMPTY, _EMPTY, _EMPTY),
            series = (
                {"label": "t"},
                _make_series("real", c),
                _make_series("sim",  c, dash=True),
            ),
            title  = f"j{j+1}  (deg)",
            axes   = ({"label": "time (s)"}, {"label": "deg"}),
            aspect = 2.5,
        ))
    return handles


def build_error_charts(server: viser.ViserServer, rmse_per_joint: np.ndarray) -> list[viser.GuiUplotHandle]:
    handles = []
    for j in range(7):
        c = _JOINT_COLORS[j]
        handles.append(server.gui.add_uplot(
            data   = (_EMPTY, _EMPTY),
            series = ({"label": "t"}, _make_series(f"RMSE={rmse_per_joint[j]:.2f}°", c)),
            title  = f"j{j+1} error  (deg)",
            axes   = ({"label": "time (s)"}, {"label": "deg"}),
            aspect = 2.5,
        ))
    return handles


def update_charts(
    charts_pos: list[viser.GuiUplotHandle],
    charts_err: list[viser.GuiUplotHandle],
    t:          np.ndarray,
    sim_deg:    np.ndarray,
    real_deg:   np.ndarray,
    err_deg:    np.ndarray,
    step:       int,
) -> None:
    s   = step + 1
    t_s = t[:s]
    for j in range(7):
        charts_pos[j].data = (t_s, real_deg[:s, j], sim_deg[:s, j])
        charts_err[j].data = (t_s, err_deg[:s, j])


# ── Simulate one experiment ────────────────────────────────────────────────────

def simulate(
    ed:           dict,
    model:        mujoco.MjModel,
    arm_dof_ids:  list[int],
    arm_ctrl_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Run closed-loop OSC replay. Returns (sim_q, real_q) in radians, shape (T,7)."""
    T           = len(ed["t"])
    posture_rad = kinova_deg_to_rad(HOME_DEG)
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

    return sim_q, ed["q"][:T]


# ── Viewer state (mutable, swapped on exp change) ─────────────────────────────

class _ViewerState:
    """All per-experiment viser handles. Call .teardown() before rebuilding."""

    def __init__(
        self,
        server:      viser.ViserServer,
        model:       mujoco.MjModel,
        arm_dof_ids: list[int],
        sim_q:       np.ndarray,
        real_q:      np.ndarray,
        exp_name:    str,
    ) -> None:
        self.server      = server
        self.model       = model
        self.arm_dof_ids = arm_dof_ids
        self.sim_q       = sim_q
        self.real_q      = real_q
        self.exp_name    = exp_name

        T = len(sim_q)
        self.t_sec    = np.arange(T, dtype=np.float64) * PHYSICS_DT
        self.sim_deg  = np.degrees(sim_q)
        self.real_deg = np.degrees(real_q)
        self.err_deg  = self.sim_deg - self.real_deg
        self.rmse_per_joint = np.sqrt(np.mean(self.err_deg**2, axis=0))
        self.rmse_overall   = float(np.sqrt(np.mean(self.err_deg**2)))

        self.data_sim  = mujoco.MjData(model)
        self.data_real = mujoco.MjData(model)

        # 3-D robot views
        self.scene     = ViserMujocoScene.create(server, model)
        self.sim_view  = self.scene.add_robot("sim",  color=(0.95, 0.55, 0.05, 0.85))
        self.real_view = self.scene.add_robot("real", color=(0.15, 0.50, 0.90, 0.55))
        self.scene.create_visualization_gui()

        # Playback controls
        with server.gui.add_folder("Replay") as self._replay_folder:
            self.gui_step  = server.gui.add_slider("Step", min=0, max=T-1, step=1, initial_value=0)
            self.gui_play  = server.gui.add_button("Play / Pause")
            self.gui_speed = server.gui.add_slider("Speed", min=0.1, max=20.0, step=0.1, initial_value=1.0)
            self.gui_time  = server.gui.add_text("Time", initial_value="0.00 s")
            self.gui_rt    = server.gui.add_text("RT", initial_value="—")
            self.gui_info  = server.gui.add_markdown(
                f"**{exp_name}** — {T} steps / {T*PHYSICS_DT:.1f}s\n\n"
                f"Overall RMSE: **{self.rmse_overall:.3f}°**"
            )

        # Charts
        with server.gui.add_folder("Joint positions (deg)", expand_by_default=True) as self._pos_folder:
            self.charts_pos = build_joint_charts(server)

        with server.gui.add_folder(
            f"Sim − real error  (RMSE {self.rmse_overall:.3f}°)", expand_by_default=True
        ) as self._err_folder:
            self.charts_err = build_error_charts(server, self.rmse_per_joint)

        # Shared step — written by slider callback, read by loop
        self._step = 0
        self._playing = threading.Event()
        self._playing.set()
        self._stop    = threading.Event()

        @self.gui_play.on_click
        def _(_) -> None:
            if self._playing.is_set():
                self._playing.clear()
            else:
                self._playing.set()

        @self.gui_step.on_update
        def _(event) -> None:
            self._step = event.target.value
            self._update_frame(self._step)

        self._update_frame(0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _update_frame(self, step: int) -> None:
        set_robot_q(self.model, self.data_sim,  self.arm_dof_ids, self.sim_q[step])
        self.sim_view.update(self.data_sim)
        set_robot_q(self.model, self.data_real, self.arm_dof_ids, self.real_q[step])
        self.real_view.update(self.data_real)
        update_charts(
            self.charts_pos, self.charts_err,
            self.t_sec, self.sim_deg, self.real_deg, self.err_deg, step,
        )

    def _loop(self) -> None:
        T        = len(self.sim_q)
        alpha    = 0.05          # EMA smoothing for RTF
        rtf_ema  = self.gui_speed.value
        while not self._stop.is_set():
            if self._playing.is_set():
                t0 = time.perf_counter()
                self._step = (self._step + 1) % T
                self.gui_step.value = self._step
                self._update_frame(self._step)
                target_dt = PHYSICS_DT / self.gui_speed.value
                elapsed   = time.perf_counter() - t0
                sleep_dt  = max(0.0, target_dt - elapsed)
                time.sleep(sleep_dt)
                actual_dt = time.perf_counter() - t0
                actual_rtf = PHYSICS_DT / actual_dt if actual_dt > 0 else 0.0
                rtf_ema = (1 - alpha) * rtf_ema + alpha * actual_rtf
                self.gui_time.value = f"{self.t_sec[self._step]:.2f} s / {self.t_sec[-1]:.1f} s"
                self.gui_rt.value   = f"{rtf_ema:.2f}x  (target {self.gui_speed.value:.1f}x)"
            else:
                time.sleep(0.05)

    def teardown(self) -> None:
        """Stop playback thread and remove all viser handles."""
        self._stop.set()
        self._playing.set()   # unblock thread so it can exit
        self._thread.join(timeout=1.0)

        for h in self.charts_pos + self.charts_err:
            h.remove()
        self.gui_step.remove()
        self.gui_play.remove()
        self.gui_speed.remove()
        self.gui_time.remove()
        self.gui_rt.remove()
        self.gui_info.remove()

        for view in [self.sim_view, self.real_view]:
            for h in view._handles.values():
                h.remove()
            for h in view._site_handles.values():
                h.remove()


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir",  default="logs")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--port",      type=int, default=8080)
    parser.add_argument("--speed",     type=float, default=1.0)
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    exp_dirs = sorted([d for d in logs_dir.iterdir()
                       if d.is_dir() and (d / "real.npz").exists()])
    if not exp_dirs:
        raise RuntimeError(f"No experiments in {logs_dir}")

    exp_names = [d.name for d in exp_dirs]

    spec = mujoco.MjSpec.from_file(str(_TORQUE_XML))
    spec.assets = get_assets()
    model = spec.compile()
    arm_dof_ids  = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,    n) for n in ARM_JOINT_NAMES]
    arm_ctrl_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES]

    server = viser.ViserServer(port=args.port)
    print(f"Viser at http://localhost:{args.port}")

    # ── Exp selector (always visible) ─────────────────────────────────────────
    with server.gui.add_folder("Experiment", expand_by_default=True):
        gui_exp    = server.gui.add_dropdown("Select", options=exp_names, initial_value=exp_names[0])
        gui_load   = server.gui.add_button("Load")
        gui_status = server.gui.add_markdown("_Click Load to start._")

    # ── Cache: name → (sim_q, real_q) so re-selecting is instant ──────────────
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    current_state: list[_ViewerState | None] = [None]   # mutable container

    def load_exp(exp_name: str) -> None:
        gui_status.content = f"⏳ Simulating **{exp_name}**…"

        # tear down previous
        if current_state[0] is not None:
            current_state[0].teardown()
            current_state[0] = None

        if exp_name not in cache:
            exp_dir = next(d for d in exp_dirs if d.name == exp_name)
            ed = load_and_resample(exp_dir / "real.npz")
            if args.max_steps and len(ed["t"]) > args.max_steps:
                for k in ("t", "q", "tgt_pos", "tgt_quat"):
                    ed[k] = ed[k][:args.max_steps]
            print(f"Simulating {exp_name} ({len(ed['t'])} steps)...", flush=True)
            sim_q, real_q = simulate(ed, model, arm_dof_ids, arm_ctrl_ids)
            cache[exp_name] = (sim_q, real_q)
            print(f"Done.", flush=True)

        sim_q, real_q = cache[exp_name]
        state = _ViewerState(server, model, arm_dof_ids, sim_q, real_q, exp_name)
        state.gui_speed.value = args.speed
        current_state[0] = state
        gui_status.content = (
            f"▶ **{exp_name}**  —  "
            f"RMSE {state.rmse_overall:.3f}°  |  "
            f"{len(sim_q)} steps / {len(sim_q)*PHYSICS_DT:.1f}s"
        )

    @gui_load.on_click
    def _(_) -> None:
        threading.Thread(target=load_exp, args=(gui_exp.value,), daemon=True).start()

    # auto-load first exp
    threading.Thread(target=load_exp, args=(exp_names[0],), daemon=True).start()

    # keep main thread alive
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

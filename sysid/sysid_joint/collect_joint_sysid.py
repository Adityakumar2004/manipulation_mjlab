"""Joint-space sysid data collection — direct torque injection per joint.

Sends known joint-space torques (chirp or constant step) to one joint at a
time while all other joints are held at home via a stiff PD controller.
Logs q, dq, tau at 500 Hz for CMA-ES identification of frictionloss,
armature, and damping.

Excitation modes
----------------
  chirp    — linearly frequency-swept sinusoidal torque  (f_min → f_max Hz)
  constant — fixed torque step (positive then negative half-periods)

Architecture
------------
  - Real process  : 500 Hz loop — reads hw state, injects torques, logs
  - Sim thread    : 500 Hz loop — mirrors excitation in MuJoCo
  - Viz thread    : 30 Hz viser visualisation
  - Logger proc   : async disk writer (same logger.py as original sysid)
  - Main thread   : viser GUI — start/stop excitation per joint

Output (per experiment run)
---------------------------
  logs/<exp_name>/real.npz  — keys: t, q, dq, tau
  logs/<exp_name>/sim.npz   — same keys, from MuJoCo replay

Run
---
    cd sysid/
    python sysid_joint/collect_joint_sysid.py --ip 192.168.1.10
    python sysid_joint/collect_joint_sysid.py --sim-only        # no hardware
"""

from __future__ import annotations

import argparse
import ctypes
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import viser

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))

from hardware import KinovaHardware
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions.actions import JointEffortActionCfg
from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg
from viewer.scene import ViserMujocoScene

sys.path.insert(0, str(Path(__file__).parent.parent))
from logger import SysidBuffer, logger_process_fn

sys.path.insert(0, str(Path(__file__).parent))
from joint_signals import JointChirp, JointConstant

# ── Asset paths ───────────────────────────────────────────────────────────────
_ASSETS_DIR = Path(__file__).parent.parent.parent / "src/kinova_tasks/assets/kinova_gen3"
_TORQUE_XML  = _ASSETS_DIR / "xmls" / "tuned_gen3_gripper_torque.xml"
_MESH_DIR    = _ASSETS_DIR / "xmls" / "assets"

ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
N_JOINTS        = 7

# ── Timing ────────────────────────────────────────────────────────────────────
PHYSICS_DT = 0.002   # 500 Hz
CTRL_HZ    = 500
CTRL_DT    = 1.0 / CTRL_HZ
VIZ_HZ     = 30

# ── Joint limits and defaults ─────────────────────────────────────────────────
HOME_DEG = np.array([0.0, 30.0, 0.0, 90.0, 0.0, 60.0, -90.0])
HOME_RAD = np.deg2rad(HOME_DEG)

# Per-joint torque limits (Nm) — conservative for sysid
MAX_TAU = np.array([39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0])

# Hardware zero-offset corrections (Nm) — subtracted before feeding CMA-ES
TAU_OFFSETS = np.array([0.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.0])

# PD hold gains for non-excited joints
PD_KP = np.array([200., 200., 200., 200., 50., 50., 50.])
PD_KD = np.array([ 10.,  10.,  10.,  10.,  5.,  5.,  5.])

# Default chirp parameters (can be overridden from GUI)
DEFAULT_CHIRP_AMP   = np.array([3.0, 3.0, 3.0, 3.0, 1.5, 1.5, 1.5])   # Nm peak
DEFAULT_CHIRP_FMIN  = 0.1   # Hz
DEFAULT_CHIRP_FMAX  = 5.0   # Hz
DEFAULT_CHIRP_DUR   = 15.0  # seconds
DEFAULT_CHIRP_RAMP  = 1.5   # seconds taper

DEFAULT_CONST_AMP   = np.array([2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0])   # Nm
DEFAULT_CONST_DUR   = 10.0  # seconds (5 s positive, 5 s negative)

SETTLE_TIME = 2.0   # seconds before excitation starts
LOG_CHUNK   = 50    # rows per queue push



# ── Shared-memory helpers ─────────────────────────────────────────────────────

def _np(shm: mp.Array) -> np.ndarray:
    return np.frombuffer(shm.get_obj(), dtype=np.float64)


def _kinova_deg_to_rad(deg: np.ndarray) -> np.ndarray:
    s = deg.copy()
    s[s > 180.0] -= 360.0
    return np.deg2rad(s)


def get_assets() -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in _MESH_DIR.iterdir() if f.is_file()}



# ── PD hold controller ────────────────────────────────────────────────────────

def pd_hold(q: np.ndarray, dq: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    return PD_KP * (q_des - q) - PD_KD * dq


# ── Real-hardware process ─────────────────────────────────────────────────────

def real_process_fn(
    ip: str,
    shm_q_real,          # (7,)  current joint pos shared to sim
    shm_real_hz,         # (1,)  loop rate monitor
    shm_mode,            # (1,)  0=hold, 1=chirp, 2=constant
    shm_active_joint,    # (1,)  which joint (0-indexed) to excite
    shm_chirp_amp,       # (1,)
    shm_chirp_fmin,      # (1,)
    shm_chirp_fmax,      # (1,)
    shm_chirp_dur,       # (1,)
    shm_const_amp,       # (1,)
    shm_const_dur,       # (1,)
    shm_exp_path,        # ctypes char array
    shm_hw_state,        # (1,)  1 = torque mode active
    stop_event: mp.Event,
    log_queue: mp.Queue,
):
    buf = SysidBuffer(chunk_size=LOG_CHUNK)
    hw  = KinovaHardware(ip)

    try:
        print("[real] Connecting …")
        hw.connect()
        hw.clear_faults()
        if not hw.wait_until_ready():
            print("[real] robot not ready — aborting")
            return

        hw.set_servoing_mode(low_level=False)
        print("[real] Going to home …")
        hw.go_to_joints(HOME_DEG)
        time.sleep(1.0)
        hw.set_servoing_mode(low_level=True)
        time.sleep(0.5)
        hw.set_torque_mode(True)

        state   = hw.read_state()
        pos_deg = state.positions_deg.copy()
        vel_deg = state.velocities_deg.copy()

        # Settle at home with pure PD
        print(f"[real] Settling for {SETTLE_TIME}s …")
        t_settle = time.time()
        while time.time() - t_settle < SETTLE_TIME:
            t0  = time.time()
            q   = _kinova_deg_to_rad(pos_deg)
            dq  = np.deg2rad(vel_deg)
            tau = pd_hold(q, dq, HOME_RAD) + TAU_OFFSETS
            tau = np.clip(tau, -MAX_TAU, MAX_TAU)
            state   = hw.send_torques(tau, pos_deg)
            pos_deg = state.positions_deg.copy()
            vel_deg = state.velocities_deg.copy()
            dt = time.time() - t0
            if dt < CTRL_DT:
                time.sleep(CTRL_DT - dt)

        _np(shm_hw_state)[0] = 1.0
        print("[real] Ready — waiting for excitation command …")

        # ── Main control loop ──────────────────────────────────────────────
        iters         = 0
        t_rate        = time.time()
        excite_active = False
        t_exc_start   = 0.0
        exc_joint     = 0
        exc_mode      = 0    # 1=chirp, 2=constant

        while not stop_event.is_set():
            t0 = time.time()

            q   = _kinova_deg_to_rad(pos_deg)
            dq  = np.deg2rad(vel_deg)
            _np(shm_q_real)[:] = q

            mode       = int(_np(shm_mode)[0])
            exc_joint  = int(_np(shm_active_joint)[0])

            # ── Excitation start ──────────────────────────────────────────
            if mode != 0 and not excite_active:
                exc_mode = mode
                print(f"[real] starting excitation  joint={exc_joint+1}  "
                      f"mode={'chirp' if mode==1 else 'constant'} — "
                      f"settling {SETTLE_TIME}s …")

                # Pre-excitation settle at home
                t_hold = time.perf_counter()
                while time.perf_counter() - t_hold < SETTLE_TIME:
                    t_i = time.time()
                    q_h   = _kinova_deg_to_rad(pos_deg)
                    dq_h  = np.deg2rad(vel_deg)
                    tau_h = pd_hold(q_h, dq_h, HOME_RAD) + TAU_OFFSETS
                    tau_h = np.clip(tau_h, -MAX_TAU, MAX_TAU)
                    state   = hw.send_torques(tau_h, pos_deg)
                    pos_deg = state.positions_deg.copy()
                    vel_deg = state.velocities_deg.copy()
                    dt = time.time() - t_i
                    if dt < CTRL_DT:
                        time.sleep(CTRL_DT - dt)

                # Snap q0 after settle
                q0 = _kinova_deg_to_rad(pos_deg)

                # Build signal object from current shared params
                if exc_mode == 1:
                    signal = JointChirp(
                        amp=float(_np(shm_chirp_amp)[0]),
                        f_min=float(_np(shm_chirp_fmin)[0]),
                        f_max=float(_np(shm_chirp_fmax)[0]),
                        duration=float(_np(shm_chirp_dur)[0]),
                        ramp=DEFAULT_CHIRP_RAMP,
                    )
                else:
                    signal = JointConstant(
                        amp=float(_np(shm_const_amp)[0]),
                        duration=float(_np(shm_const_dur)[0]),
                    )

                excite_active = True
                t_exc_start   = time.perf_counter()

                # Tell logger to open a new file
                exp_path_str = shm_exp_path.value.decode().rstrip("\x00")
                meta = dict(
                    mode="chirp" if exc_mode == 1 else "constant",
                    active_joint=exc_joint,
                    chirp_amp=float(_np(shm_chirp_amp)[0]),
                    chirp_fmin=float(_np(shm_chirp_fmin)[0]),
                    chirp_fmax=float(_np(shm_chirp_fmax)[0]),
                    chirp_dur=float(_np(shm_chirp_dur)[0]),
                    const_amp=float(_np(shm_const_amp)[0]),
                    const_dur=float(_np(shm_const_dur)[0]),
                    ctrl_hz=CTRL_HZ,
                )
                log_queue.put_nowait({"new_file": exp_path_str, "metadata": meta})
                print(f"[real] excitation started  q0 (deg): {np.rad2deg(q0).round(1)}")

                # Re-read state after hold loop
                q   = _kinova_deg_to_rad(pos_deg)
                dq  = np.deg2rad(vel_deg)

            # ── Excitation stop ───────────────────────────────────────────
            if mode == 0 and excite_active:
                excite_active = False
                chunk = buf.flush_remaining()
                if chunk is not None:
                    log_queue.put_nowait(chunk)
                log_queue.put_nowait({"flush": True})
                print("[real] excitation stopped — file saved")

            # ── Compute torques ───────────────────────────────────────────
            tau = pd_hold(q, dq, HOME_RAD)   # baseline PD on all joints

            if excite_active:
                t_exc   = time.perf_counter() - t_exc_start
                exc_tau = signal.torque(t_exc)
                tau[exc_joint] += exc_tau

                if signal.done(t_exc):
                    _np(shm_mode)[0] = 0.0   # signal GUI
                    excite_active = False
                    chunk = buf.flush_remaining()
                    if chunk is not None:
                        log_queue.put_nowait(chunk)
                    log_queue.put_nowait({"flush": True})
                    print("[real] excitation done — file saved")

            tau += TAU_OFFSETS
            tau  = np.clip(tau, -MAX_TAU, MAX_TAU)

            state   = hw.send_torques(tau, pos_deg)
            pos_deg = state.positions_deg.copy()
            vel_deg = state.velocities_deg.copy()

            # ── Log (tau stored without hardware offset so CMA-ES gets clean signal)
            if excite_active:
                buf.append(
                    t=time.perf_counter(),
                    q=q, dq=dq,
                    tau=tau - TAU_OFFSETS,
                    ee_pos=np.zeros(3),
                    tgt_pos=np.zeros(3),
                    tgt_quat=np.array([0., 0., 0., 1.]),
                )
                chunk = buf.maybe_flush()
                if chunk is not None:
                    log_queue.put_nowait(chunk)

            iters += 1
            dt_rate = time.time() - t_rate
            if dt_rate >= 1.0:
                _np(shm_real_hz)[0] = iters / dt_rate
                iters  = 0
                t_rate = time.time()

            dt = time.time() - t0
            if dt < CTRL_DT:
                time.sleep(CTRL_DT - dt)

    finally:
        chunk = buf.flush_remaining()
        if chunk is not None:
            log_queue.put_nowait(chunk)

        try:
            hw.set_torque_mode(False)
            time.sleep(0.5)
            hw.set_servoing_mode(low_level=False)
            time.sleep(1.0)
            hw.clear_faults()
            if hw.wait_until_ready(timeout=5.0):
                hw.go_to_joints(HOME_DEG)
        except Exception as e:
            print(f"[real] shutdown warning: {e}")
        hw.disconnect()
        print("[real] done.")


# ── Sim thread ────────────────────────────────────────────────────────────────

def sim_thread_fn(
    entity, sim, effort_action, arm_ids, device,
    shm_q_real,
    shm_mode,
    shm_active_joint,
    shm_chirp_amp, shm_chirp_fmin, shm_chirp_fmax, shm_chirp_dur,
    shm_const_amp, shm_const_dur,
    shm_exp_path,
    shm_sim_hz,
    stop_event: threading.Event,
    log_queue: mp.Queue,
    sim_only: bool = False,
):
    buf   = SysidBuffer(chunk_size=LOG_CHUNK)
    iters = 0
    t_rate = time.time()

    excite_active = False
    t_exc_start   = 0.0
    exc_joint     = 0
    exc_mode      = 0

    # Init sim to home
    q0_t = torch.from_numpy(HOME_RAD).float().to(device).unsqueeze(0)
    entity.write_joint_position_to_sim(q0_t, joint_ids=arm_ids)
    sim.forward()
    effort_action.reset()
    print("[sim] initialised to home.")

    while not stop_event.is_set():
        t0 = time.time()

        q_sim  = entity.data.joint_pos[0, arm_ids].cpu().numpy()
        dq_sim = entity.data.joint_vel[0, arm_ids].cpu().numpy()

        if not sim_only:
            # Sync joint positions from real hardware
            q_real = _np(shm_q_real).copy()
        else:
            q_real = q_sim

        mode      = int(_np(shm_mode)[0])
        exc_joint = int(_np(shm_active_joint)[0])

        if mode != 0 and not excite_active:
            exc_mode = mode

            if sim_only:
                # Settle at home
                t_hold = time.perf_counter()
                while time.perf_counter() - t_hold < SETTLE_TIME:
                    t_i  = time.time()
                    q_h  = entity.data.joint_pos[0, arm_ids].cpu().numpy()
                    dq_h = entity.data.joint_vel[0, arm_ids].cpu().numpy()
                    tau_h = pd_hold(q_h, dq_h, HOME_RAD)
                    tau_t = torch.from_numpy(tau_h).float().to(device).unsqueeze(0)
                    effort_action.process_actions(tau_t)
                    effort_action.apply_actions()
                    entity.write_data_to_sim()
                    sim.step()
                    dt = time.time() - t_i
                    if dt < CTRL_DT:
                        time.sleep(CTRL_DT - dt)

            # Build matching signal object
            if exc_mode == 1:
                signal_sim = JointChirp(
                    amp=float(_np(shm_chirp_amp)[0]),
                    f_min=float(_np(shm_chirp_fmin)[0]),
                    f_max=float(_np(shm_chirp_fmax)[0]),
                    duration=float(_np(shm_chirp_dur)[0]),
                    ramp=DEFAULT_CHIRP_RAMP,
                )
            else:
                signal_sim = JointConstant(
                    amp=float(_np(shm_const_amp)[0]),
                    duration=float(_np(shm_const_dur)[0]),
                )

            excite_active = True
            t_exc_start   = time.perf_counter()

            exp_path_str = shm_exp_path.value.decode().rstrip("\x00")
            meta = dict(
                mode="chirp" if exc_mode == 1 else "constant",
                active_joint=exc_joint,
                ctrl_hz=CTRL_HZ,
            )
            log_queue.put_nowait({"new_file": exp_path_str + "_sim", "metadata": meta})
            print(f"[sim] excitation started  joint={exc_joint+1}")

        if mode == 0 and excite_active:
            excite_active = False
            chunk = buf.flush_remaining()
            if chunk is not None:
                log_queue.put_nowait(chunk)
            log_queue.put_nowait({"flush": True})
            print("[sim] excitation done — file saved")

        # Compute sim torques (mirror real)
        tau = pd_hold(q_sim, dq_sim, HOME_RAD)

        if excite_active:
            t_exc   = time.perf_counter() - t_exc_start
            exc_tau = signal_sim.torque(t_exc)
            tau[exc_joint] += exc_tau

            if signal_sim.done(t_exc):
                _np(shm_mode)[0] = 0.0
                excite_active = False
                chunk = buf.flush_remaining()
                if chunk is not None:
                    log_queue.put_nowait(chunk)
                log_queue.put_nowait({"flush": True})
                print("[sim] excitation done — file saved")

            tau = np.clip(tau, -MAX_TAU, MAX_TAU)

            # Log
            buf.append(
                t=time.perf_counter(),
                q=q_sim, dq=dq_sim, tau=tau,
                ee_pos=np.zeros(3),
                tgt_pos=np.zeros(3),
                tgt_quat=np.array([0., 0., 0., 1.]),
            )
            chunk = buf.maybe_flush()
            if chunk is not None:
                log_queue.put_nowait(chunk)

        tau_t = torch.from_numpy(tau).float().to(device).unsqueeze(0)
        effort_action.process_actions(tau_t)
        effort_action.apply_actions()
        entity.write_data_to_sim()
        sim.step()

        iters += 1
        dt_rate = time.time() - t_rate
        if dt_rate >= 1.0:
            _np(shm_sim_hz)[0] = iters / dt_rate
            iters  = 0
            t_rate = time.time()

        dt = time.time() - t0
        if dt < CTRL_DT:
            time.sleep(CTRL_DT - dt)


# ── Viz thread ────────────────────────────────────────────────────────────────

def viz_thread_fn(scene, stop_event: threading.Event):
    VIZ_DT = 1.0 / VIZ_HZ
    while not stop_event.is_set():
        t0 = time.time()
        scene.update()
        dt = time.time() - t0
        if dt < VIZ_DT:
            time.sleep(VIZ_DT - dt)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Joint-space sysid data collection")
    parser.add_argument("--ip",         default="192.168.1.10")
    parser.add_argument("--sim-only",   action="store_true")
    parser.add_argument("--out-dir",    default="logs")
    parser.add_argument("--viser-port", type=int, default=8080)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Shared memory ──────────────────────────────────────────────────────
    shm_q_real       = mp.Array(ctypes.c_double, N_JOINTS)
    shm_real_hz      = mp.Array(ctypes.c_double, 1)
    shm_sim_hz       = mp.Array(ctypes.c_double, 1)
    shm_hw_state     = mp.Array(ctypes.c_double, 1)   # 1 = torque mode active
    shm_mode         = mp.Array(ctypes.c_double, 1)   # 0=hold,1=chirp,2=constant
    shm_active_joint = mp.Array(ctypes.c_double, 1)   # 0-indexed

    shm_chirp_amp  = mp.Array(ctypes.c_double, 1)
    shm_chirp_fmin = mp.Array(ctypes.c_double, 1)
    shm_chirp_fmax = mp.Array(ctypes.c_double, 1)
    shm_chirp_dur  = mp.Array(ctypes.c_double, 1)
    shm_const_amp  = mp.Array(ctypes.c_double, 1)
    shm_const_dur  = mp.Array(ctypes.c_double, 1)
    shm_exp_path   = mp.Array(ctypes.c_char, 512)

    # Defaults
    active_joint = 0
    _np(shm_active_joint)[0] = active_joint
    _np(shm_chirp_amp)[0]  = DEFAULT_CHIRP_AMP[active_joint]
    _np(shm_chirp_fmin)[0] = DEFAULT_CHIRP_FMIN
    _np(shm_chirp_fmax)[0] = DEFAULT_CHIRP_FMAX
    _np(shm_chirp_dur)[0]  = DEFAULT_CHIRP_DUR
    _np(shm_const_amp)[0]  = DEFAULT_CONST_AMP[active_joint]
    _np(shm_const_dur)[0]  = DEFAULT_CONST_DUR

    log_queue  = mp.Queue(maxsize=2000)
    stop_event_mp = mp.Event()
    stop_event_th = threading.Event()

    # ── Logger process ─────────────────────────────────────────────────────
    logger_proc = mp.Process(
        target=logger_process_fn,
        args=(log_queue, str(out_dir / "placeholder.npz"), {}),
        daemon=True,
    )
    logger_proc.start()

    # ── Real process ───────────────────────────────────────────────────────
    real_proc = None
    if not args.sim_only:
        real_proc = mp.Process(
            target=real_process_fn,
            args=(
                args.ip,
                shm_q_real, shm_real_hz,
                shm_mode, shm_active_joint,
                shm_chirp_amp, shm_chirp_fmin, shm_chirp_fmax, shm_chirp_dur,
                shm_const_amp, shm_const_dur,
                shm_exp_path, shm_hw_state,
                stop_event_mp, log_queue,
            ),
            daemon=True,
        )
        real_proc.start()

    # ── Sim setup ──────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sim_cfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=1,
        gravity=(0.0, 0.0, -9.81),
    )
    sim = Simulation(MujocoCfg(headless=True), sim_cfg)

    assets = get_assets()
    entity_cfg = EntityCfg(
        spawn=EntityArticulationInfoCfg(
            usd_path=str(_TORQUE_XML),
            activate_contact_sensors=False,
        ),
        actuators={
            "arm": XmlActuatorCfg(
                joint_names_expr=ARM_JOINT_NAMES,
                stiffness=0.0, damping=0.0,
            )
        },
    )
    entity = Entity(entity_cfg)
    sim.reset()

    arm_ids, _ = entity.find_joints(ARM_JOINT_NAMES)

    effort_action = JointEffortActionCfg(
        asset_name="robot", joint_names=ARM_JOINT_NAMES, scale=1.0
    ).class_type(
        JointEffortActionCfg(
            asset_name="robot", joint_names=ARM_JOINT_NAMES, scale=1.0
        ),
        {"robot": entity},
        sim,
    )
    effort_action.reset()

    scene = ViserMujocoScene(entity, port=args.viser_port)

    # ── Sim thread ─────────────────────────────────────────────────────────
    sim_thread = threading.Thread(
        target=sim_thread_fn,
        args=(
            entity, sim, effort_action, arm_ids, device,
            shm_q_real,
            shm_mode, shm_active_joint,
            shm_chirp_amp, shm_chirp_fmin, shm_chirp_fmax, shm_chirp_dur,
            shm_const_amp, shm_const_dur,
            shm_exp_path, shm_sim_hz,
            stop_event_th, log_queue, args.sim_only,
        ),
        daemon=True,
    )
    sim_thread.start()

    # ── Viz thread ─────────────────────────────────────────────────────────
    viz_thread = threading.Thread(
        target=viz_thread_fn,
        args=(scene, stop_event_th),
        daemon=True,
    )
    viz_thread.start()

    # ── Viser GUI ──────────────────────────────────────────────────────────
    server = scene.server

    with server.gui.add_folder("Joint selection"):
        gui_joint = server.gui.add_dropdown(
            "Active joint", ["joint_1","joint_2","joint_3","joint_4",
                             "joint_5","joint_6","joint_7"],
            initial_value="joint_1",
        )

    with server.gui.add_folder("Chirp parameters"):
        gui_chirp_amp  = server.gui.add_number("Amplitude (Nm)",  min=0.1, max=30.0, step=0.1,
                                                initial_value=DEFAULT_CHIRP_AMP[0])
        gui_chirp_fmin = server.gui.add_number("f_min (Hz)",       min=0.05, max=5.0, step=0.05,
                                                initial_value=DEFAULT_CHIRP_FMIN)
        gui_chirp_fmax = server.gui.add_number("f_max (Hz)",       min=0.1,  max=20.0, step=0.1,
                                                initial_value=DEFAULT_CHIRP_FMAX)
        gui_chirp_dur  = server.gui.add_number("Duration (s)",     min=5.0,  max=120.0, step=1.0,
                                                initial_value=DEFAULT_CHIRP_DUR)
        btn_chirp      = server.gui.add_button("▶ Start chirp")

    with server.gui.add_folder("Constant torque parameters"):
        gui_const_amp  = server.gui.add_number("Amplitude (Nm)",  min=0.1, max=30.0, step=0.1,
                                                initial_value=DEFAULT_CONST_AMP[0])
        gui_const_dur  = server.gui.add_number("Duration (s)",    min=2.0,  max=60.0, step=1.0,
                                                initial_value=DEFAULT_CONST_DUR)
        btn_const      = server.gui.add_button("▶ Start constant")

    with server.gui.add_folder("Control"):
        btn_stop   = server.gui.add_button("■ Stop excitation")
        gui_status = server.gui.add_text("Status", initial_value="idle")
        gui_real_hz = server.gui.add_number("Real Hz",  min=0, max=600, step=1, initial_value=0, disabled=True)
        gui_sim_hz  = server.gui.add_number("Sim Hz",   min=0, max=600, step=1, initial_value=0, disabled=True)

    exp_counter = [0]

    def _set_exp_path(mode_str: str) -> str:
        exp_counter[0] += 1
        j = int(_np(shm_active_joint)[0])
        name = f"exp{exp_counter[0]:03d}_joint{j+1}_{mode_str}"
        path = str(out_dir / name / "real.npz")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        shm_exp_path.value = path.encode().ljust(512, b"\x00")[:512]
        return name

    @gui_joint.on_update
    def _on_joint(event):
        j = int(event.target.value.split("_")[1]) - 1
        _np(shm_active_joint)[0] = j
        gui_chirp_amp.value = float(DEFAULT_CHIRP_AMP[j])
        gui_const_amp.value = float(DEFAULT_CONST_AMP[j])

    @btn_chirp.on_click
    def _start_chirp(_):
        if int(_np(shm_mode)[0]) != 0:
            return
        _np(shm_chirp_amp)[0]  = gui_chirp_amp.value
        _np(shm_chirp_fmin)[0] = gui_chirp_fmin.value
        _np(shm_chirp_fmax)[0] = gui_chirp_fmax.value
        _np(shm_chirp_dur)[0]  = gui_chirp_dur.value
        name = _set_exp_path("chirp")
        _np(shm_mode)[0] = 1.0
        gui_status.value = f"chirp active — {name}"
        print(f"[GUI] chirp started → {name}")

    @btn_const.on_click
    def _start_const(_):
        if int(_np(shm_mode)[0]) != 0:
            return
        _np(shm_const_amp)[0] = gui_const_amp.value
        _np(shm_const_dur)[0] = gui_const_dur.value
        name = _set_exp_path("constant")
        _np(shm_mode)[0] = 2.0
        gui_status.value = f"constant active — {name}"
        print(f"[GUI] constant torque started → {name}")

    @btn_stop.on_click
    def _stop(_):
        _np(shm_mode)[0] = 0.0
        gui_status.value = "idle"
        print("[GUI] excitation stopped by user")

    print(f"\nViser GUI: http://localhost:{args.viser_port}")
    print("Use the GUI to select a joint and start excitation.\n")

    try:
        while True:
            # Update status display
            gui_real_hz.value = int(_np(shm_real_hz)[0])
            gui_sim_hz.value  = int(_np(shm_sim_hz)[0])
            if int(_np(shm_mode)[0]) == 0 and "active" in gui_status.value:
                gui_status.value = "idle (done)"
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[main] shutting down …")

    finally:
        stop_event_th.set()
        stop_event_mp.set()

        sim_thread.join(timeout=3.0)
        viz_thread.join(timeout=2.0)

        if real_proc is not None:
            real_proc.join(timeout=15.0)

        log_queue.put_nowait(None)   # sentinel → logger exits
        logger_proc.join(timeout=10.0)
        print("[main] done.")


if __name__ == "__main__":
    main()

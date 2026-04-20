"""Sysid data collection — chirp excitation on sim + real hardware.

Architecture (mirrors nn_policy/sim2real_osc.py):
  - Real process  : OSC at 500 Hz, reads hardware state, sends torques,
                    pushes log chunks to logger queue
  - Main process  :
      - Sim thread   : OSC at 500 Hz, steps physics, pushes log chunks
      - Viz thread   : 30 Hz viser update
      - Logger proc  : dequeues chunks, writes to disk asynchronously
      - Main thread  : viser GUI — keyboard / chirp target switching

OSC_SUBSTEPS = 1  (no outer/inner split — single 500 Hz loop)

Startup sequence:
  1. Spawn logger process
  2. Spawn real process  (before GPU / CUDA init)
  3. Init sim (GPU)
  4. Init Pinocchio, viser
  5. Start sim + viz threads
  6. Main loop

Run:
    cd sysid/
    python collect_sysid.py --ip 192.168.1.10 --axis z --out logs/sysid_z.h5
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
import pinocchio as pin
import torch
import viser
from scipy.spatial.transform import Rotation

# ── local imports (run from sysid/ or add to path) ───────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "nn_policy"))

from hardware import KinovaHardware
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions.actions import JointEffortActionCfg
from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg
from viewer.scene import ViserMujocoScene

# Define XML paths and get_assets directly — avoids importing kinova_tasks
# package (its __init__ pulls in wandb which is broken) and kinova_constants.py
# (which imports XmlMotorActuatorCfg, a name that doesn't exist in this mjlab).
_ASSETS_DIR = (
    Path(__file__).parent.parent
    / "src/kinova_tasks/assets/kinova_gen3"
)
KINOVA_GEN3_GRIPPER_XML = _ASSETS_DIR / "xmls" / "gen3_gripper.xml"
_MESH_DIR = _ASSETS_DIR / "xmls" / "assets"


def get_assets(meshdir: str) -> dict[str, bytes]:
    """Load mesh assets from the kinova_gen3 assets directory."""
    assets: dict[str, bytes] = {}
    for f in _MESH_DIR.iterdir():
        if f.is_file():
            assets[f.name] = f.read_bytes()
    return assets

from chirp import ChirpGenerator
from logger import SysidBuffer, logger_process_fn

# ── Model path ────────────────────────────────────────────────────────────────
_TORQUE_XML      = KINOVA_GEN3_GRIPPER_XML.parent / "gen3_gripper_torque.xml"
_ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]

# ── Timing ────────────────────────────────────────────────────────────────────
PHYSICS_DT   = 0.002    # 500 Hz
OSC_HZ       = 500
OSC_DT       = 1.0 / OSC_HZ
VIZ_HZ       = 30

# ── Default OSC gains ─────────────────────────────────────────────────────────
KP_POS         =  50.0
KD_POS         =   2.0
KP_ORI         =  10.0
KD_ORI         =   2.0
POSTURE_KP     =  10.0
POSTURE_KD     =   2.0
POSTURE_WEIGHT =   0.01

MAX_JOINT_TORQUE = np.array([39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0])
TAU_OFFSETS      = np.array([0.0,  0.0, -0.5,  0.0,  0.0, 1.0, 0.0])

HOME_DEG = np.array([0.0, 30.0, 0.0, 90.0, 0.0, 60.0, -90.0])

GAINS_KEYS = ["kp_pos", "kd_pos", "kp_ori", "kd_ori",
              "posture_kp", "posture_kd", "posture_weight"]

SETTLE_TIME = 2.0   # seconds to wait after torque mode on before chirp starts
LOG_CHUNK   = 50    # rows per queue push (50 / 500 Hz = 100 ms)


# ── Shared memory helpers ─────────────────────────────────────────────────────

def _np(shm: mp.Array) -> np.ndarray:
    return np.frombuffer(shm.get_obj(), dtype=np.float64)


def _pack_gains(kp_pos, kd_pos, kp_ori, kd_ori,
                posture_kp, posture_kd, posture_weight) -> np.ndarray:
    return np.array([kp_pos, kd_pos, kp_ori, kd_ori,
                     posture_kp, posture_kd, posture_weight])


def _gains_dict(arr: np.ndarray) -> dict:
    return dict(zip(GAINS_KEYS, arr))


# ── Kinematics helpers ────────────────────────────────────────────────────────

def kinova_deg_to_rad(deg: np.ndarray) -> np.ndarray:
    s = deg.copy()
    s[s > 180.0] -= 360.0
    return np.deg2rad(s)


class PinocchioArm:
    def __init__(self, mjcf_path: str, ee_frame: str) -> None:
        self.model = pin.buildModelFromMJCF(mjcf_path)
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId(ee_frame)
        self._v_idx = np.array(
            [self.model.joints[self.model.getJointId(n)].idx_v for n in _ARM_JOINT_NAMES],
            dtype=np.intp,
        )
        self._q_idx = np.array(
            [self.model.joints[self.model.getJointId(n)].idx_q for n in _ARM_JOINT_NAMES],
            dtype=np.intp,
        )
        self._q_full  = pin.neutral(self.model)
        self._dq_full = np.zeros(self.model.nv)

    def _set_q(self, q, dq=None):
        self._q_full[self._q_idx] = q
        if dq is not None:
            self._dq_full[self._v_idx] = dq

    def fk(self, q):
        self._set_q(q)
        pin.framesForwardKinematics(self.model, self.data, self._q_full)
        oMf = self.data.oMf[self.ee_frame_id]
        return oMf.translation.copy(), oMf.rotation.copy()

    def jacobian(self, q):
        self._set_q(q)
        pin.computeJointJacobians(self.model, self.data, self._q_full)
        pin.framesForwardKinematics(self.model, self.data, self._q_full)
        J = pin.getFrameJacobian(
            self.model, self.data, self.ee_frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        return J[:, self._v_idx]

    def gravity(self, q):
        self._set_q(q)
        pin.computeGeneralizedGravity(self.model, self.data, self._q_full)
        return self.data.g[self._v_idx].copy()

    def dynamics(self, q, dq):
        self._set_q(q, dq)
        pin.crba(self.model, self.data, self._q_full)
        M_sub = self.data.M[np.ix_(self._v_idx, self._v_idx)]
        M_arm = 0.5 * (M_sub + M_sub.T)
        pin.nonLinearEffects(self.model, self.data, self._q_full, self._dq_full)
        nle_arm = self.data.nle[self._v_idx].copy()
        pin.computeJointJacobians(self.model, self.data, self._q_full)
        pin.framesForwardKinematics(self.model, self.data, self._q_full)
        pin.computeJointJacobiansTimeVariation(
            self.model, self.data, self._q_full, self._dq_full
        )
        J_dot = pin.getFrameJacobianTimeVariation(
            self.model, self.data, self.ee_frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        J_dot_dq = J_dot[:, self._v_idx] @ dq
        return M_arm, nle_arm, J_dot_dq


def pose_error_6d(target_pos, target_quat_xyzw, cur_pos, cur_rot):
    pos_err = target_pos - cur_pos
    ori_err = Rotation.from_matrix(
        Rotation.from_quat(target_quat_xyzw).as_matrix() @ cur_rot.T
    ).as_rotvec()
    return np.concatenate([pos_err, ori_err])


def compute_osc_torques(robot:PinocchioArm, target_pos, target_quat_xyzw, q, dq, *, gains, posture_target):
    ee_pos, ee_rot = robot.fk(q)
    error   = pose_error_6d(target_pos, target_quat_xyzw, ee_pos, ee_rot)
    J       = robot.jacobian(q)
    ee_vel  = J @ dq

    ddx_des = np.empty(6)
    ddx_des[:3] = gains["kp_pos"] * error[:3] + gains["kd_pos"] * (0.0 - ee_vel[:3])
    ddx_des[3:] = gains["kp_ori"] * error[3:] + gains["kd_ori"] * (0.0 - ee_vel[3:])

    M, nle, J_dot_dq = robot.dynamics(q, dq)
    M_inv     = np.linalg.inv(M)
    Lambda    = np.linalg.inv(J @ M_inv @ J.T)
    J_dyn_inv = M_inv @ J.T @ Lambda
    F         = Lambda @ (ddx_des - J_dot_dq)
    N         = np.eye(7) - J.T @ J_dyn_inv.T
    tau_post  = gains["posture_kp"] * (posture_target - q) + gains["posture_kd"] * (0.0 - dq)
    tau       = J.T @ F + nle + gains["posture_weight"] * (N @ tau_post)
    
    # return np.clip(tau, -MAX_JOINT_TORQUE, MAX_JOINT_TORQUE)
    ## only taking into account of error no posture regulation and full dynamics compensations 
    ## using simply J^T * PD 
    tau_pd = J.T @ ddx_des + robot.gravity(q)
    return np.clip(tau_pd, -MAX_JOINT_TORQUE, MAX_JOINT_TORQUE)


# ── Real process ──────────────────────────────────────────────────────────────

def real_process_fn(
    ip,
    shm_q_real, shm_ee_real, shm_target, shm_gains, shm_real_hz,
    shm_mode, shm_chirp_t, shm_trans_axis, shm_rot_axis, shm_q0, shm_ee0, shm_ee0_quat,
    shm_hw_cmd, shm_hw_state,
    stop_event, reset_event, reset_done_event,
    shm_a_trans, shm_a_rot, shm_f_min, shm_f_max, shm_duration,
    shm_exp_path,
    log_queue: mp.Queue,
    ramp: float = 2.0,
):
    """Runs on real hardware at 500 Hz.

    Modes (shm_mode[0]):
      0 — hold fixed target
      1 — chirp active

    HW commands (shm_hw_cmd[0]):
      0 — idle
      1 — stop OSC  (exit torque mode → high-level servoing)
      2 — start OSC (low-level → torque mode, re-settle, re-capture q0)
    """
    _AXES = ["x", "y", "z"]
    robot          = PinocchioArm(str(_TORQUE_XML), ee_frame="pinch_site")
    posture_target = kinova_deg_to_rad(HOME_DEG)
    chirp          = None   # created at chirp start from shared-memory params
    buf            = SysidBuffer(chunk_size=LOG_CHUNK)

    hw = KinovaHardware(ip)
    try:
        print("[real] Connecting…")
        hw.connect()
        hw.clear_faults()
        if not hw.wait_until_ready():
            print("[real] Robot not ready")
            return

        hw.set_servoing_mode(low_level=False)
        print("[real] Going to home…")
        hw.go_to_joints(HOME_DEG)
        time.sleep(1.0)
        hw.set_servoing_mode(low_level=True)
        time.sleep(0.5)
        hw.set_torque_mode(True)

        # ── Settle for SETTLE_TIME ─────────────────────────────────────────
        # q0 is NOT captured here — it is captured at the moment chirp starts
        print(f"[real] Settling for {SETTLE_TIME}s …")
        t_settle = time.time()
        state    = hw.read_state()
        pos_deg  = state.positions_deg.copy()
        vel_deg  = state.velocities_deg.copy()

        while time.time() - t_settle < SETTLE_TIME:
            t_inner = time.time()
            q  = kinova_deg_to_rad(pos_deg)
            dq = np.deg2rad(vel_deg)
            gains = _gains_dict(_np(shm_gains).copy())
            target = _np(shm_target).copy()
            tau = compute_osc_torques(
                robot, target[:3], target[3:], q, dq,
                gains=gains, posture_target=posture_target,
            )
            tau += TAU_OFFSETS
            state   = hw.send_torques(tau, pos_deg)
            pos_deg = state.positions_deg.copy()
            vel_deg = state.velocities_deg.copy()
            elapsed = time.time() - t_inner
            if elapsed < OSC_DT:
                time.sleep(OSC_DT - elapsed)

        # update fixed target to settled EE pose so OSC holds here
        q_settled = kinova_deg_to_rad(pos_deg)
        ee_settled, ee_rot = robot.fk(q_settled)
        ee_quat_settled = Rotation.from_matrix(ee_rot).as_quat()
        _np(shm_target)[:3] = ee_settled
        _np(shm_target)[3:] = ee_quat_settled

        # signal main that OSC is running (q0 will be set at chirp start)
        _np(shm_hw_state)[0] = 1.0
        reset_done_event.set()

        # local vars for chirp centre — updated at each chirp start
        ee0_pos  = ee_settled.copy()
        ee0_quat = ee_quat_settled.copy()

        # ── Main control loop ──────────────────────────────────────────────
        iters     = 0
        t_rate    = time.time()
        chirp_started = False
        t_chirp_start = 0.0
        osc_active = True   # tracks whether we are in torque mode

        while not stop_event.is_set():
            t_inner = time.time()

            if reset_event.is_set():
                reset_event.clear()
                chunk = buf.flush_remaining()
                if chunk is not None:
                    log_queue.put_nowait(chunk)
                break

            # ── HW command handling ────────────────────────────────────────
            hw_cmd = int(_np(shm_hw_cmd)[0])

            if hw_cmd == 1 and osc_active:
                # Stop OSC: exit torque mode → high-level servoing
                print("[real] stopping OSC …")
                _np(shm_mode)[0] = 0.0   # stop chirp if running
                hw.set_torque_mode(False)
                time.sleep(0.3)
                hw.set_servoing_mode(low_level=False)
                osc_active = False
                _np(shm_hw_state)[0] = 0.0
                _np(shm_hw_cmd)[0]   = 0.0
                print("[real] OSC stopped — robot in high-level mode")
                # spin idle until start command or stop_event
                while not stop_event.is_set():
                    hw_cmd2 = int(_np(shm_hw_cmd)[0])
                    if hw_cmd2 == 2:
                        break
                    time.sleep(0.05)
                if stop_event.is_set():
                    break

            if hw_cmd == 2 and not osc_active:
                # Start OSC: re-enter low-level + torque mode from current pose
                print("[real] starting OSC …")
                hw.set_servoing_mode(low_level=True)
                time.sleep(0.5)
                hw.set_torque_mode(True)
                state   = hw.read_state()
                pos_deg = state.positions_deg.copy()
                vel_deg = state.velocities_deg.copy()

                # hold at current pose (not old target)
                q_cur = kinova_deg_to_rad(pos_deg)
                ee_cur, ee_rot = robot.fk(q_cur)
                ee_quat_cur = Rotation.from_matrix(ee_rot).as_quat()
                _np(shm_target)[:3] = ee_cur
                _np(shm_target)[3:] = ee_quat_cur

                osc_active = True
                _np(shm_hw_cmd)[0]   = 0.0
                _np(shm_hw_state)[0] = 1.0
                print(f"[real] OSC started at: {np.rad2deg(q_cur).round(1)} deg")
                continue

            # ── Skip control if OSC is off ─────────────────────────────────
            if not osc_active:
                time.sleep(0.05)
                continue

            q  = kinova_deg_to_rad(pos_deg)
            dq = np.deg2rad(vel_deg)
            _np(shm_q_real)[:] = q

            ee_pos, _ = robot.fk(q)
            _np(shm_ee_real)[:] = ee_pos

            gains = _gains_dict(_np(shm_gains).copy())
            mode  = int(_np(shm_mode)[0])

            if mode == 1:
                # chirp mode
                if not chirp_started:
                    # ── Pre-chirp: capture q0 and hold for SETTLE_TIME ────
                    ti = int(_np(shm_trans_axis)[0])
                    ri = int(_np(shm_rot_axis)[0])
                    t_ax = _AXES[ti] if ti < 3 else None
                    r_ax = _AXES[ri] if ri < 3 else None
                    chirp = ChirpGenerator(
                        trans_axis=t_ax, rot_axis=r_ax,
                        A_trans=float(_np(shm_a_trans)[0]),
                        A_rot=float(_np(shm_a_rot)[0]),
                        f_min=float(_np(shm_f_min)[0]),
                        f_max=float(_np(shm_f_max)[0]),
                        duration=float(_np(shm_duration)[0]),
                        ramp=ramp,
                    )
                    print(f"[real] chirp requested (trans={t_ax} rot={r_ax}) — "
                          f"capturing q0, holding for {SETTLE_TIME}s …")
                    ee0_pos, ee0_rot = robot.fk(q)
                    ee0_quat = Rotation.from_matrix(ee0_rot).as_quat()
                    _np(shm_q0)[:]       = q
                    _np(shm_ee0)[:]      = ee0_pos
                    _np(shm_ee0_quat)[:] = ee0_quat
                    _np(shm_target)[:3]  = ee0_pos
                    _np(shm_target)[3:]  = ee0_quat

                    t_hold_start = time.perf_counter()
                    while time.perf_counter() - t_hold_start < SETTLE_TIME:
                        t_i = time.time()
                        state   = hw.read_state()
                        pos_deg = state.positions_deg.copy()
                        vel_deg = state.velocities_deg.copy()
                        q_h  = kinova_deg_to_rad(pos_deg)
                        dq_h = np.deg2rad(vel_deg)
                        gains_h = _gains_dict(_np(shm_gains).copy())
                        tau_h = compute_osc_torques(
                            robot, ee0_pos, ee0_quat, q_h, dq_h,
                            gains=gains_h, posture_target=posture_target,
                        )
                        tau_h += TAU_OFFSETS
                        hw.send_torques(tau_h, pos_deg)
                        # do NOT log during pre-chirp hold — only log active chirp data
                        elapsed = time.time() - t_i
                        if elapsed < OSC_DT:
                            time.sleep(OSC_DT - elapsed)

                    chirp_started = True
                    t_chirp_start = time.perf_counter()
                    # switch logger to new file exactly at chirp start (after hold)
                    exp_path_str = shm_exp_path.value.decode().rstrip("\x00")
                    exp_meta = dict(
                        A_trans=float(_np(shm_a_trans)[0]),
                        A_rot=float(_np(shm_a_rot)[0]),
                        f_min=float(_np(shm_f_min)[0]),
                        f_max=float(_np(shm_f_max)[0]),
                        duration=float(_np(shm_duration)[0]),
                        ramp=ramp, osc_hz=OSC_HZ,
                        trans_axis=str(t_ax), rot_axis=str(r_ax),
                    )
                    log_queue.put_nowait({"new_file": exp_path_str, "metadata": exp_meta})
                    print(f"[real] chirp started  q0 (deg): "
                          f"{np.rad2deg(q).round(1)}")

                t_chirp = time.perf_counter() - t_chirp_start
                _np(shm_chirp_t)[0] = t_chirp

                tgt_pos, tgt_quat = chirp.target(t_chirp, ee0_pos, ee0_quat)

                if chirp.done(t_chirp):
                    _np(shm_mode)[0] = 0.0
                    chirp_started = False
                    # flush remaining buffer and save file immediately
                    chunk = buf.flush_remaining()
                    if chunk is not None:
                        log_queue.put_nowait(chunk)
                    log_queue.put_nowait({"flush": True})
                    print("[real] chirp done — file saved")
            else:
                chirp_started = False
                tgt_pos  = _np(shm_target)[:3].copy()
                tgt_quat = _np(shm_target)[3:].copy()

            tau = compute_osc_torques(
                robot, tgt_pos, tgt_quat, q, dq,
                gains=gains, posture_target=posture_target,
            )
            tau += TAU_OFFSETS

            state   = hw.send_torques(tau, pos_deg)
            pos_deg = state.positions_deg.copy()
            vel_deg = state.velocities_deg.copy()

            # ── Log (only during active chirp, including pre-chirp hold) ──
            if mode == 1:
                buf.append(
                    t=time.perf_counter(),
                    q=q, dq=dq, tau=tau,
                    ee_pos=ee_pos,
                    tgt_pos=tgt_pos,
                    tgt_quat=tgt_quat,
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

            elapsed = time.time() - t_inner
            if elapsed < OSC_DT:
                time.sleep(OSC_DT - elapsed)

    finally:
        # flush + sentinel
        chunk = buf.flush_remaining()
        if chunk is not None:
            log_queue.put_nowait(chunk)

        try:
            if hw.in_torque_mode:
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
    entity, sim, effort_action, robot, arm_ids, device,
    shm_target, shm_gains, shm_sim_hz, shm_mode, shm_chirp_t,
    shm_trans_axis, shm_rot_axis, shm_q0, shm_ee0, shm_ee0_quat, shm_q_sim, shm_q_real,
    stop_event, q0_ready_event, sync_event,
    shm_a_trans, shm_a_rot, shm_f_min, shm_f_max, shm_duration,
    shm_exp_path,
    log_queue: mp.Queue,
    ramp: float = 2.0,
    sim_only: bool = False,
):
    _AXES  = ["x", "y", "z"]
    chirp  = None   # created at chirp start from shared-memory params
    buf    = SysidBuffer(chunk_size=LOG_CHUNK)
    iters  = 0
    t_rate = time.time()

    posture_target = kinova_deg_to_rad(HOME_DEG)

    # wait until real process has captured q0
    print("[sim] waiting for q0 from real …")
    q0_ready_event.wait()
    q0       = _np(shm_q0).copy()
    ee0_pos  = _np(shm_ee0).copy()
    ee0_quat = _np(shm_ee0_quat).copy()
    print(f"[sim] initialising to q0: {np.rad2deg(q0).round(1)} deg")

    # reset sim to q0
    q0_t = torch.from_numpy(q0).float().to(device).unsqueeze(0)  # (1, 7)
    entity.write_joint_position_to_sim(q0_t, joint_ids=arm_ids)
    sim.forward()
    effort_action.reset()

    chirp_started     = False
    t_chirp_start_sim = 0.0

    while not stop_event.is_set():
        t_inner = time.time()

        # ── Sync sim to real hardware on request ───────────────────────────
        if sync_event.is_set():
            sync_event.clear()
            q_real = _np(shm_q_real).copy()
            q_t = torch.from_numpy(q_real).float().to(device).unsqueeze(0)
            entity.write_joint_position_to_sim(q_t, joint_ids=arm_ids)
            sim.forward()
            effort_action.reset()
            # also update fixed target to current real EE so OSC holds there
            ee_sync, ee_rot_sync = robot.fk(q_real)
            ee_quat_sync = Rotation.from_matrix(ee_rot_sync).as_quat()
            _np(shm_target)[:3] = ee_sync
            _np(shm_target)[3:] = ee_quat_sync
            print(f"[sim] synced to real: {np.rad2deg(q_real).round(1)} deg")

        q_sim  = entity.data.joint_pos[0, arm_ids].cpu().numpy()
        dq_sim = entity.data.joint_vel[0, arm_ids].cpu().numpy()
        gains  = _gains_dict(_np(shm_gains).copy())
        mode   = int(_np(shm_mode)[0])

        if mode == 1:
            if not chirp_started:
                if sim_only:
                    # sim-only: capture q0 here and hold for SETTLE_TIME
                    ti = int(_np(shm_trans_axis)[0])
                    ri = int(_np(shm_rot_axis)[0])
                    t_ax = _AXES[ti] if ti < 3 else None
                    r_ax = _AXES[ri] if ri < 3 else None
                    chirp = ChirpGenerator(
                        trans_axis=t_ax, rot_axis=r_ax,
                        A_trans=float(_np(shm_a_trans)[0]),
                        A_rot=float(_np(shm_a_rot)[0]),
                        f_min=float(_np(shm_f_min)[0]),
                        f_max=float(_np(shm_f_max)[0]),
                        duration=float(_np(shm_duration)[0]),
                        ramp=ramp,
                    )
                    print(f"[sim] chirp requested (trans={t_ax} rot={r_ax}) — "
                          f"capturing q0, holding for {SETTLE_TIME}s …")
                    ee0_pos, ee0_rot = robot.fk(q_sim)
                    ee0_quat = Rotation.from_matrix(ee0_rot).as_quat()
                    _np(shm_q0)[:]       = q_sim
                    _np(shm_ee0)[:]      = ee0_pos
                    _np(shm_ee0_quat)[:] = ee0_quat
                    _np(shm_target)[:3]  = ee0_pos
                    _np(shm_target)[3:]  = ee0_quat

                    t_hold_start = time.perf_counter()
                    while time.perf_counter() - t_hold_start < SETTLE_TIME:
                        t_i = time.time()
                        q_h  = entity.data.joint_pos[0, arm_ids].cpu().numpy()
                        dq_h = entity.data.joint_vel[0, arm_ids].cpu().numpy()
                        gains_h = _gains_dict(_np(shm_gains).copy())
                        tau_h = compute_osc_torques(
                            robot, ee0_pos, ee0_quat, q_h, dq_h,
                            gains=gains_h, posture_target=posture_target,
                        )
                        tau_t = torch.from_numpy(tau_h).float().to(device).unsqueeze(0)
                        effort_action.process_actions(tau_t)
                        effort_action.apply_actions()
                        entity.write_data_to_sim()
                        sim.step()
                        # do NOT log during pre-chirp hold — only log active chirp data
                        elapsed = time.time() - t_i
                        if elapsed < OSC_DT:
                            time.sleep(OSC_DT - elapsed)

                    t_chirp_start_sim = time.perf_counter()
                    _np(shm_chirp_t)[0] = 0.0
                    # switch logger to new file exactly at chirp start
                    exp_path_str = shm_exp_path.value.decode().rstrip("\x00")
                    exp_meta = dict(
                        A_trans=float(_np(shm_a_trans)[0]),
                        A_rot=float(_np(shm_a_rot)[0]),
                        f_min=float(_np(shm_f_min)[0]),
                        f_max=float(_np(shm_f_max)[0]),
                        duration=float(_np(shm_duration)[0]),
                        ramp=ramp, osc_hz=OSC_HZ,
                        trans_axis=str(t_ax), rot_axis=str(r_ax),
                    )
                    log_queue.put_nowait({"new_file": exp_path_str + "/sim", "metadata": exp_meta})
                    print(f"[sim] chirp started  q0 (deg): "
                          f"{np.rad2deg(q_sim).round(1)}")
                else:
                    # Real process is doing its 2-second hold + q0-capture.
                    # Step the sim at fixed target while waiting for real to
                    # start the chirp (shm_chirp_t goes non-zero).
                    print("[sim] waiting for real process hold to finish …")
                    hold_tgt_pos  = _np(shm_target)[:3].copy()
                    hold_tgt_quat = _np(shm_target)[3:].copy()
                    while _np(shm_chirp_t)[0] <= 0.0 and not stop_event.is_set():
                        t_i = time.time()
                        q_h  = entity.data.joint_pos[0, arm_ids].cpu().numpy()
                        dq_h = entity.data.joint_vel[0, arm_ids].cpu().numpy()
                        gains_h = _gains_dict(_np(shm_gains).copy())
                        tau_h = compute_osc_torques(
                            robot, hold_tgt_pos, hold_tgt_quat, q_h, dq_h,
                            gains=gains_h, posture_target=posture_target,
                        )
                        tau_t = torch.from_numpy(tau_h).float().to(device).unsqueeze(0)
                        effort_action.process_actions(tau_t)
                        effort_action.apply_actions()
                        entity.write_data_to_sim()
                        sim.step()
                        elapsed = time.time() - t_i
                        if elapsed < OSC_DT:
                            time.sleep(OSC_DT - elapsed)
                    # Real process has now set shm_ee0/shm_ee0_quat
                    ee0_pos  = _np(shm_ee0).copy()
                    ee0_quat = _np(shm_ee0_quat).copy()
                    ti = int(_np(shm_trans_axis)[0])
                    ri = int(_np(shm_rot_axis)[0])
                    t_ax = _AXES[ti] if ti < 3 else None
                    r_ax = _AXES[ri] if ri < 3 else None
                    chirp = ChirpGenerator(
                        trans_axis=t_ax, rot_axis=r_ax,
                        A_trans=float(_np(shm_a_trans)[0]),
                        A_rot=float(_np(shm_a_rot)[0]),
                        f_min=float(_np(shm_f_min)[0]),
                        f_max=float(_np(shm_f_max)[0]),
                        duration=float(_np(shm_duration)[0]),
                        ramp=ramp,
                    )
                    t_chirp_start_sim = time.perf_counter()
                    # switch logger to new file (real process already sent new_file for real log)
                    exp_path_str = shm_exp_path.value.decode().rstrip("\x00")
                    exp_meta = dict(
                        A_trans=float(_np(shm_a_trans)[0]),
                        A_rot=float(_np(shm_a_rot)[0]),
                        f_min=float(_np(shm_f_min)[0]),
                        f_max=float(_np(shm_f_max)[0]),
                        duration=float(_np(shm_duration)[0]),
                        ramp=ramp, osc_hz=OSC_HZ,
                        trans_axis=str(t_ax), rot_axis=str(r_ax),
                    )
                    log_queue.put_nowait({"new_file": exp_path_str + "/sim", "metadata": exp_meta})
                    print("[sim] chirp started (following real)")

                chirp_started = True

            if sim_only:
                # No real process — sim thread owns the chirp timer
                t_chirp = time.perf_counter() - t_chirp_start_sim
                _np(shm_chirp_t)[0] = t_chirp
            else:
                # Real process drives shm_chirp_t; sim just reads it
                t_chirp = _np(shm_chirp_t)[0]

            tgt_pos, tgt_quat = chirp.target(t_chirp, ee0_pos, ee0_quat)

            if chirp.done(t_chirp):
                _np(shm_mode)[0] = 0.0
                chirp_started = False
                # flush remaining buffer and save file immediately
                chunk = buf.flush_remaining()
                if chunk is not None:
                    log_queue.put_nowait(chunk)
                log_queue.put_nowait({"flush": True})
                print("[sim] chirp done — file saved")
        else:
            chirp_started = False
            tgt_pos  = _np(shm_target)[:3].copy()
            tgt_quat = _np(shm_target)[3:].copy()

        tau_sim = compute_osc_torques(
            robot, tgt_pos, tgt_quat, q_sim, dq_sim,
            gains=gains, posture_target=posture_target,
        )

        tau_t = torch.from_numpy(tau_sim).float().to(device).unsqueeze(0)
        effort_action.process_actions(tau_t)
        effort_action.apply_actions()
        entity.write_data_to_sim()
        sim.step()

        # push latest sim q to shared mem for viz thread (avoids race on GPU tensor)
        q_sim_new = entity.data.joint_pos[0, arm_ids].cpu().numpy()
        _np(shm_q_sim)[:] = q_sim_new

        # Only log during active chirp
        if mode == 1:
            ee_pos_sim = robot.fk(q_sim)[0]
            buf.append(
                t=time.perf_counter(),
                q=q_sim, dq=dq_sim, tau=tau_sim,
                ee_pos=ee_pos_sim,
                tgt_pos=tgt_pos,
                tgt_quat=tgt_quat,
            )
            chunk = buf.maybe_flush()
            if chunk is not None:
                log_queue.put_nowait(chunk)

        iters += 1
        dt_rate = time.time() - t_rate
        if dt_rate >= 1.0:
            _np(shm_sim_hz)[0] = iters / dt_rate
            iters  = 0
            t_rate = time.time()

        elapsed = time.time() - t_inner
        if elapsed < OSC_DT:
            time.sleep(OSC_DT - elapsed)

    # flush on exit
    chunk = buf.flush_remaining()
    if chunk is not None:
        log_queue.put_nowait(chunk)


# ── Viz thread ────────────────────────────────────────────────────────────────

def viz_thread_fn(
    sim_view, real_view, mj_model_cpu, mj_data_sim, mj_data_real,
    arm_q_idxs, shm_q_sim, shm_q_real, stop_event,
):
    period = 1.0 / VIZ_HZ
    while not stop_event.is_set():
        t = time.time()

        q_sim  = _np(shm_q_sim).copy()
        q_real = _np(shm_q_real).copy()

        mj_data_sim.qpos.flat[arm_q_idxs] = q_sim
        mujoco.mj_kinematics(mj_model_cpu, mj_data_sim)
        sim_view.update(mj_data_sim)

        mj_data_real.qpos.flat[arm_q_idxs] = q_real
        mujoco.mj_kinematics(mj_model_cpu, mj_data_real)
        real_view.update(mj_data_real)

        elapsed = time.time() - t
        if elapsed < period:
            time.sleep(period - elapsed)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sysid chirp data collection")
    parser.add_argument("--ip",        default="192.168.1.10")
    parser.add_argument("--amp",       type=float, default=0.03,  help="translation chirp amplitude (m)")
    parser.add_argument("--rot-amp",   type=float, default=0.4,   help="rotation chirp amplitude (rad)")
    parser.add_argument("--f-min",     type=float, default=0.1,   help="chirp min freq (Hz)")
    parser.add_argument("--f-max",     type=float, default=2.0,   help="chirp max freq (Hz)")
    parser.add_argument("--duration",  type=float, default=40.0,  help="chirp duration (s)")
    parser.add_argument("--ramp",      type=float, default=2.0,   help="taper duration (s)")
    parser.add_argument("--logs-dir",  default="logs",            help="base logs directory")
    parser.add_argument("--sim-only",  action="store_true",       help="skip real hardware")
    parser.add_argument("--auto-start", type=float, default=0.0,
                        help="auto-start chirp after N seconds (for testing, 0=disabled)")
    args = parser.parse_args()

    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)

    # ── Shared memory ──────────────────────────────────────────────────────
    shm_q_real    = mp.Array(ctypes.c_double, 7)    # real joint pos (rad)
    shm_q_sim     = mp.Array(ctypes.c_double, 7)    # sim joint pos (rad) for viz
    shm_ee_real   = mp.Array(ctypes.c_double, 3)    # real EE pos (m)
    shm_target    = mp.Array(ctypes.c_double, 7)    # shared fixed target pos(3)+quat(4)
    shm_gains     = mp.Array(ctypes.c_double, len(GAINS_KEYS))
    shm_real_hz   = mp.Array(ctypes.c_double, 1)
    shm_sim_hz    = mp.Array(ctypes.c_double, 1)
    shm_mode       = mp.Array(ctypes.c_double, 1)   # 0=hold, 1=chirp
    shm_chirp_t    = mp.Array(ctypes.c_double, 1)   # current chirp time (real drives)
    shm_trans_axis = mp.Array(ctypes.c_double, 1)   # 0=x,1=y,2=z,3=disabled
    shm_rot_axis   = mp.Array(ctypes.c_double, 1)   # 0=x,1=y,2=z,3=disabled
    shm_q0        = mp.Array(ctypes.c_double, 7)    # settled initial joint pos
    shm_ee0       = mp.Array(ctypes.c_double, 3)    # settled EE pos
    shm_ee0_quat  = mp.Array(ctypes.c_double, 4)    # settled EE quat xyzw
    # hw_cmd: 0=idle, 1=stop OSC (exit torque+low-level), 2=start OSC (re-enter)
    shm_hw_cmd    = mp.Array(ctypes.c_double, 1)
    # hw_state: 0=OSC off, 1=OSC on (written by real process, read by main for GUI)
    shm_hw_state  = mp.Array(ctypes.c_double, 1)
    # chirp numeric params — written by GUI at chirp start, read by workers
    shm_a_trans   = mp.Array(ctypes.c_double, 1)   # A_trans  (m)
    shm_a_rot     = mp.Array(ctypes.c_double, 1)   # A_rot    (rad)
    shm_f_min     = mp.Array(ctypes.c_double, 1)   # f_min    (Hz)
    shm_f_max     = mp.Array(ctypes.c_double, 1)   # f_max    (Hz)
    shm_duration  = mp.Array(ctypes.c_double, 1)   # duration (s)
    shm_exp_path  = mp.Array(ctypes.c_char, 512)   # exp output path (written by GUI, read by real process)

    home_rad = kinova_deg_to_rad(HOME_DEG)
    _np(shm_q_real)[:]  = home_rad
    _np(shm_q_sim)[:]   = home_rad
    _np(shm_q0)[:]      = home_rad
    _np(shm_gains)[:]   = _pack_gains(KP_POS, KD_POS, KP_ORI, KD_ORI,
                                      POSTURE_KP, POSTURE_KD, POSTURE_WEIGHT)
    _np(shm_mode)[0]       = 0.0
    _np(shm_trans_axis)[0] = 2.0   # default z
    _np(shm_rot_axis)[0]   = 3.0   # default disabled
    _np(shm_hw_cmd)[0]  = 0.0
    _np(shm_hw_state)[0] = 0.0   # starts as OSC off; real process sets to 1 once ready
    _np(shm_a_trans)[0]  = args.amp
    _np(shm_a_rot)[0]    = args.rot_amp
    _np(shm_f_min)[0]    = args.f_min
    _np(shm_f_max)[0]    = args.f_max
    _np(shm_duration)[0] = args.duration

    stop_event       = mp.Event()
    reset_event      = mp.Event()
    reset_done_event = mp.Event()   # real sets this once q0 is captured

    # ── Logger queues (separate for sim and real) ──────────────────────────
    real_log_queue = mp.Queue(maxsize=2000)
    sim_log_queue  = mp.Queue(maxsize=2000)

    # Logger processes start with a placeholder path; each chirp sends "new_file"
    _placeholder = str(Path(args.logs_dir) / "_placeholder")
    _base_meta   = dict(
        A_trans=args.amp, A_rot=args.rot_amp,
        f_min=args.f_min, f_max=args.f_max,
        duration=args.duration, ramp=args.ramp, osc_hz=OSC_HZ,
    )

    # Non-daemon so they survive long enough to flush after sentinel is sent
    real_logger = mp.Process(
        target=logger_process_fn,
        args=(real_log_queue, _placeholder, _base_meta),
        daemon=False,
    )
    sim_logger = mp.Process(
        target=logger_process_fn,
        args=(sim_log_queue, _placeholder, _base_meta),
        daemon=False,
    )
    real_logger.start()
    sim_logger.start()

    # ── Spawn real process BEFORE GPU/CUDA init ────────────────────────────
    if not args.sim_only:
        real_proc = mp.Process(
            target=real_process_fn,
            args=(
                args.ip,
                shm_q_real, shm_ee_real, shm_target, shm_gains, shm_real_hz,
                shm_mode, shm_chirp_t, shm_trans_axis, shm_rot_axis, shm_q0, shm_ee0, shm_ee0_quat,
                shm_hw_cmd, shm_hw_state,
                stop_event, reset_event, reset_done_event,
                shm_a_trans, shm_a_rot, shm_f_min, shm_f_max, shm_duration,
                shm_exp_path,
                real_log_queue,
                args.ramp,
            ),
            daemon=True,
        )
        real_proc.start()
    else:
        # sim-only: fake q0 from home, signal immediately
        print("[main] sim-only mode — skipping hardware")
        _np(shm_q0)[:] = home_rad
        reset_done_event.set()

    # ── Sim init ───────────────────────────────────────────────────────────
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def get_spec():
        spec = mujoco.MjSpec.from_file(str(_TORQUE_XML))
        spec.assets = get_assets(spec.meshdir)
        return spec

    robot_cfg = EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={n: float(home_rad[i]) for i, n in enumerate(_ARM_JOINT_NAMES)},
            joint_vel={".*": 0.0},
        ),
        collisions=(),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=("joint_.*",)),),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
    entity_ctrl = Entity(robot_cfg)
    model_ctrl  = entity_ctrl.compile()
    sim_ctrl    = Simulation(
        num_envs=1,
        cfg=SimulationCfg(mujoco=MujocoCfg(timestep=PHYSICS_DT, gravity=(0, 0, -9.81))),
        model=model_ctrl,
        device=device,
    )
    entity_ctrl.initialize(model_ctrl, sim_ctrl.model, sim_ctrl.data, device)
    entity_ctrl.write_joint_position_to_sim(entity_ctrl.data.default_joint_pos, joint_ids=None)
    sim_ctrl.forward()

    env_ns        = SimpleNamespace(num_envs=1, device=device,
                                    scene={"robot": entity_ctrl}, sim=sim_ctrl)
    effort_action = JointEffortActionCfg(
        entity_name="robot", actuator_names=("joint_.*",)
    ).build(env_ns)
    arm_ids = effort_action.target_ids

    # CPU MuJoCo for viz
    mj_model_cpu = get_spec().compile()
    mj_data_sim  = mujoco.MjData(mj_model_cpu)
    mj_data_real = mujoco.MjData(mj_model_cpu)
    arm_q_idxs   = np.array([mj_model_cpu.joint(n).qposadr for n in _ARM_JOINT_NAMES])

    mj_data_sim.qpos.flat[arm_q_idxs]  = home_rad
    mj_data_real.qpos.flat[arm_q_idxs] = home_rad
    mujoco.mj_kinematics(mj_model_cpu, mj_data_sim)
    mujoco.mj_kinematics(mj_model_cpu, mj_data_real)

    # Pinocchio (for sim OSC + FK in main)
    print("Loading Pinocchio model…")
    robot_sim  = PinocchioArm(str(_TORQUE_XML), ee_frame="pinch_site")
    robot_main = PinocchioArm(str(_TORQUE_XML), ee_frame="pinch_site")
    print("  OK")

    # init shared target to home EE
    ee0_pos, ee0_rot = robot_main.fk(home_rad)
    ee0_quat = Rotation.from_matrix(ee0_rot).as_quat()
    _np(shm_target)[:3] = ee0_pos
    _np(shm_target)[3:] = ee0_quat
    _np(shm_ee0)[:]     = ee0_pos
    _np(shm_ee0_quat)[:] = ee0_quat

    # ── Viser ─────────────────────────────────────────────────────────────
    server    = viser.ViserServer(label="Kinova Sysid — Chirp Collection")
    scene     = ViserMujocoScene.create(server, mj_model_cpu)
    sim_view  = scene.add_robot("sim",  color=(0.75, 0.75, 0.75, 1.00))
    real_view = scene.add_robot("real", color=(0.20, 0.55, 0.90, 0.65))
    scene.create_visualization_gui(
        camera_distance=1.2, camera_azimuth=135.0, camera_elevation=30.0
    )

    with server.gui.add_folder("Status"):
        txt_sim_hz   = server.gui.add_text("Sim Hz",   initial_value="—")
        txt_real_hz  = server.gui.add_text("Real Hz",  initial_value="—")
        txt_osc      = server.gui.add_text("OSC",      initial_value="OFF" if args.sim_only else "STARTING…")
        txt_mode     = server.gui.add_text("Mode",     initial_value="HOLD")
        txt_chirp_t  = server.gui.add_text("Chirp t",  initial_value="—")
        txt_ee_err   = server.gui.add_text("EE error", initial_value="—")

    with server.gui.add_folder("Hardware OSC"):
        btn_stop_osc  = server.gui.add_button("⏹  Stop OSC",  disabled=args.sim_only)
        btn_start_osc = server.gui.add_button("▶  Start OSC", disabled=True)
        btn_sync      = server.gui.add_button("⟳  Sync sim → real", disabled=args.sim_only)

    with server.gui.add_folder("Chirp"):
        txt_exp_name  = server.gui.add_text("Exp name", initial_value="exp_uw")
        cb_trans      = server.gui.add_checkbox("Translation", initial_value=True)
        dd_trans_axis = server.gui.add_dropdown("Trans axis", options=["x", "y", "z"],
                                                initial_value="z")
        sl_a_trans    = server.gui.add_slider("A trans (m)", min=0.005, max=0.1,
                                              step=0.005, initial_value=args.amp)
        cb_rot        = server.gui.add_checkbox("Rotation", initial_value=False)
        dd_rot_axis   = server.gui.add_dropdown("Rot axis", options=["x", "y", "z"],
                                                initial_value="x")
        sl_a_rot      = server.gui.add_slider("A rot (rad)", min=0.01, max=0.5,
                                              step=0.01, initial_value=args.rot_amp)
        sl_f_min      = server.gui.add_slider("f min (Hz)", min=0.05, max=1.0,
                                              step=0.05, initial_value=args.f_min)
        sl_f_max      = server.gui.add_slider("f max (Hz)", min=0.5,  max=5.0,
                                              step=0.1,  initial_value=args.f_max)
        sl_duration   = server.gui.add_slider("Duration (s)", min=5, max=120,
                                              step=5, initial_value=args.duration)
        btn_start     = server.gui.add_button("▶  Start chirp")
        btn_stop      = server.gui.add_button("■  Stop chirp")

    with server.gui.add_folder("OSC Gains"):
        sl_kp_pos  = server.gui.add_slider("Kp pos", min=0, max=500,  step=1,    initial_value=KP_POS)
        sl_kd_pos  = server.gui.add_slider("Kd pos", min=0, max=50,   step=0.5,  initial_value=KD_POS)
        sl_kp_ori  = server.gui.add_slider("Kp ori", min=0, max=200,  step=1,    initial_value=KP_ORI)
        sl_kd_ori  = server.gui.add_slider("Kd ori", min=0, max=50,   step=0.5,  initial_value=KD_ORI)
        sl_post_kp = server.gui.add_slider("Posture Kp", min=0, max=50, step=0.1, initial_value=POSTURE_KP)
        sl_post_kd = server.gui.add_slider("Posture Kd", min=0, max=10, step=0.1, initial_value=POSTURE_KD)
        sl_post_w  = server.gui.add_slider("Posture W",  min=0, max=1,  step=0.01,initial_value=POSTURE_WEIGHT)

    @btn_stop_osc.on_click
    def _stop_osc(_):
        if int(_np(shm_hw_state)[0]) == 1:
            _np(shm_mode)[0]   = 0.0   # stop chirp first
            _np(shm_hw_cmd)[0] = 1.0
            print("[main] stop OSC requested")

    @btn_start_osc.on_click
    def _start_osc(_):
        if int(_np(shm_hw_state)[0]) == 0:
            _np(shm_hw_cmd)[0] = 2.0
            print("[main] start OSC requested")

    @btn_sync.on_click
    def _sync_sim(_):
        sync_event.set()
        print("[main] sync sim → real requested")

    @btn_start.on_click
    def _start_chirp(_):
        if _np(shm_mode)[0] == 0.0 and (args.sim_only or int(_np(shm_hw_state)[0]) == 1):
            t_ax     = dd_trans_axis.value if cb_trans.value else None
            r_ax     = dd_rot_axis.value   if cb_rot.value   else None
            if t_ax is None and r_ax is None:
                print("[main] chirp not started: enable at least one of translation/rotation")
                return
            exp_name = txt_exp_name.value.strip() or "exp"
            exp_dir  = Path(args.logs_dir) / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)

            # write GUI chirp params to shared memory before workers read them
            _np(shm_a_trans)[0]  = float(sl_a_trans.value)
            _np(shm_a_rot)[0]    = float(sl_a_rot.value)
            _np(shm_f_min)[0]    = float(sl_f_min.value)
            _np(shm_f_max)[0]    = float(sl_f_max.value)
            _np(shm_duration)[0] = float(sl_duration.value)
            # write exp path to shared memory — real/sim processes send new_file at chirp start
            shm_exp_path.value   = str(exp_dir).encode()

            main._exp_dir  = exp_dir   # type: ignore[attr-defined]
            main._exp_axis = f"t={t_ax}_r={r_ax}"  # type: ignore[attr-defined]

            _np(shm_trans_axis)[0] = ["x","y","z"].index(t_ax) if t_ax else 3.0
            _np(shm_rot_axis)[0]   = ["x","y","z"].index(r_ax) if r_ax else 3.0
            _np(shm_chirp_t)[0]    = 0.0
            _np(shm_mode)[0]       = 1.0
            print(f"[main] starting chirp  trans={t_ax} rot={r_ax}  "
                  f"A_trans={sl_a_trans.value:.3f}m  A_rot={sl_a_rot.value:.3f}rad  "
                  f"f={sl_f_min.value:.2f}→{sl_f_max.value:.1f}Hz  {sl_duration.value:.0f}s  "
                  f"exp={exp_name}")

    @btn_stop.on_click
    def _stop_chirp(_):
        _np(shm_mode)[0] = 0.0
        print("[main] chirp stopped manually")

    th_stop    = threading.Event()
    sync_event = threading.Event()   # main → sim thread: sync sim to real q

    threading.Thread(target=sim_thread_fn, daemon=True, args=(
        entity_ctrl, sim_ctrl, effort_action, robot_sim, arm_ids, device,
        shm_target, shm_gains, shm_sim_hz, shm_mode, shm_chirp_t,
        shm_trans_axis, shm_rot_axis, shm_q0, shm_ee0, shm_ee0_quat, shm_q_sim, shm_q_real,
        th_stop, reset_done_event, sync_event,
        shm_a_trans, shm_a_rot, shm_f_min, shm_f_max, shm_duration,
        shm_exp_path,
        sim_log_queue,
        args.ramp,
        args.sim_only,
    )).start()

    threading.Thread(target=viz_thread_fn, daemon=True, args=(
        sim_view, real_view, mj_model_cpu, mj_data_sim, mj_data_real,
        arm_q_idxs, shm_q_sim, shm_q_real, th_stop,
    )).start()

    print("\nViser GUI ready. Set exp name, enable translation/rotation, then click 'Start chirp'.")
    print(f"Chirp params: A_trans={args.amp*100:.0f}cm  A_rot={args.rot_amp:.2f}rad  "
          f"{args.f_min}→{args.f_max} Hz  {args.duration}s")
    print(f"Logs dir: {args.logs_dir}\n")

    t_main_start = time.time()

    chirp_active_prev = False

    try:
        while True:
            t_loop   = time.time()
            mode_now = int(_np(shm_mode)[0])

            # ── Auto-start chirp for testing (--auto-start N) ──────────────
            if (args.auto_start > 0 and
                    mode_now == 0 and
                    (t_loop - t_main_start) >= args.auto_start and
                    not getattr(main, '_chirp_was_active', False)):
                exp_dir = Path(args.logs_dir) / "auto"
                exp_dir.mkdir(parents=True, exist_ok=True)
                meta = {**_base_meta, "trans_axis": "z", "rot_axis": "None"}
                real_log_queue.put_nowait({"new_file": str(exp_dir / "real"), "metadata": meta})
                sim_log_queue.put_nowait( {"new_file": str(exp_dir / "sim"),  "metadata": meta})
                main._exp_dir  = exp_dir        # type: ignore[attr-defined]
                main._exp_axis = "t=z_r=None"   # type: ignore[attr-defined]
                print(f"[main] auto-starting chirp after {args.auto_start}s")
                _np(shm_trans_axis)[0] = 2.0   # z
                _np(shm_rot_axis)[0]   = 3.0   # disabled
                _np(shm_chirp_t)[0]    = 0.0
                _np(shm_mode)[0]       = 1.0
                main._chirp_was_active = True  # type: ignore[attr-defined]
                mode_now = 1

            # ── Detect chirp completion → save ic.npz ──────────────────────
            if chirp_active_prev and mode_now == 0:
                exp_dir  = getattr(main, '_exp_dir',  Path(args.logs_dir) / "exp")
                exp_axis = getattr(main, '_exp_axis', "z")
                q0       = _np(shm_q0).copy()
                ee0_pos  = _np(shm_ee0).copy()
                ee0_quat = _np(shm_ee0_quat).copy()
                ic_path  = exp_dir / "ic.npz"
                ti = int(_np(shm_trans_axis)[0])
                ri = int(_np(shm_rot_axis)[0])
                np.savez(str(ic_path),
                    q0=q0, ee0_pos=ee0_pos, ee0_quat=ee0_quat,
                    trans_axis=np.array([["x","y","z"][ti] if ti < 3 else "None"]),
                    rot_axis  =np.array([["x","y","z"][ri] if ri < 3 else "None"]),
                    A_trans=np.array([args.amp]),
                    A_rot  =np.array([args.rot_amp]),
                    f_min=np.array([args.f_min]),
                    f_max=np.array([args.f_max]),
                    duration=np.array([args.duration]),
                    ramp=np.array([args.ramp]),
                    osc_hz=np.array([OSC_HZ]),
                )
                print(f"[main] saved ic.npz → {ic_path}")
            chirp_active_prev = (mode_now == 1)

            # ── Auto-quit when chirp finishes (auto-start mode only) ───────
            if (args.auto_start > 0 and
                    getattr(main, '_chirp_was_active', False) and
                    mode_now == 0 and not chirp_active_prev):
                print("[main] chirp complete — shutting down")
                raise KeyboardInterrupt

            # ── Update gains from sliders ───────────────────────────────────
            _np(shm_gains)[:] = _pack_gains(
                sl_kp_pos.value, sl_kd_pos.value,
                sl_kp_ori.value, sl_kd_ori.value,
                sl_post_kp.value, sl_post_kd.value, sl_post_w.value,
            )

            # ── GUI status updates ──────────────────────────────────────────
            osc_on    = args.sim_only or int(_np(shm_hw_state)[0]) == 1
            txt_mode.value    = "CHIRP" if mode_now == 1 else "HOLD"
            txt_osc.value     = "ON" if osc_on else "OFF"
            txt_chirp_t.value = f"{_np(shm_chirp_t)[0]:.1f} / {args.duration:.0f} s"
            txt_sim_hz.value  = f"{_np(shm_sim_hz)[0]:.0f} Hz"
            if not args.sim_only:
                btn_stop_osc.disabled  = not osc_on
                btn_start_osc.disabled = osc_on
                btn_start.disabled     = not osc_on
            txt_real_hz.value = f"{_np(shm_real_hz)[0]:.0f} Hz"

            # EE tracking error (sim vs real)
            q_sim = _np(shm_q_sim).copy()
            ee_sim = robot_main.fk(q_sim)[0]
            ee_real = _np(shm_ee_real).copy()
            err_mm = np.linalg.norm(ee_sim - ee_real) * 1000.0
            txt_ee_err.value = f"{err_mm:.1f} mm"

            elapsed = time.time() - t_loop
            if elapsed < 1.0 / 30.0:
                time.sleep(1.0 / 30.0 - elapsed)

    except KeyboardInterrupt:
        print("\n[main] shutting down …")

    finally:
        th_stop.set()
        stop_event.set()

        # send sentinels to loggers
        sim_log_queue.put(None)
        real_log_queue.put(None)

        sim_logger.join(timeout=10)
        if not args.sim_only:
            real_logger.join(timeout=10)

        server.stop()
        print("[main] done.")


if __name__ == "__main__":
    main()

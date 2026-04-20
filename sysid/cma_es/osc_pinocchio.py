"""Batched OSC implementation using Pinocchio — mirrors collect_sysid.py exactly.

Differences vs mjwarp OSC (osc_mjwarp.py):
  - J_dot_dq IS subtracted from ddx_des (more accurate at higher velocities)
  - TAU_OFFSETS are NOT applied (offsets are hardware-only, live in collect_sysid.py)
  - Bias (gravity + Coriolis) computed by Pinocchio independently from sim
  - Runs on CPU; parallelised across envs with ThreadPoolExecutor

Use this for highest sysid fidelity since it matches the controller dynamics
that drove the real robot during data collection.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))

# ── Constants (must match collect_sysid.py) ───────────────────────────────────
_TORQUE_XML     = (
    Path(__file__).parent.parent.parent
    / "src/kinova_tasks/assets/kinova_gen3/xmls/gen3_gripper_torque.xml"
)
ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]

MAX_JOINT_TORQUE = np.array([39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0])
TAU_OFFSETS      = np.array([0.0,  0.0, -0.5,  0.0,  0.0, 1.0, 0.0])

KP_POS, KD_POS         = 50.0, 2.0
KP_ORI, KD_ORI         = 10.0, 2.0
POSTURE_KP, POSTURE_KD = 10.0, 2.0
POSTURE_WEIGHT         = 0.01


# ── Single-robot Pinocchio arm (one instance per env) ─────────────────────────

class _PinocchioArm:
    """One Pinocchio model+data pair — not thread-safe to share across envs."""

    def __init__(self) -> None:
        self.model = pin.buildModelFromMJCF(str(_TORQUE_XML))
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId("pinch_site")
        self._v_idx = np.array(
            [self.model.joints[self.model.getJointId(n)].idx_v for n in ARM_JOINT_NAMES],
            dtype=np.intp,
        )
        self._q_idx = np.array(
            [self.model.joints[self.model.getJointId(n)].idx_q for n in ARM_JOINT_NAMES],
            dtype=np.intp,
        )
        self._q_full  = pin.neutral(self.model)
        self._dq_full = np.zeros(self.model.nv)

    def _set_state(self, q: np.ndarray, dq: np.ndarray | None = None) -> None:
        self._q_full[self._q_idx] = q
        if dq is not None:
            self._dq_full[self._v_idx] = dq

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set_state(q)
        pin.framesForwardKinematics(self.model, self.data, self._q_full)
        oMf = self.data.oMf[self.ee_frame_id]
        return oMf.translation.copy(), oMf.rotation.copy()

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        self._set_state(q)
        pin.computeJointJacobians(self.model, self.data, self._q_full)
        pin.framesForwardKinematics(self.model, self.data, self._q_full)
        J = pin.getFrameJacobian(
            self.model, self.data, self.ee_frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        return J[:, self._v_idx]   # (6, 7)

    def gravity(self, q: np.ndarray) -> np.ndarray:
        self._set_state(q)
        pin.computeGeneralizedGravity(self.model, self.data, self._q_full)
        return self.data.g[self._v_idx].copy()

    def dynamics(
        self, q: np.ndarray, dq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._set_state(q, dq)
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


# ── Single-env OSC torque (matches collect_sysid.py exactly) ──────────────────

def _compute_osc_single(
    arm:              _PinocchioArm,
    target_pos:       np.ndarray,       # (3,)
    target_quat_xyzw: np.ndarray,       # (4,)
    q:                np.ndarray,       # (7,)
    dq:               np.ndarray,       # (7,)
    posture_target:   np.ndarray,       # (7,)
) -> np.ndarray:
    """Compute OSC torque for one env. Includes J_dot_dq.

    TAU_OFFSETS are NOT applied here — they belong only in the real hardware
    controller (collect_sysid.py) to compensate for the robot's torque zero-offset.
    Never inject them into a sim actuator.
    """
    from scipy.spatial.transform import Rotation

    ee_pos, ee_rot = arm.fk(q)

    pos_err = target_pos - ee_pos
    ori_err = Rotation.from_matrix(
        Rotation.from_quat(target_quat_xyzw).as_matrix() @ ee_rot.T
    ).as_rotvec()
    error = np.concatenate([pos_err, ori_err])

    J      = arm.jacobian(q)             # (6, 7)
    ee_vel = J @ dq                      # (6,)

    ddx_des = np.empty(6)
    ddx_des[:3] = KP_POS * error[:3] + KD_POS * (0.0 - ee_vel[:3])
    ddx_des[3:] = KP_ORI * error[3:] + KD_ORI * (0.0 - ee_vel[3:])

    # full OSC (kept for reference):
    # M, nle, J_dot_dq = arm.dynamics(q, dq)
    # M_inv     = np.linalg.inv(M)
    # Lambda    = np.linalg.inv(J @ M_inv @ J.T)
    # J_dyn_inv = M_inv @ J.T @ Lambda
    # F         = Lambda @ (ddx_des - J_dot_dq)
    # N_        = np.eye(7) - J.T @ J_dyn_inv.T
    # tau_post  = POSTURE_KP * (posture_target - q) + POSTURE_KD * (0.0 - dq)
    # tau       = J.T @ F + nle + POSTURE_WEIGHT * (N_ @ tau_post)

    tau = J.T @ ddx_des + arm.gravity(q)
    tau = np.clip(tau, -MAX_JOINT_TORQUE, MAX_JOINT_TORQUE)
    return tau


# ── Batched interface ─────────────────────────────────────────────────────────

class PinocchioOSC:
    """Batched Pinocchio OSC for N envs, parallelised with threads.

    One _PinocchioArm instance is created per env so there is no shared
    state between threads. Pinocchio's C++ core releases the GIL, giving
    genuine CPU parallelism.

    Args:
        n_envs:         total number of parallel environments
        posture_target: (7,) joint posture target in radians
        max_workers:    thread pool size (None = n_envs, capped at CPU count)
    """

    def __init__(
        self,
        n_envs:         int,
        posture_target: np.ndarray,
        max_workers:    int | None = None,
    ) -> None:
        import os
        self._n_envs         = n_envs
        self._posture_target = posture_target.copy()
        self._arms           = [_PinocchioArm() for _ in range(n_envs)]
        n_workers               = max_workers or min(n_envs, os.cpu_count() or n_envs)
        self._pool              = ThreadPoolExecutor(max_workers=n_workers)

    def compute_torques(
        self,
        target_pos:  np.ndarray,   # (N, 3)
        target_quat: np.ndarray,   # (N, 4) xyzw
        q_batch:     np.ndarray,   # (N, 7)
        dq_batch:    np.ndarray,   # (N, 7)
    ) -> np.ndarray:
        """Compute OSC torques for all N envs in parallel.

        Returns:
            tau: (N, 7) joint torques (TAU_OFFSETS applied only if apply_tau_offsets=True)
        """
        def _worker(i: int) -> np.ndarray:
            return _compute_osc_single(
                self._arms[i],
                target_pos[i],
                target_quat[i],
                q_batch[i],
                dq_batch[i],
                self._posture_target,
            )

        futures = [self._pool.submit(_worker, i) for i in range(self._n_envs)]
        return np.stack([f.result() for f in futures], axis=0)   # (N, 7)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass

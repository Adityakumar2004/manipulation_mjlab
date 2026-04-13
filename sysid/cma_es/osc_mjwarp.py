"""Batched OSC implementation using mjwarp — mirrors osc.py from reach_osc.

All computation runs on GPU via mujoco_warp. Handles N envs in one shot,
or a contiguous slice of envs via env_start/env_end arguments.

Differences vs Pinocchio OSC (collect_sysid.py):
  - J_dot_dq term NOT included (same as reach_osc)
  - TAU_OFFSETS NOT applied
  - bias (gravity + Coriolis) read directly from sim data.qfrc_bias
  - Jacobian computed at a site point via mjwarp.jac()
"""

from __future__ import annotations

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp


class MjwarpOSC:
    """Batched OSC torque computation using mjwarp.

    Args:
        model_cpu:      MuJoCo CPU model
        model_warp:     mjwarp Model (GPU)
        data_warp:      mjwarp Data (GPU, nworld envs)
        arm_dof_ids:    list of 7 global DOF indices for arm joints
        site_id:        global site index for the EE frame (pinch_site)
        body_id:        body that owns the EE site
        device:         torch device string
        kp_pos:         position proportional gain
        kd_pos:         position derivative gain
        kp_ori:         orientation proportional gain
        kd_ori:         orientation derivative gain
        posture_weight: null-space posture weight (0 = disabled)
        posture_kp:     posture proportional gain
        posture_kd:     posture derivative gain
        posture_target: (7,) joint target for null-space (rad)
        max_torque:     (7,) per-joint torque clipping (None = no clip)
    """

    def __init__(
        self,
        model_cpu:      mujoco.MjModel,
        model_warp:     mjwarp.Model,
        data_warp:      mjwarp.Data,
        arm_dof_ids:    list[int],
        site_id:        int,
        body_id:        int,
        device:         str,
        kp_pos:         float = 50.0,
        kd_pos:         float = 2.0,
        kp_ori:         float = 10.0,
        kd_ori:         float = 2.0,
        posture_weight: float = 0.01,
        posture_kp:     float = 10.0,
        posture_kd:     float = 2.0,
        posture_target: torch.Tensor | None = None,
        max_torque:     torch.Tensor | None = None,
    ) -> None:
        self._model_warp = model_warp
        self._data_warp  = data_warp
        self._device     = device
        self._nworld     = data_warp.qpos.shape[0]
        self._nv         = model_cpu.nv
        self._site_id    = site_id
        self._body_id    = body_id

        self._dof_ids = torch.tensor(arm_dof_ids, dtype=torch.long, device=device)
        self._n       = len(arm_dof_ids)

        self.kp_pos         = kp_pos
        self.kd_pos         = kd_pos
        self.kp_ori         = kp_ori
        self.kd_ori         = kd_ori
        self.posture_weight = posture_weight
        self.posture_kp     = posture_kp
        self.posture_kd     = posture_kd
        self.max_torque     = max_torque

        if posture_target is None:
            self._posture_target = torch.zeros(self._nworld, self._n, device=device)
        else:
            self._posture_target = (
                posture_target.to(device).unsqueeze(0).expand(self._nworld, -1).clone()
            )

        # Pre-allocate warp Jacobian arrays (full nworld size)
        with wp.ScopedDevice(device):
            self._jacp_wp  = wp.zeros((self._nworld, 3, self._nv), dtype=float)
            self._jacr_wp  = wp.zeros((self._nworld, 3, self._nv), dtype=float)
            self._point_wp = wp.zeros(self._nworld, dtype=wp.vec3)
            self._body_wp  = wp.zeros(self._nworld, dtype=wp.int32)
            self._body_wp.fill_(self._body_id)

        self._jacp_t  = wp.to_torch(self._jacp_wp)              # (N, 3, nv)
        self._jacr_t  = wp.to_torch(self._jacr_wp)              # (N, 3, nv)
        self._point_t = wp.to_torch(self._point_wp).view(self._nworld, 3)

    # ── Public API ─────────────────────────────────────────────────────────────

    def compute_torques(
        self,
        target_pos:  torch.Tensor,      # (K, 3)  K = env_end - env_start
        target_quat: torch.Tensor,      # (K, 4)  wxyz
        env_start:   int = 0,
        env_end:     int | None = None,
    ) -> torch.Tensor:
        """Compute OSC joint torques for envs [env_start, env_end).

        Args:
            target_pos:  desired EE position (K, 3)
            target_quat: desired EE quaternion wxyz (K, 4)
            env_start:   first env index (default 0)
            env_end:     one-past-last env index (default = all envs)

        Returns:
            tau: (K, 7) joint torques
        """
        if env_end is None:
            env_end = self._nworld
        sl = slice(env_start, env_end)

        # ── Current EE pose from sim ──────────────────────────────────────────
        site_xpos = wp.to_torch(self._data_warp.site_xpos)        # (N, nsite, 3)
        site_xmat = wp.to_torch(self._data_warp.site_xmat)        # (N, nsite, 9)
        ee_pos  = site_xpos[sl, self._site_id, :]                 # (K, 3)
        ee_xmat = site_xmat[sl, self._site_id, :].view(-1, 3, 3)
        ee_quat = _quat_from_matrix(ee_xmat)                      # (K, 4) wxyz

        # ── Pose error ────────────────────────────────────────────────────────
        pos_err, rot_err = _compute_pose_error(ee_pos, ee_quat, target_pos, target_quat)

        # ── Jacobian (computed for all worlds, then sliced) ───────────────────
        self._point_t[sl] = ee_pos
        with wp.ScopedDevice(self._device):
            mjwarp.jac(
                self._model_warp, self._data_warp,
                self._jacp_wp, self._jacr_wp,
                self._point_wp, self._body_wp,
            )

        jacp = self._jacp_t[sl, :, self._dof_ids]   # (K, 3, 7)
        jacr = self._jacr_t[sl, :, self._dof_ids]   # (K, 3, 7)
        J    = torch.cat([jacp, jacr], dim=1)        # (K, 6, 7)

        # ── Joint state ───────────────────────────────────────────────────────
        qpos_full = wp.to_torch(self._data_warp.qpos)   # (N, nq)
        qvel_full = wp.to_torch(self._data_warp.qvel)   # (N, nv)
        q  = qpos_full[sl, self._dof_ids]               # (K, 7)
        qd = qvel_full[sl, self._dof_ids]               # (K, 7)

        # ── Task-space velocity ───────────────────────────────────────────────
        vel_pos = torch.einsum("bti,bi->bt", jacp, qd)  # (K, 3)
        vel_rot = torch.einsum("bti,bi->bt", jacr, qd)  # (K, 3)

        # ── Desired task-space acceleration ───────────────────────────────────
        ddx_des = torch.cat([
            self.kp_pos * pos_err - self.kd_pos * vel_pos,
            self.kp_ori * rot_err - self.kd_ori * vel_rot,
        ], dim=1)   # (K, 6)

        # ── Mass matrix M (K, 7, 7) via mjwarp.crb ───────────────────────────
        with wp.ScopedDevice(self._device):
            mjwarp.crb(self._model_warp, self._data_warp)
        M_full = wp.to_torch(self._data_warp.qM)              # (N, nv, nv)
        M = M_full[sl][:, self._dof_ids, :][:, :, self._dof_ids]
        M = 0.5 * (M + M.transpose(1, 2))                    # symmetrize

        # ── Task-space inertia Λ = (J M⁻¹ Jᵀ)⁻¹ ─────────────────────────────
        M_inv   = torch.linalg.inv(M)
        J_T     = J.transpose(1, 2)                                        # (K, 7, 6)
        JMinvJT = torch.bmm(J, torch.bmm(M_inv, J_T))                     # (K, 6, 6)
        JMinvJT = JMinvJT + 1e-4 * torch.eye(6, device=self._device)
        Lambda  = torch.linalg.inv(JMinvJT)                               # (K, 6, 6)

        # ── Dynamically consistent pseudo-inverse J† = M⁻¹ Jᵀ Λ ─────────────
        J_dyn_inv = torch.bmm(M_inv, torch.bmm(J_T, Lambda))              # (K, 7, 6)

        # ── Task torques τ_task = Jᵀ Λ ẍ_des ─────────────────────────────────
        F        = torch.bmm(Lambda, ddx_des.unsqueeze(-1)).squeeze(-1)    # (K, 6)
        tau_task = torch.bmm(J_T, F.unsqueeze(-1)).squeeze(-1)            # (K, 7)

        # ── Bias compensation (gravity + Coriolis from sim) ───────────────────
        bias_full = wp.to_torch(self._data_warp.qfrc_bias)   # (N, nv)
        bias      = bias_full[sl, self._dof_ids]             # (K, 7)

        tau = tau_task + bias

        # ── Null-space posture control ────────────────────────────────────────
        if self.posture_weight > 0:
            tau_posture = (
                self.posture_kp * (self._posture_target[sl] - q)
                + self.posture_kd * (-qd)
            )
            I_   = torch.eye(self._n, device=self._device).unsqueeze(0)
            N_   = I_ - torch.bmm(J_T, J_dyn_inv.transpose(1, 2))
            tau  = tau + self.posture_weight * torch.bmm(N_, tau_posture.unsqueeze(-1)).squeeze(-1)

        # ── Torque clipping ───────────────────────────────────────────────────
        if self.max_torque is not None:
            tau = torch.clamp(tau, -self.max_torque, self.max_torque)

        return tau   # (K, 7)


# ── Math helpers (GPU, torch) ─────────────────────────────────────────────────

def _quat_from_matrix(R: torch.Tensor) -> torch.Tensor:
    """Convert batch rotation matrices (N, 3, 3) → quaternions (N, 4) wxyz."""
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    qw = torch.sqrt(torch.clamp(1.0 + trace, min=1e-10)) / 2.0
    qx = (R[:, 2, 1] - R[:, 1, 2]) / (4.0 * qw + 1e-10)
    qy = (R[:, 0, 2] - R[:, 2, 0]) / (4.0 * qw + 1e-10)
    qz = (R[:, 1, 0] - R[:, 0, 1]) / (4.0 * qw + 1e-10)
    return torch.stack([qw, qx, qy, qz], dim=-1)


def _compute_pose_error(
    pos:         torch.Tensor,   # (N, 3) current
    quat:        torch.Tensor,   # (N, 4) current wxyz
    target_pos:  torch.Tensor,   # (N, 3)
    target_quat: torch.Tensor,   # (N, 4) wxyz
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (pos_error (N,3), rot_error axis-angle (N,3))."""
    pos_err = target_pos - pos

    # q_err = q_target * conjugate(q_cur)
    qw, qx, qy, qz = quat[:, 0],        quat[:, 1],        quat[:, 2],        quat[:, 3]
    tw, tx, ty, tz = target_quat[:, 0], target_quat[:, 1], target_quat[:, 2], target_quat[:, 3]

    ew =  tw*qw + tx*qx + ty*qy + tz*qz
    ex =  tx*qw - tw*qx + tz*qy - ty*qz
    ey =  ty*qw - tz*qx - tw*qy + tx*qz
    ez =  tz*qw + ty*qx - tx*qy - tw*qz

    # shortest path
    sign = torch.where(ew >= 0, torch.ones_like(ew), -torch.ones_like(ew))
    rot_err = 2.0 * torch.stack([ex * sign, ey * sign, ez * sign], dim=-1)

    return pos_err, rot_err

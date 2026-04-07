"""Kinova Gen3 reach task — osc_reach_4 (multi-regime sampling, no curriculum).

Usage (run from repo root):
    uv run python src/kinova_tasks/tasks/osc_reach_4.py train
    uv run python src/kinova_tasks/tasks/osc_reach_4.py train --agent.experiment_name my_run --agent.wandb_project mjlab-kinova-tasks-torque
    uv run python src/kinova_tasks/tasks/osc_reach_4.py play --checkpoint-file logs/rsl_rl/<experiment_name>/<timestamp>/model_100.pt
    uv run python src/kinova_tasks/tasks/osc_reach_4.py keyboard
    uv run python src/kinova_tasks/tasks/osc_reach_4.py keyboard --viewer viser

Sampling strategy (no curriculum):
  - Reset: robot starts at q_init + small_delta (uniform ±joint_offset_range per joint)
  - Command: q_target = q_init + small_delta (independent sample), FK gives target EE pose
    → target is always kinematically reachable by construction (no IK needed)
  - Command resample time: short (3 s) since targets are close to start config

Observations:
  Actor  (26D): joint_pos(7) + joint_vel(7) + ee_to_target(6) + last_action(6)
  Critic (33D): actor obs + target_joint_pos(7)  [privileged — target q used for FK]
"""

from __future__ import annotations

import math as _math
from dataclasses import dataclass
import numpy as np
import mujoco
import torch

from kinova_tasks.assets.kinova_gen3.kinova_constants import (
    get_kinova_no_gripper_robot_cfg,
    KINOVA_GEN3_NO_GRIPPER_XML,
)
from kinova_tasks.tasks.base_rl_cfg import kinova_ppo_runner_cfg
from kinova_tasks.tasks.actions.osc import OperationalSpaceActionCfg
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
import mjlab.envs.mdp as mdp
from mjlab.utils.lab_api.math import (
    compute_pose_error,
    matrix_from_quat,
    normalize,
    quat_from_angle_axis,
    quat_mul,
    sample_uniform,
)
from mjlab.viewer import ViewerConfig

from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer.debug_visualizer import DebugVisualizer


_TARGET_FRAME_COLORS = (
    (1.0, 0.4, 0.4),  # X — coral red
    (0.4, 1.0, 0.4),  # Y — light green
    (0.4, 0.4, 1.0),  # Z — light blue
)

# Default joint positions for Kinova Gen3 no-gripper (radians)
_Q_INIT = torch.tensor([
    0.0,              # joint_1   0°
    0.3490658504,     # joint_2   20°
    0.0,              # joint_3   0°
    1.7453292519,     # joint_4   100°
    0.0,              # joint_5   0°
    -0.5235987756,    # joint_6  -30°
    -1.5707963268,    # joint_7  -90°
], dtype=torch.float32)

# Soft joint limits (90% of hard limits), radians — used to clamp sampled configs
_JOINT_SOFT_LO = torch.tensor([
    -6.283 * 0.9, -2.240 * 0.9, -6.283 * 0.9,
    -2.570 * 0.9, -6.283 * 0.9, -2.090 * 0.9, -6.283 * 0.9,
], dtype=torch.float32)
_JOINT_SOFT_HI = torch.tensor([
    6.283 * 0.9, 2.240 * 0.9, 6.283 * 0.9,
    2.570 * 0.9, 6.283 * 0.9, 2.090 * 0.9, 6.283 * 0.9,
], dtype=torch.float32)


# ---------------------------------------------------------------------------
# FK helper (CPU, batched via loop — only called at resample, not every step)
# ---------------------------------------------------------------------------

def _build_mujoco_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the no-gripper MuJoCo model once for FK queries."""
    model = mujoco.MjModel.from_xml_path(str(KINOVA_GEN3_NO_GRIPPER_XML))
    data = mujoco.MjData(model)
    return model, data


_MJ_MODEL: mujoco.MjModel | None = None
_MJ_DATA: mujoco.MjData | None = None
_MJ_SITE_ID: int | None = None


def _get_fk_handles() -> tuple[mujoco.MjModel, mujoco.MjData, int]:
    global _MJ_MODEL, _MJ_DATA, _MJ_SITE_ID
    if _MJ_MODEL is None:
        _MJ_MODEL, _MJ_DATA = _build_mujoco_model()
        _MJ_SITE_ID = mujoco.mj_name2id(_MJ_MODEL, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
    return _MJ_MODEL, _MJ_DATA, _MJ_SITE_ID


def fk_batch(joint_configs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FK for a batch of 7-DOF joint configs (CPU).

    Args:
        joint_configs: (N, 7) tensor of joint positions in radians.

    Returns:
        positions:   (N, 3) EE site positions.
        quaternions: (N, 4) EE site quaternions (w, x, y, z).
    """
    model, data, site_id = _get_fk_handles()
    n = joint_configs.shape[0]
    q_np = joint_configs.cpu().numpy()

    positions = np.zeros((n, 3), dtype=np.float32)
    quaternions = np.zeros((n, 4), dtype=np.float32)
    quat_buf = np.zeros(4, dtype=np.float64)

    for i in range(n):
        data.qpos[:7] = q_np[i]
        mujoco.mj_kinematics(model, data)
        positions[i] = data.site_xpos[site_id]
        mujoco.mju_mat2Quat(quat_buf, data.site_xmat[site_id].flatten())
        quaternions[i] = quat_buf.astype(np.float32)

    device = joint_configs.device
    return torch.from_numpy(positions).to(device), torch.from_numpy(quaternions).to(device)


# ---------------------------------------------------------------------------
# FK-based reach pose command
# ---------------------------------------------------------------------------

class ReachPoseCommand(CommandTerm):
    """Samples target EE pose using one of N regimes.

    The case index per env is written by the coupled reset event
    (reset_joints_coupled) BEFORE _resample_command runs, so both
    the robot reset and the command sample use the same case.

    Implemented cases:
      1 — small sphere around reset EE pos, small ori delta
      2 — large base angle: reset random, command has joint_1 full range + small offset on joints 2-7 → FK
      3 — large wrist angles: reset random, command has joints 5,6,7 full soft range + small offset on joints 1-4 → FK
      5 — fully random: reset random, command random within soft limits → FK
    """

    cfg: ReachPoseCommandCfg

    def __init__(self, cfg: ReachPoseCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)

        robot: Entity = env.scene[cfg.entity_name]
        self._site_ids = robot.find_sites(cfg.site_name)[0]

        self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.target_quat[:, 0] = 1.0  # identity quaternion

        # case_idx[i] holds which case was selected for env i at last reset.
        # -1 = uninitialised (will be set by reset_joints_coupled before first resample).
        self.case_idx = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """Concatenated [target_pos(3), target_quat(4)], shape (B, 7)."""
        return torch.cat([self.target_pos, self.target_quat], dim=-1)

    # ------------------------------------------------------------------
    # Dispatcher — reads case_idx set by the coupled reset event
    # ------------------------------------------------------------------

    _CASE_FNS = {
        1: "_case1_sphere_around_ee",
        2: "_case2_large_base_angle",
        3: "_case3_large_wrist_angles",
        5: "_case5_random",
    }

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        for case_id, fn_name in self._CASE_FNS.items():
            mask = env_ids[self.case_idx[env_ids] == case_id]
            if len(mask) > 0:
                getattr(self, fn_name)(mask)

    # ------------------------------------------------------------------
    # Case 1: small sphere around reset EE pos + small ori delta
    # Reset: q_init + small offset (joint_offset_range_c1)
    # ------------------------------------------------------------------

    def _case1_sphere_around_ee(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        robot: Entity = self._env.scene[self.cfg.entity_name]

        # site_pos_w is stale — use FK on fresh joint_pos written by the reset event
        joint_positions = robot.data.joint_pos[env_ids]   # (n, 7) — fresh post-reset
        ee_pos, ee_quat = fk_batch(joint_positions)        # (n, 3), (n, 4)

        # Position: uniform sphere volume (cube-root trick, rejection-free)
        R = self.cfg.sphere_radius                         # metres
        direction = torch.randn((n, 3), device=self.device)
        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        r = R * torch.rand((n, 1), device=self.device).pow(1.0 / 3.0)
        self.target_pos[env_ids] = ee_pos + r * direction

        # Orientation: random rotation ≤ max_ori_angle applied to reset EE quat
        rand_axis  = torch.randn((n, 3), device=self.device)
        rand_axis  = rand_axis / (rand_axis.norm(dim=-1, keepdim=True) + 1e-8)
        rand_angle = torch.rand((n,), device=self.device) * self.cfg.max_ori_angle  # radians
        delta_quat = quat_from_angle_axis(rand_angle, rand_axis)
        self.target_quat[env_ids] = normalize(quat_mul(delta_quat, ee_quat))

    # ------------------------------------------------------------------
    # Case 2: large base angle command
    # Reset: q_init + small offset on all joints
    # Command: q_init + small offset on joints 2-7, joint_1 sampled full range
    # ------------------------------------------------------------------

    def _case2_large_base_angle(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        r = self.cfg.joint_offset_range_small      # radians — small offset for joints 2-7
        soft_lo = _JOINT_SOFT_LO.to(self.device)
        soft_hi = _JOINT_SOFT_HI.to(self.device)
        q_init  = _Q_INIT.to(self.device)

        # Small offset on all joints first
        delta = sample_uniform(
            torch.full((7,), -r, device=self.device),
            torch.full((7,),  r, device=self.device),
            (n, 7),
            device=self.device,
        )
        q_target = torch.clamp(q_init.unsqueeze(0) + delta, soft_lo, soft_hi)

        # Override joint_1 (index 0) with full-range sample
        q_target[:, 0] = sample_uniform(
            soft_lo[0:1], soft_hi[0:1], (n, 1), device=self.device
        ).squeeze(1)

        ee_pos, ee_quat = fk_batch(q_target)
        self.target_pos[env_ids] = ee_pos
        self.target_quat[env_ids] = ee_quat

    # ------------------------------------------------------------------
    # Case 3: large wrist angle command
    # Reset: q_init + small offset on all joints
    # Command: q_init + small offset on joints 1-4, joints 5-7 sampled full soft range
    # ------------------------------------------------------------------

    def _case3_large_wrist_angles(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        r = self.cfg.joint_offset_range_small      # radians — small offset for joints 1-4
        soft_lo = _JOINT_SOFT_LO.to(self.device)
        soft_hi = _JOINT_SOFT_HI.to(self.device)
        q_init  = _Q_INIT.to(self.device)

        # Small offset on all joints first
        delta = sample_uniform(
            torch.full((7,), -r, device=self.device),
            torch.full((7,),  r, device=self.device),
            (n, 7),
            device=self.device,
        )
        q_target = torch.clamp(q_init.unsqueeze(0) + delta, soft_lo, soft_hi)

        # Override joints 5,6,7 (indices 4,5,6) with full soft-range samples
        q_target[:, 4:7] = sample_uniform(
            soft_lo[4:7], soft_hi[4:7], (n, 3), device=self.device
        )

        ee_pos, ee_quat = fk_batch(q_target)
        self.target_pos[env_ids] = ee_pos
        self.target_quat[env_ids] = ee_quat

    # ------------------------------------------------------------------
    # Case 5: fully random — sample random q_target within soft limits → FK
    # Reset: fully random joint config within soft limits
    # ------------------------------------------------------------------

    def _case5_random(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        soft_lo = _JOINT_SOFT_LO.to(self.device)
        soft_hi = _JOINT_SOFT_HI.to(self.device)

        # Sample random target joint config within soft limits
        q_target = sample_uniform(soft_lo, soft_hi, (n, 7), device=self.device)
        ee_pos, ee_quat = fk_batch(q_target)    

        self.target_pos[env_ids] = ee_pos
        self.target_quat[env_ids] = ee_quat

    # ------------------------------------------------------------------

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass  # Static between resamples.

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        env_indices = visualizer.get_env_indices(self._env.num_envs)
        if not env_indices:
            return
        for i in env_indices:
            tgt_pos = self.target_pos[i]
            tgt_quat = self.target_quat[i]
            tgt_rotm = matrix_from_quat(tgt_quat.unsqueeze(0)).squeeze(0).cpu().numpy()
            visualizer.add_frame(
                position=tgt_pos.cpu().numpy(),
                rotation_matrix=tgt_rotm,
                scale=0.12,
                label=f"target_frame_{i}",
                axis_colors=_TARGET_FRAME_COLORS,
            )


@dataclass(kw_only=True)
class ReachPoseCommandCfg(CommandTermCfg):
    """Configuration for multi-regime reach pose command."""

    entity_name: str = "robot"
    site_name: str = "pinch_site"
    # Case 1 params
    sphere_radius: float = 0.05      # metres — radius of sphere around current EE pos
    max_ori_angle: float = 0.35      # radians (~20°) — max orientation delta from current EE quat
    # Cases 2 & 3 params — small per-joint offset applied to joints not being varied
    joint_offset_range_small: float = 0.35   # radians (~20°)

    def build(self, env: ManagerBasedRlEnv) -> ReachPoseCommand:
        return ReachPoseCommand(self, env)


# ---------------------------------------------------------------------------
# Custom event: reset joints near q_init
# ---------------------------------------------------------------------------


def reset_joints_coupled(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    entity_name: str = "robot",
    command_name: str = "reach_pose",
    joint_offset_range_c1: float = 0.35,   # radians (~20°) — used by case 1
    active_cases: tuple[int, ...] = (1, 5),
) -> None:
    """Coupled reset: pick a case per env, reset joints accordingly, store case_idx.

    Case 1: q_init + Uniform(-joint_offset_range_c1, +joint_offset_range_c1) [rad]
    Cases 2, 3, 5: Uniform(soft_lo, soft_hi) — fully random within soft joint limits

    The chosen case_idx is stored in the command term so _resample_command
    uses the matching command sampling strategy.
    """
    robot: Entity = env.scene[entity_name]
    cmd: ReachPoseCommand = env.command_manager.get_term(command_name)  # type: ignore
    n = len(env_ids)
    device = robot.data.joint_pos.device

    q_init  = _Q_INIT.to(device)
    soft_lo = _JOINT_SOFT_LO.to(device)
    soft_hi = _JOINT_SOFT_HI.to(device)

    # Pick a case uniformly for each env
    cases_tensor = torch.tensor(active_cases, device=device)
    rand_idx = torch.randint(len(active_cases), (n,), device=device)
    chosen = cases_tensor[rand_idx]           # (n,) — actual case numbers
    cmd.case_idx[env_ids] = chosen

    joint_pos = torch.zeros(n, 7, device=device)

    # Case 1: small offset around q_init
    mask1 = chosen == 1
    if mask1.any():
        delta = sample_uniform(
            torch.full((7,), -joint_offset_range_c1, device=device),
            torch.full((7,),  joint_offset_range_c1, device=device),
            (mask1.sum().item(), 7),
            device=device,
        )
        joint_pos[mask1] = torch.clamp(q_init.unsqueeze(0) + delta, soft_lo, soft_hi)

    # Cases 2, 3, 5: fully random within soft limits
    mask235 = (chosen == 2) | (chosen == 3) | (chosen == 5)
    if mask235.any():
        joint_pos[mask235] = sample_uniform(soft_lo, soft_hi, (mask235.sum().item(), 7), device=device)

    joint_vel = torch.zeros_like(joint_pos)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


# ---------------------------------------------------------------------------
# Custom MDP functions
# ---------------------------------------------------------------------------


def _get_reach_command(env: ManagerBasedRlEnv, command_name: str) -> ReachPoseCommand:
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, ReachPoseCommand), (
        f"Expected ReachPoseCommand for '{command_name}', got {type(term)}"
    )
    return term


def joint_pos(env: ManagerBasedRlEnv, entity_name: str = "robot") -> torch.Tensor:
    """Absolute joint positions (rad)."""
    robot: Entity = env.scene[entity_name]
    return robot.data.joint_pos


def joint_vel(env: ManagerBasedRlEnv, entity_name: str = "robot") -> torch.Tensor:
    """Absolute joint velocities (rad/s)."""
    robot: Entity = env.scene[entity_name]
    return robot.data.joint_vel


def ee_to_target(
    env: ManagerBasedRlEnv,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
) -> torch.Tensor:
    """6D error [pos_error(3), rot_error_axis_angle(3)] from EE to target."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    pos_err, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    return torch.cat([pos_err, rot_err], dim=-1)


def ee_pos_error(
    env: ManagerBasedRlEnv,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
) -> torch.Tensor:
    """Euclidean distance (m) from EE to target position."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    return torch.norm(ee_pos - cmd.target_pos, dim=-1)


def ee_ori_error(
    env: ManagerBasedRlEnv,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
) -> torch.Tensor:
    """Orientation error magnitude (rad) from EE to target orientation."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    _, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    return torch.norm(rot_err, dim=-1)


def ee_lin_vel(
    env: ManagerBasedRlEnv,
    entity_name: str = "robot",
    site_name: str = "pinch_site",
) -> torch.Tensor:
    """Linear speed (m/s) of the end-effector site."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    return torch.norm(robot.data.site_lin_vel_w[:, site_ids].squeeze(1), dim=-1)


def pos_success(
    env: ManagerBasedRlEnv,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    pos_threshold: float = 0.02,
) -> torch.Tensor:
    """Binary: EE within pos_threshold (m) of target position."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    return (torch.norm(ee_pos - cmd.target_pos, dim=-1) < pos_threshold).float()


def pose_success(
    env: ManagerBasedRlEnv,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    pos_threshold: float = 0.02,
    ori_threshold: float = 0.1,
) -> torch.Tensor:
    """Binary: EE within pos_threshold AND ori_threshold of target pose."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    pos_err, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    pos_ok = torch.norm(pos_err, dim=-1) < pos_threshold
    ori_ok = torch.norm(rot_err, dim=-1) < ori_threshold
    return (pos_ok & ori_ok).float()


def ori_success(
    env: ManagerBasedRlEnv,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    ori_threshold: float = 0.1,
) -> torch.Tensor:
    """Binary: EE orientation within ori_threshold (rad) of target."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    _, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    return (torch.norm(rot_err, dim=-1) < ori_threshold).float()


def pos_success_per_case(
    env: ManagerBasedRlEnv,
    case_id: int,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    pos_threshold: float = 0.02,
) -> torch.Tensor:
    """True position success rate for envs on `case_id`.

    Computes mean only over envs running this case, then broadcasts that
    scalar to all envs so the metrics manager's outer mean preserves it.
    Returns 0 if no envs are currently on this case.
    """
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    success = (torch.norm(ee_pos - cmd.target_pos, dim=-1) < pos_threshold).float()
    mask = cmd.case_idx == case_id
    if not mask.any():
        return torch.zeros(env.num_envs, device=env.device)
    true_rate = success[mask].mean()
    return torch.full((env.num_envs,), true_rate.item(), device=env.device)


def pose_success_per_case(
    env: ManagerBasedRlEnv,
    case_id: int,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    pos_threshold: float = 0.02,
    ori_threshold: float = 0.1,
) -> torch.Tensor:
    """True pose success rate for envs on `case_id`.

    Computes mean only over envs running this case, then broadcasts that
    scalar to all envs so the metrics manager's outer mean preserves it.
    Returns 0 if no envs are currently on this case.
    """
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    pos_err, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    success = ((torch.norm(pos_err, dim=-1) < pos_threshold) &
               (torch.norm(rot_err, dim=-1) < ori_threshold)).float()
    mask = cmd.case_idx == case_id
    if not mask.any():
        return torch.zeros(env.num_envs, device=env.device)
    true_rate = success[mask].mean()
    return torch.full((env.num_envs,), true_rate.item(), device=env.device)


def ori_success_per_case(
    env: ManagerBasedRlEnv,
    case_id: int,
    command_name: str = "reach_pose",
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    ori_threshold: float = 0.1,
) -> torch.Tensor:
    """True orientation success rate for envs on `case_id`."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    _, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    success = (torch.norm(rot_err, dim=-1) < ori_threshold).float()
    mask = cmd.case_idx == case_id
    if not mask.any():
        return torch.zeros(env.num_envs, device=env.device)
    true_rate = success[mask].mean()
    return torch.full((env.num_envs,), true_rate.item(), device=env.device)


# ---------------------------------------------------------------------------
# Action penalty helpers
# ---------------------------------------------------------------------------


def action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize large actions using L2 squared norm."""
    return torch.sum(torch.square(env.action_manager.action), dim=-1)


# ---------------------------------------------------------------------------
# Reward terms
# ---------------------------------------------------------------------------


class reach_reward:
    """Gaussian position reach reward with debug visualisation."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self._env = env
        self._entity_name: str = cfg.params.get("entity_name", "robot")
        self._site_name: str = cfg.params.get("site_name", "pinch_site")
        self._command_name: str = cfg.params.get("command_name", "reach_pose")
        self._delta_pos_scale: float = env.action_manager._terms["osc_pose"].cfg.delta_pos_scale
        self._debug_vis_enabled: bool = True

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        std: float = 0.1,
        entity_name: str = "robot",
        site_name: str = "pinch_site",
        command_name: str = "reach_pose",
    ) -> torch.Tensor:
        robot: Entity = env.scene[entity_name]
        site_ids = robot.find_sites(site_name)[0]
        ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
        cmd = _get_reach_command(env, command_name)
        dist_sq = torch.sum(torch.square(ee_pos - cmd.target_pos), dim=-1)
        return torch.exp(-dist_sq / (std ** 2))

    def reset(self, env_ids: torch.Tensor) -> None:
        pass

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        env = self._env
        env_indices = list(visualizer.get_env_indices(env.num_envs))
        if not env_indices:
            return
        robot: Entity = env.scene[self._entity_name]
        site_ids = robot.find_sites(self._site_name)[0]
        last_action = env.action_manager.action

        for i in env_indices:
            ee_pos = robot.data.site_pos_w[i, site_ids].squeeze(0)
            ee_quat = robot.data.site_quat_w[i, site_ids].squeeze(0)
            ee_rotm = matrix_from_quat(ee_quat.unsqueeze(0)).squeeze(0).cpu().numpy()
            visualizer.add_frame(
                position=ee_pos.cpu().numpy(),
                rotation_matrix=ee_rotm,
                scale=0.12,
                label=f"ee_frame_{i}",
            )
            delta_pos = last_action[i, :3] * self._delta_pos_scale
            arrow_end = (ee_pos + delta_pos).cpu().numpy()
            visualizer.add_arrow(
                start=ee_pos.cpu().numpy(),
                end=arrow_end,
                color=(1.0, 0.8, 0.0, 1.0),
                width=0.01,
                label=f"action_arrow_{i}",
            )


def gated_ori_reward(
    env: ManagerBasedRlEnv,
    pos_std: float = 0.3,
    ori_std: float = 1.0,
    entity_name: str = "robot",
    site_name: str = "pinch_site",
    command_name: str = "reach_pose",
) -> torch.Tensor:
    """Orientation reward gated by position proximity: reach * (1 + ori)."""
    robot: Entity = env.scene[entity_name]
    site_ids = robot.find_sites(site_name)[0]
    ee_pos = robot.data.site_pos_w[:, site_ids].squeeze(1)
    ee_quat = robot.data.site_quat_w[:, site_ids].squeeze(1)
    cmd = _get_reach_command(env, command_name)
    dist_sq = torch.sum(torch.square(ee_pos - cmd.target_pos), dim=-1)
    reach = torch.exp(-dist_sq / (pos_std ** 2))
    _, rot_err = compute_pose_error(ee_pos, ee_quat, cmd.target_pos, cmd.target_quat)
    rot_sq = torch.sum(torch.square(rot_err), dim=-1)
    ori = torch.exp(-rot_sq / (ori_std ** 2))
    # return reach * (1.0 + ori)
    return ori 


# ---------------------------------------------------------------------------
# Debug metrics
# ---------------------------------------------------------------------------
# def printing_mtrics(env: ManagerBasedRlEnv):
#     print()

# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------


def kinova_reach_osc_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Kinova Gen3 reach task — Case 1: sphere around current EE.

    Command target: uniform sphere (5 cm radius) around current EE pos + small ori delta.
    Reset: robot starts at q_init + small joint offset (±20° per joint).
    Episode length: 6 s, resample every 3 s.

    Observations (26D): joint_pos(7) + joint_vel(7) + ee_to_target(6) + last_action(6)
    """
    _RESAMPLE_TIME = 4.0

    actor_terms = {
        "joint_pos": ObservationTermCfg(func=joint_pos),
        "joint_vel": ObservationTermCfg(func=joint_vel),
        "ee_to_target": ObservationTermCfg(
            func=ee_to_target,
            params={"command_name": "reach_pose"},
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    actions = {
        "osc_pose": OperationalSpaceActionCfg(
            entity_name="robot",
            actuator_names=("joint_.*",),
            frame_name="pinch_site",
            frame_type="site",
            use_relative_mode=True,
            delta_pos_scale=0.02,
            delta_ori_scale=0.02,
            position_weight=1.0,
            orientation_weight=1.0,
            kp_pos=50.0,
            kd_pos=10.0,
            kp_ori=50.0,
            kd_ori=10.0,
            max_torque=[39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0],
            posture_weight=0.0,
            posture_kp=10.0,
            posture_kd=2.0,
        ),
    }

    commands = {
        "reach_pose": ReachPoseCommandCfg(
            resampling_time_range=(_RESAMPLE_TIME, _RESAMPLE_TIME),
            debug_vis=True,
            sphere_radius=0.1,       # metres
            max_ori_angle=35 * 3.14159 / 180,       # radians (~35°) used by case 1
            joint_offset_range_small = 0.35,  # radians (~20°) — used by cases 2,3
        ),
    }

    events = {
        "reset_robot_joints": EventTermCfg(
            func=reset_joints_coupled,
            mode="reset",
            params={
                "entity_name": "robot",
                "command_name": "reach_pose",
                "joint_offset_range_c1": 0.35,   # radians (~20°) for case 1
                "active_cases": (1,),
            },
        ),
    }

    rewards = {
        "reach": RewardTermCfg(
            func=reach_reward,
            weight=1.0,
            params={"std": 0.3, "command_name": "reach_pose"},
        ),
        "reach_precise": RewardTermCfg(
            func=reach_reward,
            weight=1.0,
            params={"std": 0.05, "command_name": "reach_pose"},
        ),
        "ori": RewardTermCfg(
            func=gated_ori_reward,
            weight=1.0,
            params={"pos_std": 0.3, "ori_std": 0.4, "command_name": "reach_pose"},
        ),
        "ori_precise": RewardTermCfg(
            func=gated_ori_reward,
            weight=1.0,
            params={"pos_std": 0.3, "ori_std": 0.1, "command_name": "reach_pose"},
        ),
        "action_l2": RewardTermCfg(
            func=action_l2,
            weight=-0.01,
        ),
        "action_rate_l2": RewardTermCfg(
            func=mdp.action_rate_l2,
            weight=-0.01,
        ),
        "action_acc_l2": RewardTermCfg(
            func=mdp.action_acc_l2,
            weight=-0.001,
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "nan_detection": TerminationTermCfg(func=mdp.nan_detection, time_out=False),
    }

    metrics = {
        "pos_error": MetricsTermCfg(
            func=ee_pos_error,
            params={"command_name": "reach_pose"},
        ),
        "ori_error": MetricsTermCfg(
            func=ee_ori_error,
            params={"command_name": "reach_pose"},
        ),
        "pos_success": MetricsTermCfg(
            func=pos_success,
            params={"command_name": "reach_pose"},
        ),
        "ori_success": MetricsTermCfg(
            func=ori_success,
            params={"command_name": "reach_pose"},
        ),
        "pose_success": MetricsTermCfg(
            func=pose_success,
            params={"command_name": "reach_pose"},
        ),
        # Per-case position success
        "pos_success_c1": MetricsTermCfg(
            func=pos_success_per_case,
            params={"case_id": 1, "command_name": "reach_pose"},
        ),
        "pos_success_c2": MetricsTermCfg(
            func=pos_success_per_case,
            params={"case_id": 2, "command_name": "reach_pose"},
        ),
        "pos_success_c3": MetricsTermCfg(
            func=pos_success_per_case,
            params={"case_id": 3, "command_name": "reach_pose"},
        ),
        "pos_success_c5": MetricsTermCfg(
            func=pos_success_per_case,
            params={"case_id": 5, "command_name": "reach_pose"},
        ),
        # Per-case pose success
        "pose_success_c1": MetricsTermCfg(
            func=pose_success_per_case,
            params={"case_id": 1, "command_name": "reach_pose"},
        ),
        "pose_success_c2": MetricsTermCfg(
            func=pose_success_per_case,
            params={"case_id": 2, "command_name": "reach_pose"},
        ),
        "pose_success_c3": MetricsTermCfg(
            func=pose_success_per_case,
            params={"case_id": 3, "command_name": "reach_pose"},
        ),
        "pose_success_c5": MetricsTermCfg(
            func=pose_success_per_case,
            params={"case_id": 5, "command_name": "reach_pose"},
        ),
        # Per-case orientation success
        "ori_success_c1": MetricsTermCfg(
            func=ori_success_per_case,
            params={"case_id": 1, "command_name": "reach_pose"},
        ),
        "ori_success_c2": MetricsTermCfg(
            func=ori_success_per_case,
            params={"case_id": 2, "command_name": "reach_pose"},
        ),
        "ori_success_c3": MetricsTermCfg(
            func=ori_success_per_case,
            params={"case_id": 3, "command_name": "reach_pose"},
        ),
        "ori_success_c5": MetricsTermCfg(
            func=ori_success_per_case,
            params={"case_id": 5, "command_name": "reach_pose"},
        ),
        "ee_lin_vel": MetricsTermCfg(func=ee_lin_vel),
        "action_l2": MetricsTermCfg(func=action_l2),
        "action_rate_l2": MetricsTermCfg(func=mdp.action_rate_l2),
        "action_acc_l2": MetricsTermCfg(func=mdp.action_acc_l2),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=1,
            env_spacing=1.5,
            entities={"robot": get_kinova_no_gripper_robot_cfg()},
        ),
        observations={
            "actor": ObservationGroupCfg(actor_terms, enable_corruption=False),
            "critic": ObservationGroupCfg(actor_terms, enable_corruption=False),
        },
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum={},
        metrics=metrics,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base_link",
            distance=1.5,
            elevation=-5.0,
            azimuth=120.0,
        ),
        sim=SimulationCfg(
            mujoco=MujocoCfg(
                timestep=0.002,
                iterations=4,
                ls_iterations=10,
            ),
        ),
        decimation=50,          # policy at 10 Hz
        episode_length_s=12.0,   # short episodes — targets are close
    )

    if play:
        cfg.episode_length_s = 10.0
        cfg.observations["actor"].enable_corruption = False
        cfg.observations["critic"].enable_corruption = False

    return cfg


def kinova_reach_osc_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    """PPO config for Regime 1 FK-reach task."""
    return kinova_ppo_runner_cfg(experiment_name="kinova_reach_osc_r1")


if __name__ == "__main__":
    import sys
    import tyro
    import mjlab
    from mjlab.tasks.registry import register_mjlab_task
    from kinova_tasks.tasks.rl.runner import KinovaOnPolicyRunner

    _TASK_ID = "Mjlab-Reach-Osc-Kinova-4"
    register_mjlab_task(
        task_id=_TASK_ID,
        env_cfg=kinova_reach_osc_env_cfg(),
        play_env_cfg=kinova_reach_osc_env_cfg(play=True),
        rl_cfg=kinova_reach_osc_ppo_cfg(),
        runner_cls=KinovaOnPolicyRunner,
    )

    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    remaining = sys.argv[2:]

    if mode == "play":
        from mjlab.scripts.play import PlayConfig, run_play
        from mjlab.tasks.registry import _REGISTRY
        _REGISTRY[_TASK_ID].play_env_cfg.episode_length_s = 1e9
        _REGISTRY[_TASK_ID].play_env_cfg.terminations = {}
        cfg = tyro.cli(PlayConfig, args=remaining, config=mjlab.TYRO_FLAGS)
        run_play(_TASK_ID, cfg)
    elif mode == "keyboard":
        # Manually drive the EE with keyboard to verify the env looks correct.
        # Keys: W/S=+X/-X  A/D=+Y/-Y  Q/E=+Z/-Z  I/K=roll  J/L=pitch  U/O=yaw
        from kinova_tasks.play_keyboard import _run_keyboard
        from mjlab.tasks.registry import _REGISTRY
        _REGISTRY[_TASK_ID].play_env_cfg.episode_length_s = 1e9
        _REGISTRY[_TASK_ID].play_env_cfg.terminations = {}
        _run_keyboard(_TASK_ID, remaining)
    elif mode == "train":
        from mjlab.scripts.train import TrainConfig, launch_training
        # Tell the runner which file to upload to wandb
        KinovaOnPolicyRunner.task_file = __file__
        cfg = tyro.cli(
            TrainConfig,
            default=TrainConfig(env=kinova_reach_osc_env_cfg(), agent=kinova_reach_osc_ppo_cfg()),
            args=remaining,
            config=mjlab.TYRO_FLAGS,
        )
        launch_training(_TASK_ID, cfg)
    else:
        print(f"Unknown mode '{mode}'. Use 'train', 'play', or 'keyboard'.")
        sys.exit(1)

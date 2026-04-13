"""CMA-ES system identification for Kinova Gen3 joint parameters.

Estimates per-joint frictionloss, armature, and damping by minimizing
joint-position MSE between closed-loop sim replay and real hardware logs.

Pipeline:
  1. Load real logs from sysid/logs/exp*/real.npz
  2. Resample each log onto a uniform 500 Hz grid
     (linear interp for q/tgt_pos, SLERP for tgt_quat)
  3. CMA-ES outer loop:
       a. Sample population of candidates  (pop_size = num_envs)
       b. Divide envs evenly across experiments so every exp contributes equally
       c. Reset sim to q0, replay logged tgt_pos/tgt_quat through OSC,
          accumulate MSE(sim_q, real_q) per env
       d. Score per candidate = mean MSE across experiments
       e. Tell CMA-ES scores, repeat
  4. Save best parameters

Parameters optimised (21 total):
    frictionloss[0..6], armature[0..6], damping[0..6]  — one per arm joint

OSC backends (--osc-backend):
    mjwarp     — fully GPU-batched, no J_dot_dq, no TAU_OFFSETS  (fast)
    pinocchio  — CPU-threaded, includes J_dot_dq + TAU_OFFSETS   (exact match to hardware)

Run (must be executed from sysid/ directory):
    cd sysid/
    python cma_es/run_cmaes.py --logs-dir logs --num-envs 63 --max-iter 200
    python cma_es/run_cmaes.py --logs-dir logs --num-envs 63 --max-iter 200 --osc-backend pinocchio
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))

from mjlab.sim.randomization import expand_model_fields

# ── constants ─────────────────────────────────────────────────────────────────
_SYSID_DIR  = Path(__file__).parent.parent
_ASSETS_DIR = _SYSID_DIR.parent / "src/kinova_tasks/assets/kinova_gen3"
_TORQUE_XML = _ASSETS_DIR / "xmls" / "gen3_gripper_torque.xml"
_MESH_DIR   = _ASSETS_DIR / "xmls" / "assets"

PHYSICS_DT      = 0.002
ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
N_ARM_JOINTS    = 7
N_PARAMS        = N_ARM_JOINTS * 3   # frictionloss, armature, damping

HOME_DEG = np.array([0.0, 30.0, 0.0, 90.0, 0.0, 60.0, -90.0])

MAX_JOINT_TORQUE = np.array([39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0])
TAU_OFFSETS      = np.array([0.0,  0.0, -0.5,  0.0,  0.0, 1.0, 0.0])

KP_POS, KD_POS         = 50.0, 2.0
KP_ORI, KD_ORI         = 10.0, 2.0
POSTURE_KP, POSTURE_KD = 10.0, 2.0
POSTURE_WEIGHT         = 0.01

# CMA-ES parameter bounds [lo, hi] for each of the 21 params
# order: frictionloss[0..6], armature[0..6], damping[0..6]
PARAM_BOUNDS = np.array([
    # frictionloss — joints 1-4 large, joints 5-7 small wrist
    [0.0,  5.0], [0.0,  5.0], [0.0,  5.0], [0.0,  5.0],
    [0.0, 10.0], [0.0, 10.0], [0.0, 10.0],
    # armature
    [0.0, 20.0], [0.0, 20.0], [0.0, 20.0], [0.0, 20.0],
    [0.0, 15.0], [0.0, 15.0], [0.0, 15.0],
    # damping
    [0.0, 50.0], [0.0, 50.0], [0.0, 50.0], [0.0, 50.0],
    [0.0, 30.0], [0.0, 30.0], [0.0, 30.0],
], dtype=np.float64)   # (21, 2)


# ── asset loading ─────────────────────────────────────────────────────────────

def get_assets() -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in _MESH_DIR.iterdir() if f.is_file()}


def kinova_deg_to_rad(deg: np.ndarray) -> np.ndarray:
    s = deg.copy()
    s[s > 180.0] -= 360.0
    return np.deg2rad(s)


# ── data preprocessing ────────────────────────────────────────────────────────

def load_and_resample(npz_path: Path) -> dict:
    """Load real.npz and resample onto a uniform 500 Hz grid.

    Returns dict with keys: t, q, tgt_pos, tgt_quat, q0
    """
    d        = np.load(npz_path)
    t_raw    = d["t"].astype(np.float64)
    q_raw    = d["q"].astype(np.float64)
    tgt_pos  = d["tgt_pos"].astype(np.float64)
    tgt_quat = d["tgt_quat"].astype(np.float64)

    t_uniform = np.arange(t_raw[0], t_raw[-1], PHYSICS_DT)

    q_interp       = interp1d(t_raw, q_raw,   axis=0, kind="linear",
                               bounds_error=False, fill_value="extrapolate")(t_uniform)
    tgt_pos_interp = interp1d(t_raw, tgt_pos, axis=0, kind="linear",
                               bounds_error=False, fill_value="extrapolate")(t_uniform)
    tgt_quat_interp = Slerp(t_raw, Rotation.from_quat(tgt_quat))(t_uniform).as_quat()

    return {
        "t":        t_uniform,
        "q":        q_interp.astype(np.float32),
        "tgt_pos":  tgt_pos_interp.astype(np.float32),
        "tgt_quat": tgt_quat_interp.astype(np.float32),
        "q0":       q_interp[0].astype(np.float32),
    }


# ── parameter helpers ─────────────────────────────────────────────────────────

def apply_params_to_sim(
    model_warp:   mjwarp.Model,
    params:       np.ndarray,    # (pop_size, 21)  — one row per candidate
    arm_dof_ids:  list[int],
    n_exps:       int,           # number of experiment groups
) -> None:
    """Write CMA-ES candidate params into per-env model arrays.

    Candidate i is replicated into env rows:
        i, i+pop_size, i+2*pop_size, ...  (one per experiment group)
    """
    fric_t = wp.to_torch(model_warp.dof_frictionloss)  # (N, ndof)
    arm_t  = wp.to_torch(model_warp.dof_armature)      # (N, ndof)
    damp_t = wp.to_torch(model_warp.dof_damping)       # (N, ndof)

    # Tile candidates across exp groups: (pop_size, 21) → (n_envs, 21)
    p_tiled = torch.tensor(
        np.tile(params, (n_exps, 1)), dtype=torch.float32
    )  # (n_envs, 21)

    for j, dof in enumerate(arm_dof_ids):
        fric_t[:, dof] = p_tiled[:, j].to(fric_t.device)
        arm_t[:,  dof] = p_tiled[:, j + N_ARM_JOINTS].to(arm_t.device)
        damp_t[:, dof] = p_tiled[:, j + 2 * N_ARM_JOINTS].to(damp_t.device)


def reset_sim(
    data_warp:   mjwarp.Data,
    model_warp:  mjwarp.Model,
    exp_data:    list[dict],
    envs_per_exp: int,
    arm_dof_ids: list[int],
) -> None:
    """Reset every env to its experiment's q0, zero velocities."""
    qpos_t = wp.to_torch(data_warp.qpos)
    qvel_t = wp.to_torch(data_warp.qvel)
    qvel_t.zero_()
    for exp_idx, ed in enumerate(exp_data):
        s = exp_idx * envs_per_exp
        e = s + envs_per_exp
        for j, dof in enumerate(arm_dof_ids):
            qpos_t[s:e, dof] = float(ed["q0"][j])
    mjwarp.forward(model_warp, data_warp)


# ── CMA-ES wrapper ────────────────────────────────────────────────────────────

class CMAES:
    def __init__(self, pop_size: int, sigma: float = 0.3) -> None:
        from cmaes import CMA
        self._bounds   = PARAM_BOUNDS
        self._pop_size = pop_size
        self._opt      = CMA(
            mean            = np.full(N_PARAMS, 0.5),
            sigma           = sigma,
            population_size = pop_size,
            bounds          = np.column_stack([np.zeros(N_PARAMS), np.ones(N_PARAMS)]),
        )
        self._solutions: list = []

    def ask(self) -> np.ndarray:
        """Return (pop_size, 21) candidates in real param units."""
        self._solutions = [self._opt.ask() for _ in range(self._pop_size)]
        norm = np.stack(self._solutions)                      # (P, 21) in [0,1]
        lo, hi = self._bounds[:, 0], self._bounds[:, 1]
        return lo + norm * (hi - lo)

    def tell(self, scores: np.ndarray) -> None:
        self._opt.tell(list(zip(self._solutions, scores.tolist())))

    @property
    def generation(self) -> int:
        return self._opt.generation


# ── rollout ───────────────────────────────────────────────────────────────────

def rollout(
    model_warp:   mjwarp.Model,
    data_warp:    mjwarp.Data,
    model_cpu:    mujoco.MjModel,
    arm_dof_ids:  list[int],
    arm_ctrl_ids: list[int],
    exp_data:     list[dict],
    envs_per_exp: int,
    osc_backend:  str,
    osc:          object,          # MjwarpOSC or PinocchioOSC instance
    device:       str,
) -> np.ndarray:
    """Run one full rollout, return per-env MSE scores (N,).

    Env layout:
        envs [0            .. envs_per_exp-1]   → exp 0
        envs [envs_per_exp .. 2*envs_per_exp-1] → exp 1
        ...
    """
    n_exps   = len(exp_data)
    n_envs   = envs_per_exp * n_exps
    T_steps  = [len(ed["t"]) for ed in exp_data]
    max_T    = max(T_steps)

    scores = np.zeros(n_envs, dtype=np.float64)
    counts = np.zeros(n_envs, dtype=np.int64)

    # ctrl buffer — only arm joints change, rest stay zero
    ctrl_t = wp.to_torch(data_warp.ctrl)
    ctrl_t.zero_()

    for step in range(max_T):

        # ── read sim state ────────────────────────────────────────────────────
        qpos_t = wp.to_torch(data_warp.qpos)   # (N, nq) — live view
        qvel_t = wp.to_torch(data_warp.qvel)   # (N, nv) — live view

        # ── compute torques per experiment group ──────────────────────────────
        for exp_idx, ed in enumerate(exp_data):
            if step >= T_steps[exp_idx]:
                continue

            s = exp_idx * envs_per_exp
            e = s + envs_per_exp

            tgt_pos  = ed["tgt_pos"][step]    # (3,)
            tgt_quat = ed["tgt_quat"][step]   # (4,) xyzw
            real_q   = ed["q"][step]          # (7,)

            if osc_backend == "mjwarp":
                # feed absolute target — osc reads sim state internally
                tgt_pos_t  = torch.tensor(tgt_pos,  device=device).unsqueeze(0).expand(envs_per_exp, -1)
                # convert xyzw → wxyz for mjwarp OSC
                tgt_quat_wxyz = np.array([tgt_quat[3], tgt_quat[0], tgt_quat[1], tgt_quat[2]])
                tgt_quat_t = torch.tensor(tgt_quat_wxyz, device=device).unsqueeze(0).expand(envs_per_exp, -1)
                tau = osc.compute_torques(tgt_pos_t, tgt_quat_t, s, e)  # (envs_per_exp, 7)
                tau_np = tau.cpu().numpy()
            else:
                # pinocchio needs q/dq explicitly
                q_np  = qpos_t[s:e, arm_dof_ids].cpu().numpy()   # (envs_per_exp, 7)
                dq_np = qvel_t[s:e, arm_dof_ids].cpu().numpy()   # (envs_per_exp, 7)
                tgt_pos_batch  = np.broadcast_to(tgt_pos,  (envs_per_exp, 3))
                tgt_quat_batch = np.broadcast_to(tgt_quat, (envs_per_exp, 4))
                tau_np = osc.compute_torques(tgt_pos_batch, tgt_quat_batch, q_np, dq_np)  # (envs_per_exp, 7)

            # write torques to ctrl
            for j, ctrl_id in enumerate(arm_ctrl_ids):
                ctrl_t[s:e, ctrl_id] = torch.tensor(
                    tau_np[:, j], dtype=torch.float32, device=device
                )

            # accumulate MSE against real q
            q_sim = qpos_t[s:e, arm_dof_ids].cpu().numpy()   # (envs_per_exp, 7)
            err   = q_sim - real_q[np.newaxis, :]             # (envs_per_exp, 7)
            scores[s:e] += np.sum(err ** 2, axis=1)
            counts[s:e] += 1

        # ── step physics ──────────────────────────────────────────────────────
        mjwarp.step(model_warp, data_warp)

    valid = counts > 0
    scores[valid] /= (counts[valid] * N_ARM_JOINTS)
    return scores


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="CMA-ES sysid for Kinova Gen3")
    parser.add_argument("--logs-dir",    default="logs")
    parser.add_argument("--num-envs",    type=int,   default=63)
    parser.add_argument("--max-iter",    type=int,   default=200)
    parser.add_argument("--sigma",       type=float, default=0.3)
    parser.add_argument("--osc-backend", default="mjwarp", choices=["mjwarp", "pinocchio"],
                        help="mjwarp = GPU batched (fast); pinocchio = exact hardware match")
    parser.add_argument("--max-steps",   type=int, default=5000,
                        help="max trajectory steps per experiment (500 Hz → 5000 = 10s)")
    parser.add_argument("--out",         default="cma_es/best_params.npz")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # ── load & preprocess experiments ─────────────────────────────────────────
    logs_dir = Path(args.logs_dir)
    exp_dirs = sorted([d for d in logs_dir.iterdir()
                       if d.is_dir() and (d / "real.npz").exists()])
    if not exp_dirs:
        raise RuntimeError(f"No experiment folders with real.npz found in {logs_dir}")

    print(f"Found {len(exp_dirs)} experiments: {[d.name for d in exp_dirs]}")
    print("Preprocessing (resample to uniform 500 Hz)...")
    exp_data = []
    for d in exp_dirs:
        ed = load_and_resample(d / "real.npz")
        # truncate to --max-steps
        if args.max_steps is not None and len(ed["t"]) > args.max_steps:
            for k in ("t", "q", "tgt_pos", "tgt_quat"):
                ed[k] = ed[k][:args.max_steps]
        print(f"  {d.name}: {len(ed['t'])} steps ({len(ed['t']) * PHYSICS_DT:.1f}s) "
              f"q0={np.rad2deg(ed['q0']).round(1)} deg")
        exp_data.append(ed)

    n_exps       = len(exp_data)
    envs_per_exp = args.num_envs // n_exps
    n_envs       = envs_per_exp * n_exps
    pop_size     = envs_per_exp   # one candidate per env slot; same candidate evaluated across all exps
    print(f"\n{n_envs} envs total ({envs_per_exp} per experiment), "
          f"pop_size={pop_size}, backend={args.osc_backend}")

    # ── build sim ─────────────────────────────────────────────────────────────
    print("\nBuilding simulation...")
    spec = mujoco.MjSpec.from_file(str(_TORQUE_XML))
    spec.assets = get_assets()
    model_cpu = spec.compile()

    arm_dof_ids  = [mujoco.mj_name2id(model_cpu, mujoco.mjtObj.mjOBJ_JOINT,    n) for n in ARM_JOINT_NAMES]
    arm_ctrl_ids = [mujoco.mj_name2id(model_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES]

    model_warp = mjwarp.put_model(model_cpu)
    data_warp  = mjwarp.make_data(model_cpu, nworld=n_envs)
    expand_model_fields(model_warp, n_envs, ["dof_damping", "dof_armature", "dof_frictionloss"])

    # ── build OSC ─────────────────────────────────────────────────────────────
    posture_rad = kinova_deg_to_rad(HOME_DEG)

    if args.osc_backend == "mjwarp":
        from osc_mjwarp import MjwarpOSC
        site_id = mujoco.mj_name2id(model_cpu, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
        body_id = model_cpu.site_bodyid[site_id]
        posture_t = torch.tensor(posture_rad, dtype=torch.float32, device=device)
        max_torque_t = torch.tensor(MAX_JOINT_TORQUE, dtype=torch.float32, device=device)
        osc = MjwarpOSC(
            model_cpu    = model_cpu,
            model_warp   = model_warp,
            data_warp    = data_warp,
            arm_dof_ids  = arm_dof_ids,
            site_id      = site_id,
            body_id      = body_id,
            device       = device,
            posture_weight = POSTURE_WEIGHT,
            posture_target = posture_t,
            max_torque     = max_torque_t,
        )
    else:
        from osc_pinocchio import PinocchioOSC
        osc = PinocchioOSC(n_envs=n_envs, posture_target=posture_rad)

    # ── CMA-ES loop ───────────────────────────────────────────────────────────
    cmaes      = CMAES(pop_size=pop_size, sigma=args.sigma)
    best_score  = np.inf
    best_params = None

    print(f"\nStarting CMA-ES ({args.max_iter} iterations)...\n")
    t0 = time.time()

    for iteration in range(args.max_iter):
        t_iter = time.time()

        # 1. sample
        params = cmaes.ask()   # (n_envs, 21)

        # 2. apply to sim
        apply_params_to_sim(model_warp, params, arm_dof_ids, n_exps)

        # 3. reset
        reset_sim(data_warp, model_warp, exp_data, envs_per_exp, arm_dof_ids)

        # 4. rollout
        scores = rollout(
            model_warp, data_warp, model_cpu,
            arm_dof_ids, arm_ctrl_ids,
            exp_data, envs_per_exp,
            args.osc_backend, osc,
            device,
        )

        # 5. aggregate per candidate (mean across exp groups)
        # candidate_scores[i] = mean over exps of scores for candidate i
        # candidate i maps to env (exp_idx * envs_per_exp + i) for each exp
        candidate_scores = np.zeros(envs_per_exp, dtype=np.float64)
        for exp_idx in range(n_exps):
            s = exp_idx * envs_per_exp
            candidate_scores += scores[s:s + envs_per_exp]
        candidate_scores /= n_exps

        # 6. tell
        cmaes.tell(candidate_scores)

        # 7. track best
        best_idx = int(np.argmin(candidate_scores))
        if candidate_scores[best_idx] < best_score:
            best_score  = candidate_scores[best_idx]
            best_params = params[best_idx].copy()

        print(
            f"iter {iteration+1:4d}/{args.max_iter} | "
            f"best RMSE {np.degrees(np.sqrt(best_score)):.4f} deg | "
            f"iter RMSE {np.degrees(np.sqrt(candidate_scores[best_idx])):.4f} deg | "
            f"{time.time()-t_iter:.1f}s/iter | elapsed {time.time()-t0:.0f}s"
        )

    # ── save ──────────────────────────────────────────────────────────────────
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frictionloss = best_params[0:7]
    armature     = best_params[7:14]
    damping      = best_params[14:21]
    np.savez(out, frictionloss=frictionloss, armature=armature,
             damping=damping, best_score=best_score, best_params=best_params)

    print(f"\nSaved → {out}  (RMSE {np.degrees(np.sqrt(best_score)):.4f} deg)")
    print(f"\n{'Joint':<10} {'frictionloss':>14} {'armature':>10} {'damping':>10}")
    for j in range(N_ARM_JOINTS):
        print(f"joint_{j+1:<4}  {frictionloss[j]:>14.4f} {armature[j]:>10.4f} {damping[j]:>10.4f}")

    if args.osc_backend == "pinocchio":
        osc.shutdown()


if __name__ == "__main__":
    main()

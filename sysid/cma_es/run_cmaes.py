"""CMA-ES system identification for Kinova Gen3 joint parameters.

Estimates per-joint frictionloss, armature, and damping by minimizing
joint-position MSE between open-loop sim replay and real hardware logs.

Pipeline:
  1. Load real logs from sysid/logs/exp*/real.npz
  2. Resample each log onto a uniform 500 Hz grid
  3. CMA-ES outer loop:
       a. Sample population of candidates  (pop_size)
       b. For each candidate build a model with those params
       c. Run mujoco.rollout (C++ batched, no Python loop) across all
          candidates × experiments simultaneously
       d. Score per candidate = mean RMSE across experiments
       e. Tell CMA-ES scores, repeat
  4. Save best parameters

Parameters optimised (21 total):
    frictionloss[0..6], armature[0..6], damping[0..6]  — one per arm joint

Run (must be executed from sysid/ directory):
    cd sysid/
    python cma_es/run_cmaes.py --logs-dir logs --pop-size 32 --max-iter 200
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import mujoco.rollout as mj_rollout
import numpy as np

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "nn_policy"))

# ── constants ─────────────────────────────────────────────────────────────────
_SYSID_DIR  = Path(__file__).parent.parent
_ASSETS_DIR = _SYSID_DIR.parent / "src/kinova_tasks/assets/kinova_gen3"
_TORQUE_XML = _ASSETS_DIR / "xmls" / "gen3_gripper_torque.xml"

PHYSICS_DT      = 0.002
ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
HOME_DEG        = np.array([0.0, 30.0, 0.0, 90.0, 0.0, 60.0, -90.0])
N_ARM_JOINTS    = 7
N_PARAMS        = N_ARM_JOINTS * 3   # frictionloss, armature, damping
TAU_OFFSETS     = np.array([0.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.0])

# CMA-ES parameter bounds [lo, hi] for each of the 21 params
# order: frictionloss[0..6], armature[0..6], damping[0..6]
PARAM_BOUNDS = np.array([
    # frictionloss
    [0.0,  5.0], [0.0,  5.0], [0.0,  5.0], [0.0,  5.0],
    [0.0, 10.0], [0.0, 10.0], [0.0, 10.0],
    # armature
    [0.0, 20.0], [0.0, 20.0], [0.0, 20.0], [0.0, 20.0],
    [0.0, 15.0], [0.0, 15.0], [0.0, 15.0],
    # damping
    [0.0, 50.0], [0.0, 50.0], [0.0, 50.0], [0.0, 50.0],
    [0.0, 30.0], [0.0, 30.0], [0.0, 30.0],
], dtype=np.float64)   # (21, 2)


# ── data preprocessing ────────────────────────────────────────────────────────

def load_and_resample(npz_path: Path) -> dict:
    """Load real.npz, strip TAU_OFFSETS from logged tau, apply gap truncation."""
    d        = np.load(npz_path)
    t_raw    = d["t"].astype(np.float64)
    q_raw    = d["q"].astype(np.float64)
    tgt_pos  = d["tgt_pos"].astype(np.float64)
    tgt_quat = d["tgt_quat"].astype(np.float64)
    # logged tau includes TAU_OFFSETS (hardware zero-offset) — strip for sim
    tau_raw  = d["tau"].astype(np.float64) - TAU_OFFSETS

    # Detect mid-recording gaps — truncate to post-last-gap samples
    dts       = np.diff(t_raw)
    median_dt = np.median(dts)
    gap_idx   = np.where(dts > 10 * median_dt)[0]
    if gap_idx.size > 0:
        last_gap = int(gap_idx[-1]) + 1
        q_raw    = q_raw[last_gap:]
        tgt_pos  = tgt_pos[last_gap:]
        tgt_quat = tgt_quat[last_gap:]
        tau_raw  = tau_raw[last_gap:]

    N = len(q_raw)
    return {
        "t":       np.arange(N) * PHYSICS_DT,
        "q":       q_raw.astype(np.float32),
        "tgt_pos": tgt_pos.astype(np.float32),
        "tgt_quat":tgt_quat.astype(np.float32),
        "tau":     tau_raw.astype(np.float32),
        "q0":      q_raw[0].astype(np.float32),
    }


# ── model helpers ─────────────────────────────────────────────────────────────

def build_base_model(xml_path: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(xml_path))
    assets_dir = xml_path.parent / "assets"
    if assets_dir.exists():
        spec.assets = {f.name: f.read_bytes() for f in assets_dir.iterdir() if f.is_file()}
    return spec.compile()


def apply_params(model: mujoco.MjModel, params: np.ndarray, arm_dof_ids: list[int]) -> None:
    """Write frictionloss/armature/damping params into model in-place."""
    for j, dof in enumerate(arm_dof_ids):
        model.dof_frictionloss[dof] = params[j]
        model.dof_armature[dof]     = params[j + N_ARM_JOINTS]
        model.dof_damping[dof]      = params[j + 2 * N_ARM_JOINTS]


def make_initial_state(model: mujoco.MjModel, q0: np.ndarray, arm_dof_ids: list[int]) -> np.ndarray:
    """Build mjSTATE_FULLPHYSICS initial state vector from q0."""
    data = mujoco.MjData(model)
    for j, dof in enumerate(arm_dof_ids):
        data.qpos[dof] = float(q0[j])
    data.qvel[:] = 0.0
    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS.value
    state = np.empty(mujoco.mj_stateSize(model, state_spec))
    mujoco.mj_getState(model, data, state, state_spec)
    return state


def make_controls(tau: np.ndarray, nu: int, arm_ctrl_ids: list[int]) -> np.ndarray:
    """Build (T, nu) control array from (T, 7) arm torques."""
    T = len(tau)
    ctrl = np.zeros((T, nu), dtype=np.float32)
    for j, cid in enumerate(arm_ctrl_ids):
        ctrl[:, cid] = tau[:, j]
    return ctrl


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
        self._solutions = [self._opt.ask() for _ in range(self._pop_size)]
        norm = np.stack(self._solutions)
        lo, hi = self._bounds[:, 0], self._bounds[:, 1]
        return lo + norm * (hi - lo)   # (pop_size, 21)

    def tell(self, scores: np.ndarray) -> None:
        self._opt.tell(list(zip(self._solutions, scores.tolist())))

    @property
    def generation(self) -> int:
        return self._opt.generation


# ── rollout ───────────────────────────────────────────────────────────────────

def rollout(
    base_model:   mujoco.MjModel,
    params:       np.ndarray,      # (pop_size, 21)
    exp_data:     list[dict],
    arm_dof_ids:  list[int],
    arm_ctrl_ids: list[int],
    max_steps:    int,
    rollout_pool: mj_rollout.Rollout,
) -> np.ndarray:
    """Run one CMA-ES iteration using mujoco.rollout (C++ batched, no Python loop).

    Returns per-candidate MSE scores (pop_size,).
    """
    pop_size = len(params)
    n_exps   = len(exp_data)
    nbatch   = pop_size * n_exps
    nu       = base_model.nu
    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS.value
    state_size = mujoco.mj_stateSize(base_model, state_spec)

    # ── build one model per candidate (params differ per candidate) ───────────
    # all models share the same XML/assets — only dynamics params differ
    models = []
    for p in params:
        m = build_base_model(_TORQUE_XML)
        apply_params(m, p, arm_dof_ids)
        models.append(m)

    # ── build initial_states (nbatch, state_size) and controls (nbatch, T, nu) ─
    # layout: [cand0_exp0, cand0_exp1, ..., cand1_exp0, cand1_exp1, ...]
    T = min(max(len(ed["t"]) for ed in exp_data), max_steps)

    initial_states = np.zeros((nbatch, state_size), dtype=np.float64)
    controls       = np.zeros((nbatch, T, nu),       dtype=np.float32)
    real_q         = np.zeros((nbatch, T, N_ARM_JOINTS), dtype=np.float32)

    for ci in range(pop_size):
        for ei, ed in enumerate(exp_data):
            idx = ci * n_exps + ei
            t_len = min(len(ed["t"]), max_steps)

            initial_states[idx] = make_initial_state(models[ci], ed["q0"], arm_dof_ids)
            ctrl = make_controls(ed["tau"][:t_len], nu, arm_ctrl_ids)
            controls[idx, :t_len] = ctrl

            real_q[idx, :t_len] = ed["q"][:t_len]

    # ── one C++ call — no Python loop over steps ──────────────────────────────
    # tile models: one model per candidate, replicated across experiments
    models_batch = [models[ci] for ci in range(pop_size) for _ in range(n_exps)]
    # one MjData per thread (rollout reuses them internally)
    nthread = rollout_pool.nthread or 1
    datas_batch = [mujoco.MjData(models_batch[0]) for _ in range(max(nthread, 1))]

    state_out, _ = rollout_pool.rollout(
        models_batch,
        datas_batch,
        initial_states,
        controls,
        nstep=T,
    )
    # state_out: (nbatch, T, state_size) — layout: [time, qpos(nq), qvel(nv)]
    nq = base_model.nq
    # arm joint qpos addresses (all 0..6 for revolute joints starting at index 0)
    arm_qpos_ids = [base_model.jnt_qposadr[jid] for jid in arm_dof_ids]
    qpos_cols = [1 + idx for idx in arm_qpos_ids]   # +1 for time at index 0
    sim_q = state_out[:, :, qpos_cols]               # (nbatch, T, 7)

    # ── compute per-candidate MSE (mean over exps) ────────────────────────────
    mse_per_batch = np.mean(np.square(sim_q - real_q), axis=(1, 2))   # (nbatch,)

    # aggregate over experiments for each candidate
    candidate_scores = np.zeros(pop_size, dtype=np.float64)
    for ci in range(pop_size):
        s = ci * n_exps
        e = s + n_exps
        candidate_scores[ci] = np.mean(mse_per_batch[s:e])

    return candidate_scores


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="CMA-ES sysid for Kinova Gen3 (mujoco.rollout)")
    parser.add_argument("--logs-dir",  default="logs")
    parser.add_argument("--pop-size",  type=int,   default=32)
    parser.add_argument("--max-iter",  type=int,   default=200)
    parser.add_argument("--sigma",     type=float, default=0.3)
    parser.add_argument("--max-steps", type=int,   default=5000,
                        help="max trajectory steps per experiment (500 Hz → 5000 = 10s)")
    parser.add_argument("--nthread",   type=int,   default=None,
                        help="rollout thread count (default: os.cpu_count())")
    parser.add_argument("--xml",       default=None,
                        help="XML filename inside assets/kinova_gen3/xmls/")
    parser.add_argument("--out",       default="cma_es/best_params.npz")
    args = parser.parse_args()

    # resolve XML
    global _TORQUE_XML
    if args.xml is not None:
        _TORQUE_XML = _ASSETS_DIR / "xmls" / args.xml
        if not _TORQUE_XML.exists():
            raise FileNotFoundError(f"XML not found: {_TORQUE_XML}")
    print(f"Using XML: {_TORQUE_XML.name}")

    # ── load experiments ──────────────────────────────────────────────────────
    logs_dir = Path(args.logs_dir)
    exp_dirs = sorted([d for d in logs_dir.iterdir()
                       if d.is_dir() and (d / "real.npz").exists()])
    if not exp_dirs:
        raise RuntimeError(f"No experiment folders with real.npz found in {logs_dir}")

    print(f"Found {len(exp_dirs)} experiments: {[d.name for d in exp_dirs]}")
    exp_data = []
    for d in exp_dirs:
        ed = load_and_resample(d / "real.npz")
        if len(ed["t"]) > args.max_steps:
            for k in ("t", "q", "tgt_pos", "tgt_quat", "tau"):
                ed[k] = ed[k][:args.max_steps]
        print(f"  {d.name}: {len(ed['t'])} steps ({len(ed['t']) * PHYSICS_DT:.1f}s)")
        exp_data.append(ed)

    # ── build base model ──────────────────────────────────────────────────────
    print("\nBuilding base model...")
    base_model   = build_base_model(_TORQUE_XML)
    arm_dof_ids  = [mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_JOINT,    n) for n in ARM_JOINT_NAMES]
    arm_ctrl_ids = [mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES]

    nthread = args.nthread or os.cpu_count() or 8
    print(f"pop_size={args.pop_size}, n_exps={len(exp_data)}, "
          f"nbatch={args.pop_size * len(exp_data)}, nthread={nthread}\n")

    # ── CMA-ES loop ───────────────────────────────────────────────────────────
    cmaes       = CMAES(pop_size=args.pop_size, sigma=args.sigma)
    best_score  = np.inf
    best_params = None

    with mj_rollout.Rollout(nthread=nthread) as pool:
        print(f"Starting CMA-ES ({args.max_iter} iterations)...\n")
        t0 = time.time()

        for iteration in range(args.max_iter):
            t_iter = time.time()

            params = cmaes.ask()   # (pop_size, 21)

            candidate_scores = rollout(
                base_model, params, exp_data,
                arm_dof_ids, arm_ctrl_ids,
                args.max_steps, pool,
            )

            # handle NaN candidates
            bad  = ~np.isfinite(candidate_scores)
            good = candidate_scores[~bad]
            if bad.any():
                penalty = (good.max() * 1.1) if len(good) > 0 else 1.0
                candidate_scores[bad] = penalty

            cmaes.tell(candidate_scores)

            best_idx = int(np.argmin(candidate_scores))
            if candidate_scores[best_idx] < best_score:
                best_score  = candidate_scores[best_idx]
                best_params = params[best_idx].copy()

            print(
                f"iter {iteration+1:4d}/{args.max_iter} | "
                f"best RMSE {np.degrees(np.sqrt(best_score)):.4f} deg | "
                f"iter RMSE {np.degrees(np.sqrt(candidate_scores[best_idx])):.4f} deg | "
                f"{time.time()-t_iter:.2f}s/iter | elapsed {time.time()-t0:.0f}s"
            )

            if (iteration + 1) % 10 == 0:
                out = Path(args.out)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out,
                         frictionloss=best_params[0:7],
                         armature=best_params[7:14],
                         damping=best_params[14:21],
                         best_score=best_score,
                         best_params=best_params,
                         iteration=iteration + 1)
                print(f"  [checkpoint → {out}]")

    # ── save final ────────────────────────────────────────────────────────────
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


if __name__ == "__main__":
    main()

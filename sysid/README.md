# Sysid — System Identification for Kinova Gen3

Identifies physical parameters (damping, armature, frictionloss) of the Kinova Gen3 arm
by minimising sim-vs-real RMSE using CMA-ES.

---

## Directory structure

```
sysid/
├── collect_sysid.py       data collection — chirp excitation on real hardware + sim
├── chirp.py               chirp trajectory generator (frequency sweep)
├── logger.py              async disk logger (runs in separate process)
├── logs/                  recorded experiments (exp1/, new_exp_1/, ...)
│     └── <exp>/
│           ├── real.npz   real hardware log (q, dq, tau, ee_pos, tgt_pos, tgt_quat, t)
│           ├── sim.npz    sim log (same fields)
│           └── ic.npz     initial conditions (q0, ee0, chirp params)
└── cma_es/
      ├── run_cmaes.py        CMA-ES optimisation (main entry point)
      ├── osc_pinocchio.py    CPU OSC via Pinocchio (batched, thread-pooled)
      ├── osc_mjwarp.py       GPU OSC via mjwarp (batched, fully on GPU)
      ├── baseline_rmse.py    baseline sim-vs-real RMSE without optimisation
      ├── replay_viser.py     viser replay viewer (sim + real overlaid)
      └── plots/              output figures and logs per run
            └── <run_name>/
                  ├── baseline_exp*.png
                  ├── baseline_aggregate.png
                  └── rmse_log.txt
```

---

## File roles

### `collect_sysid.py`
Runs chirp excitation on real hardware while simultaneously running the same OSC in sim.
Logs joint positions, velocities, torques, EE pose, and chirp targets at 500 Hz.

**Architecture — multi-process + multi-thread:**
```
main process
├── real_process  (mp.Process)      500 Hz hardware OSC, logs → real_log_queue
├── sim_thread    (threading.Thread) 500 Hz mjwarp sim OSC, logs → sim_log_queue
├── viz_thread    (threading.Thread) 30 Hz viser visualisation
├── real_logger   (mp.Process)      drains real_log_queue → real.npz
└── sim_logger    (mp.Process)      drains sim_log_queue  → sim.npz
```

**Shared memory between processes/threads:**
```
shm_mode        GUI → real + sim    (0=hold, 1=chirp active)
shm_target      GUI → real + sim    (EE target pos+quat)
shm_chirp_t     real → sim          (chirp clock, real process drives it)
shm_q_real      real → viz          (current real joint positions)
shm_q_sim       sim  → viz          (current sim joint positions)
shm_exp_path    GUI → real + sim    (output directory for current experiment)
```

**OSC:** uses a local `PinocchioArm` + `compute_osc_torques()` defined inside this file.
`TAU_OFFSETS` are added here for hardware only — never in sim.

**Key design:**
- `new_file` message sent to logger at chirp start (after hold), not at button click
- `flush` message sent at chirp end → file saved immediately, not on next exp start
- Pre-chirp hold (2s settle) is NOT logged

---

### `logger.py`
Async disk writer that runs in a separate process to keep the 500 Hz loop non-blocking.

**`SysidBuffer`** — runs inside the OSC process, accumulates rows, pushes a chunk to the
queue every 50 rows (100 ms).

**`logger_process_fn`** — drains the queue and writes to `.npz`:
```
{"new_file": path, "metadata": dict}  → switch to new output file
{"flush": True}                        → save current file immediately
ndarray chunk                          → accumulate
None                                   → flush + exit
```

---

### `chirp.py`
Generates chirp (frequency sweep) EE targets: `f(t) = A * sin(2π * f(t) * t)` where
`f(t)` sweeps linearly from `f_min` to `f_max` over `duration` seconds.
Supports independent translation (x/y/z) and rotation axes with a ramp envelope.

---

### `cma_es/run_cmaes.py`
Main CMA-ES optimisation loop. Optimises 21 parameters: frictionloss, armature, damping
for each of the 7 arm joints.

**Architecture — single process, GPU-batched:**
```
load_and_resample()          reads real.npz, detects/truncates timestamp gaps
apply_params_to_sim()        writes candidate params into mjwarp model (per-env)
rollout_all_experiments()    runs sim for T steps across pop_size × n_exps envs
score = RMSE(sim_q, real_q)
cmaes.tell(scores)
checkpoint every 10 iters → tuned_gen3_gripper_torque.xml
```

**OSC backend:** `MjwarpOSC` (GPU, default) or `PinocchioOSC` (CPU, `--osc-backend pinocchio`)

**Key flags:**
```
--logs-dir      path to experiment logs (default: logs)
--max-steps     cap trajectory length per experiment
--xml           XML to start from (default: gen3_gripper_torque.xml)
--pop-size      CMA-ES population size
--sigma0        initial search radius
```

---

### `cma_es/osc_pinocchio.py`
CPU OSC implementation using Pinocchio. Matches `collect_sysid.py` exactly.

**Includes `J_dot_dq`** (Coriolis correction) — same as the real hardware controller.
**Does NOT apply `TAU_OFFSETS`** — those are hardware-only.

```
PinocchioOSC               batched interface (N envs, ThreadPoolExecutor)
_PinocchioArm              one Pinocchio model+data per env (not thread-safe to share)
_compute_osc_single()      standalone single-env function (used by baseline + replay)
```

---

### `cma_es/osc_mjwarp.py`
GPU OSC implementation using mjwarp. Used by CMA-ES for speed.

**Does NOT include `J_dot_dq`** — mjwarp doesn't expose Jacobian time-variation.
Bias (gravity + Coriolis) read directly from `data_warp.qfrc_bias`.
Adds `1e-4 * I` regularisation to `J M⁻¹ Jᵀ` to avoid singularities.
Quaternion convention: **wxyz** (vs xyzw everywhere else — conversion needed).

```
MjwarpOSC.compute_torques(target_pos, target_quat, env_start, env_end) → tau (K, 7)
```

---

### `cma_es/baseline_rmse.py`
Measures sim-vs-real RMSE for a given XML without any optimisation.
Use this to evaluate before/after CMA-ES tuning.

**Architecture — single process, CPU:**
- Loads XML, builds `mujoco.MjModel`
- Replays each experiment using `_compute_osc_single` directly (no thread pool)
- Saves per-experiment and aggregate plots + `rmse_log.txt`

```
python cma_es/baseline_rmse.py --logs-dir logs --run-name run1
python cma_es/baseline_rmse.py --logs-dir logs --run-name run2 --xml tuned_gen3_gripper_torque.xml
```

---

### `cma_es/replay_viser.py`
Interactive viser viewer to inspect sim-vs-real trajectories after collection or optimisation.

**Architecture — single process, multi-thread:**
```
main()
├── simulate()          runs closed-loop OSC replay → (sim_q, real_q)
├── cache               dict[exp_name → (sim_q, real_q)] for instant re-selection
└── _ViewerState        per-experiment state
      sim robot          orange, 0.85 alpha
      real robot         blue,   0.55 alpha
      _loop thread       playback at target speed with RTF display
      7 position charts  real (solid) + sim (dashed) per joint
      7 error charts     sim − real per joint with RMSE label
```

**Key controls:** experiment dropdown + Load, Play/Pause, Step slider, Speed slider.

---

## OSC comparison

| Property | collect_sysid | osc_pinocchio | osc_mjwarp |
|---|---|---|---|
| Backend | Pinocchio (local) | Pinocchio | mjwarp GPU |
| J_dot_dq | yes | yes | no |
| Bias source | Pinocchio NLE | Pinocchio NLE | qfrc_bias |
| Quat convention | xyzw | xyzw | wxyz |
| TAU_OFFSETS | yes (hardware) | no | no |
| Regularisation | none | none | 1e-4 I |
| Gains | runtime dict | hardcoded | constructor args |

For highest sysid fidelity, CMA-ES should use `osc_pinocchio` (`--osc-backend pinocchio`)
since it exactly matches the controller that drove the real robot during data collection.

---

## Data flow

```
collect_sysid.py  →  logs/exp*/real.npz
                             │
                    load_and_resample()   (gap detection + uniform resampling)
                             │
              ┌──────────────┴──────────────┐
              │                             │
        run_cmaes.py                 baseline_rmse.py
        (optimise params)            (measure RMSE)
              │                             │
        tuned_*.xml                   rmse_log.txt + plots
              │
        baseline_rmse.py  →  compare default vs tuned
```

---

## Quick start

```bash
cd sysid/

# 1. collect data
python collect_sysid.py --ip 192.168.1.10

# 2. check baseline RMSE
python cma_es/baseline_rmse.py --logs-dir logs --run-name baseline_v1

# 3. run CMA-ES
python cma_es/run_cmaes.py --logs-dir logs --max-steps 5000

# 4. evaluate tuned params
python cma_es/baseline_rmse.py --logs-dir logs --run-name tuned_v1 --xml tuned_gen3_gripper_torque.xml

# 5. replay and inspect
python cma_es/replay_viser.py --logs-dir logs
```

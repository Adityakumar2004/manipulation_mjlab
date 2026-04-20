"""Async logging process for sysid data collection.

Design
------
- OSC inner loop (500 Hz) appends one row per step to an in-memory
  numpy buffer and every FLUSH_EVERY samples does a non-blocking
  queue.put_nowait() to hand the chunk to this process.
- This process dequeues chunks and appends them to an HDF5 file
  (or falls back to npz if h5py is unavailable).
- The OSC loop is never blocked by disk I/O.

Usage (in the OSC process)
--------------------------
    buf  = SysidBuffer(chunk_size=50)        # flush every 50 steps = 100 ms
    ...
    buf.append(t, q, dq, tau, ee_pos, tgt_pos, tgt_quat)
    chunk = buf.maybe_flush()
    if chunk is not None:
        log_queue.put_nowait(chunk)          # non-blocking

    # at end of run
    chunk = buf.flush_remaining()
    if chunk is not None:
        log_queue.put_nowait(chunk)
    log_queue.put_nowait(None)               # sentinel → logger process exits

Usage (logger process)
----------------------
    p = mp.Process(target=logger_process_fn,
                   args=(log_queue, out_path, metadata))
    p.start()
    ...
    p.join()
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

try:
    import h5py
    _HAS_H5PY = True
except ImportError:
    _HAS_H5PY = False

# ── dtype for one logged step ─────────────────────────────────────────────────

_DTYPE = np.dtype([
    ("t",        np.float64),       # wall-clock timestamp (perf_counter)
    ("q",        np.float32, (7,)), # joint positions  (rad)
    ("dq",       np.float32, (7,)), # joint velocities (rad/s)
    ("tau",      np.float32, (7,)), # applied torques  (Nm)
    ("ee_pos",   np.float32, (3,)), # EE position      (m)
    ("tgt_pos",  np.float32, (3,)), # chirp target pos (m)
    ("tgt_quat", np.float32, (4,)), # chirp target quat xyzw
])


# ── In-process buffer (runs inside OSC loop) ──────────────────────────────────

class SysidBuffer:
    """Accumulates rows in RAM; returns a chunk every `chunk_size` rows."""

    def __init__(self, chunk_size: int = 50) -> None:
        self.chunk_size = chunk_size
        self._rows: list[tuple] = []

    def append(
        self,
        t: float,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        ee_pos: np.ndarray,
        tgt_pos: np.ndarray,
        tgt_quat: np.ndarray,
    ) -> None:
        self._rows.append((t, q, dq, tau, ee_pos, tgt_pos, tgt_quat))

    def maybe_flush(self) -> np.ndarray | None:
        """Return a structured array chunk if chunk_size rows are ready."""
        if len(self._rows) >= self.chunk_size:
            return self._pack_and_clear()
        return None

    def flush_remaining(self) -> np.ndarray | None:
        """Return whatever is left (call once at end of run)."""
        if self._rows:
            return self._pack_and_clear()
        return None

    def _pack_and_clear(self) -> np.ndarray:
        rows = self._rows
        self._rows = []
        arr = np.empty(len(rows), dtype=_DTYPE)
        for i, (t, q, dq, tau, ee_pos, tgt_pos, tgt_quat) in enumerate(rows):
            arr[i]["t"]        = t
            arr[i]["q"]        = q
            arr[i]["dq"]       = dq
            arr[i]["tau"]      = tau
            arr[i]["ee_pos"]   = ee_pos
            arr[i]["tgt_pos"]  = tgt_pos
            arr[i]["tgt_quat"] = tgt_quat
        return arr


# ── Logger process ────────────────────────────────────────────────────────────

def logger_process_fn(
    queue: mp.Queue,
    out_path: str,
    metadata: dict,
) -> None:
    """Runs in a separate process. Dequeues chunks and writes to disk.

    Receives np.ndarray chunks (structured _DTYPE) from the queue.

    Special messages (dicts):
        {"new_file": path, "metadata": dict}  — flush current file and start a new one.
        None                                   — flush current file and exit.

    This allows multiple chirp runs per session without restarting the process.
    """
    def _flush(chunks, total_rows, path, meta):
        if not chunks:
            print(f"[logger] no data for {path}, skipping")
            return
        data = np.concatenate(chunks)
        if _HAS_H5PY:
            _save_hdf5(Path(path).with_suffix(".h5"), data, meta)
        else:
            _save_npz(Path(path).with_suffix(".npz"), data, meta)
        print(f"[logger] saved {total_rows} rows → {path}")

    cur_path  = out_path
    cur_meta  = metadata
    chunks: list[np.ndarray] = []
    total_rows = 0

    Path(cur_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"[logger] started → {cur_path}")

    while True:
        msg = queue.get()

        if msg is None:
            # sentinel — flush and exit
            _flush(chunks, total_rows, cur_path, cur_meta)
            break

        if isinstance(msg, dict) and "flush" in msg:
            # flush current file immediately (chirp just ended)
            _flush(chunks, total_rows, cur_path, cur_meta)
            chunks     = []
            total_rows = 0
            continue

        if isinstance(msg, dict) and "new_file" in msg:
            # switch to new file path (sent before chirp starts)
            cur_path   = msg["new_file"]
            cur_meta   = msg.get("metadata", cur_meta)
            chunks     = []
            total_rows = 0
            Path(cur_path).parent.mkdir(parents=True, exist_ok=True)
            print(f"[logger] new file → {cur_path}")
            continue

        # normal data chunk
        chunks.append(msg)
        total_rows += len(msg)
        print(f"[logger] received chunk  total={total_rows} rows")


def _save_hdf5(path: Path, data: np.ndarray, metadata: dict) -> None:
    import h5py
    with h5py.File(path, "w") as f:
        # one dataset per field for easy slicing
        for field in data.dtype.names:
            f.create_dataset(field, data=data[field], compression="gzip")
        for k, v in metadata.items():
            f.attrs[k] = v
    print(f"[logger] HDF5 saved → {path}")


def _save_npz(path: Path, data: np.ndarray, metadata: dict) -> None:
    arrays = {field: data[field] for field in data.dtype.names}
    arrays.update({f"meta_{k}": np.array(v) for k, v in metadata.items()})
    np.savez_compressed(str(path), **arrays)
    print(f"[logger] npz saved → {path}")

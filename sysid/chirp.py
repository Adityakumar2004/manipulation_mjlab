"""Chirp signal generator for sys-id data collection.

Produces a linearly frequency-swept sinusoid in one Cartesian axis,
with smooth ramp-in and ramp-out tapers.

Usage:
    gen = ChirpGenerator(axis="z", A=0.03, f_min=0.1, f_max=2.0,
                         duration=40.0, ramp=2.0)
    target_pos, target_quat = gen.target(t, ee0_pos, ee0_quat)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


AXES = {"x": 0, "y": 1, "z": 2}


class ChirpGenerator:
    """Linear chirp in one Cartesian axis around a fixed home pose.

    Args:
        axis:     which axis to oscillate — "x", "y", or "z"
        A:        peak amplitude in metres (default 0.03 m)
        f_min:    start frequency in Hz   (default 0.1 Hz)
        f_max:    end frequency in Hz     (default 2.0 Hz)
        duration: total chirp duration in seconds (default 40.0 s)
        ramp:     taper duration at start and end in seconds (default 2.0 s)
    """

    def __init__(
        self,
        axis: str = "z",
        A: float = 0.03,
        f_min: float = 0.1,
        f_max: float = 2.0,
        duration: float = 40.0,
        ramp: float = 2.0,
    ) -> None:
        assert axis in AXES, f"axis must be one of {list(AXES)}"
        assert ramp * 2 < duration, "ramp*2 must be less than duration"

        self.axis     = axis
        self.axis_idx = AXES[axis]
        self.A        = A
        self.f_min    = f_min
        self.f_max    = f_max
        self.duration = duration
        self.ramp     = ramp

    # ------------------------------------------------------------------

    def _taper(self, t: float) -> float:
        """Smooth amplitude taper: ramps from 0→1 at start, 1→0 at end."""
        if t <= 0.0:
            return 0.0
        if t < self.ramp:
            # ramp in: raised-cosine  0 → 1
            return 0.5 * (1.0 - np.cos(np.pi * t / self.ramp))
        if t > self.duration - self.ramp:
            # ramp out: raised-cosine  1 → 0
            t_out = t - (self.duration - self.ramp)
            return 0.5 * (1.0 + np.cos(np.pi * t_out / self.ramp))
        if t >= self.duration:
            return 0.0
        return 1.0

    def _phase(self, t: float) -> float:
        """Instantaneous phase of a linear frequency sweep."""
        # f(t) = f_min + (f_max - f_min) * t / duration
        # phase = 2π ∫₀ᵗ f(τ) dτ = 2π [f_min*t + (f_max-f_min)*t²/(2*duration)]
        return 2.0 * np.pi * (
            self.f_min * t
            + (self.f_max - self.f_min) * t ** 2 / (2.0 * self.duration)
        )

    def displacement(self, t: float) -> float:
        """Signed displacement along the chirp axis at time t (metres)."""
        return self.A * self._taper(t) * np.sin(self._phase(t))

    def target(
        self,
        t: float,
        ee0_pos: np.ndarray,
        ee0_quat_xyzw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (target_pos (3,), target_quat_xyzw (4,)) at time t.

        ee0_pos        — EE position after settle (chirp centre)
        ee0_quat_xyzw  — EE orientation after settle (held fixed)
        """
        pos = ee0_pos.copy()
        pos[self.axis_idx] += self.displacement(t)
        return pos, ee0_quat_xyzw.copy()

    def done(self, t: float) -> bool:
        return t >= self.duration

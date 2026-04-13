"""Chirp signal generator for sys-id data collection.

Produces a linearly frequency-swept sinusoid in translation and/or rotation,
with smooth ramp-in and ramp-out tapers.

Usage:
    gen = ChirpGenerator(
        trans_axis="z", rot_axis="x",
        A_trans=0.03, A_rot=0.1,
        f_min=0.1, f_max=2.0, duration=40.0, ramp=2.0,
    )
    target_pos, target_quat = gen.target(t, ee0_pos, ee0_quat)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


AXES = {"x": np.array([1., 0., 0.]),
        "y": np.array([0., 1., 0.]),
        "z": np.array([0., 0., 1.])}


class ChirpGenerator:
    """Linear chirp in translation and/or rotation around a fixed home pose.

    Args:
        trans_axis:  which axis to translate — "x", "y", "z", or None
        rot_axis:    which axis to rotate about — "x", "y", "z", or None
        A_trans:     peak translation amplitude in metres (default 0.03 m)
        A_rot:       peak rotation amplitude in radians (default 0.1 rad)
        f_min:       start frequency in Hz   (default 0.1 Hz)
        f_max:       end frequency in Hz     (default 2.0 Hz)
        duration:    total chirp duration in seconds (default 40.0 s)
        ramp:        taper duration at start and end in seconds (default 2.0 s)

    At least one of trans_axis or rot_axis must be set.
    Both can be set simultaneously for combined excitation.
    """

    def __init__(
        self,
        trans_axis: str | None = "z",
        rot_axis:   str | None = None,
        A_trans:    float = 0.03,
        A_rot:      float = 0.1,
        f_min:      float = 0.1,
        f_max:      float = 2.0,
        duration:   float = 40.0,
        ramp:       float = 2.0,
    ) -> None:
        assert trans_axis is None or trans_axis in AXES, \
            f"trans_axis must be one of {list(AXES)} or None"
        assert rot_axis is None or rot_axis in AXES, \
            f"rot_axis must be one of {list(AXES)} or None"
        assert trans_axis is not None or rot_axis is not None, \
            "at least one of trans_axis or rot_axis must be set"
        assert ramp * 2 < duration, "ramp*2 must be less than duration"

        self.trans_axis = trans_axis
        self.rot_axis   = rot_axis
        self.A_trans    = A_trans
        self.A_rot      = A_rot
        self.f_min      = f_min
        self.f_max      = f_max
        self.duration   = duration
        self.ramp       = ramp

    # ------------------------------------------------------------------

    def _taper(self, t: float) -> float:
        """Smooth amplitude taper: ramps from 0→1 at start, 1→0 at end."""
        if t <= 0.0:
            return 0.0
        if t < self.ramp:
            return 0.5 * (1.0 - np.cos(np.pi * t / self.ramp))
        if t > self.duration - self.ramp:
            t_out = t - (self.duration - self.ramp)
            return 0.5 * (1.0 + np.cos(np.pi * t_out / self.ramp))
        if t >= self.duration:
            return 0.0
        return 1.0

    def _phase(self, t: float) -> float:
        """Instantaneous phase of a linear frequency sweep."""
        return 2.0 * np.pi * (
            self.f_min * t
            + (self.f_max - self.f_min) * t ** 2 / (2.0 * self.duration)
        )

    def target(
        self,
        t: float,
        ee0_pos: np.ndarray,
        ee0_quat_xyzw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (target_pos (3,), target_quat_xyzw (4,)) at time t."""
        s = self._taper(t) * np.sin(self._phase(t))

        # ── translation ───────────────────────────────────────────────
        pos = ee0_pos.copy()
        if self.trans_axis is not None:
            pos += self.A_trans * s * AXES[self.trans_axis]

        # ── rotation ──────────────────────────────────────────────────
        if self.rot_axis is not None:
            angle     = self.A_rot * s
            delta_rot = Rotation.from_rotvec(angle * AXES[self.rot_axis])
            quat = (delta_rot * Rotation.from_quat(ee0_quat_xyzw)).as_quat()
        else:
            quat = ee0_quat_xyzw.copy()

        return pos, quat

    def done(self, t: float) -> bool:
        return t >= self.duration

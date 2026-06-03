"""Joint-space excitation signal generators.

Two signal types:
  JointChirp    — linearly frequency-swept sinusoidal torque with smooth taper
  JointConstant — step torque: positive half then negative half

Both compute a scalar torque at time t for a single joint.
The caller is responsible for adding this to a PD hold baseline.
"""

from __future__ import annotations

import numpy as np


class JointChirp:
    """Linear chirp torque for one joint.

    Args:
        amp:      peak amplitude in Nm
        f_min:    start frequency in Hz (default 0.1)
        f_max:    end frequency in Hz   (default 5.0)
        duration: total duration in seconds (default 15.0)
        ramp:     taper duration at each end in seconds (default 1.5)
    """

    def __init__(
        self,
        amp:      float,
        f_min:    float = 0.1,
        f_max:    float = 5.0,
        duration: float = 15.0,
        ramp:     float = 1.5,
    ) -> None:
        assert ramp * 2 < duration, "ramp*2 must be less than duration"
        self.amp      = amp
        self.f_min    = f_min
        self.f_max    = f_max
        self.duration = duration
        self.ramp     = ramp

    def _taper(self, t: float) -> float:
        if t <= 0.0 or t >= self.duration:
            return 0.0
        if t < self.ramp:
            return 0.5 * (1.0 - np.cos(np.pi * t / self.ramp))
        if t > self.duration - self.ramp:
            t_out = t - (self.duration - self.ramp)
            return 0.5 * (1.0 + np.cos(np.pi * t_out / self.ramp))
        return 1.0

    def torque(self, t: float) -> float:
        """Chirp torque at time t (seconds from excitation start)."""
        phase = 2.0 * np.pi * (
            self.f_min * t
            + (self.f_max - self.f_min) * t**2 / (2.0 * self.duration)
        )
        return self.amp * self._taper(t) * np.sin(phase)

    def done(self, t: float) -> bool:
        return t >= self.duration


class JointConstant:
    """Step torque: +amp for first half, -amp for second half.

    Args:
        amp:      step amplitude in Nm
        duration: total duration in seconds (default 10.0)
        ramp:     linear ramp-in/out at each transition in seconds (default 0.2)
    """

    def __init__(
        self,
        amp:      float,
        duration: float = 10.0,
        ramp:     float = 0.2,
    ) -> None:
        self.amp      = amp
        self.duration = duration
        self.ramp     = ramp
        self._half    = duration / 2.0

    def torque(self, t: float) -> float:
        """Step torque at time t (seconds from excitation start)."""
        if t <= 0.0 or t >= self.duration:
            return 0.0

        # Smooth ramp at boundaries: t=0, t=half, t=duration
        def _ramp_factor(dt: float) -> float:
            if dt < self.ramp:
                return dt / self.ramp
            return 1.0

        if t < self._half:
            sign = 1.0
            dt_near = min(t, self._half - t)
        else:
            sign = -1.0
            dt_near = min(t - self._half, self.duration - t)

        return sign * self.amp * _ramp_factor(dt_near)

    def done(self, t: float) -> bool:
        return t >= self.duration

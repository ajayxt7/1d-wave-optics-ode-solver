"""Fourth-order Runge-Kutta solver applied to the simple harmonic oscillator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

Derivative = Callable[[float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class OscillatorResult:
    """Numerical and analytical oscillator solutions in SI units."""

    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    analytical_position: np.ndarray
    absolute_error: np.ndarray

    @property
    def max_absolute_error(self) -> float:
        """Largest absolute position error, in metres."""
        return float(self.absolute_error.max())


def rk4_step(
    derivative: Derivative, t: float, state: np.ndarray, dt: float
) -> np.ndarray:
    """Advance the state by one classical RK4 step."""
    k1 = derivative(t, state)
    k2 = derivative(t + dt / 2, state + dt * k1 / 2)
    k3 = derivative(t + dt / 2, state + dt * k2 / 2)
    k4 = derivative(t + dt, state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def solve_rk4(
    derivative: Derivative, initial_state: np.ndarray, time: np.ndarray
) -> np.ndarray:
    """Solve dy/dt = derivative(t, y) and return one state per time value."""
    states = np.empty((len(time), len(initial_state)))
    states[0] = initial_state
    for i in range(len(time) - 1):
        states[i + 1] = rk4_step(
            derivative, time[i], states[i], time[i + 1] - time[i]
        )
    return states


def analytical_position(
    time: np.ndarray, omega: float, x0: float, v0: float
) -> np.ndarray:
    """Return x(t) = x0 cos(omega t) + (v0 / omega) sin(omega t)."""
    return x0 * np.cos(omega * time) + (v0 / omega) * np.sin(omega * time)


def simulate_oscillator(
    omega: float = 2.0,
    duration: float = 20.0,
    dt: float = 0.05,
    x0: float = 1.0,
    v0: float = 0.0,
) -> OscillatorResult:
    """Solve dx/dt = v, dv/dt = -omega^2 x and compare with the exact result.

    If duration is not a whole multiple of dt, the step is reduced slightly so
    that the simulation ends exactly at the requested duration.
    """
    for name, value in (("omega", omega), ("duration", duration), ("dt", dt)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be a positive, finite number (got {value})."
            )
    for name, value in (("x0", x0), ("v0", v0)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite (got {value}).")
    if dt > duration:
        raise ValueError("dt must not be larger than duration.")
    # RK4 is unstable for undamped oscillations when omega * dt > 2 * sqrt(2).
    if omega * dt > 2 * math.sqrt(2):
        raise ValueError("omega * dt exceeds the RK4 stability limit; reduce dt.")

    # The small tolerance stops rounding error from adding a spurious step.
    num_steps = math.ceil(duration / dt - 1e-9)
    time = np.linspace(0.0, duration, num_steps + 1)

    def derivative(_t: float, state: np.ndarray) -> np.ndarray:
        position, velocity = state
        return np.array([velocity, -(omega**2) * position])

    states = solve_rk4(derivative, np.array([x0, v0], dtype=float), time)
    exact = analytical_position(time, omega, x0, v0)
    return OscillatorResult(
        time=time,
        position=states[:, 0],
        velocity=states[:, 1],
        analytical_position=exact,
        absolute_error=np.abs(states[:, 0] - exact),
    )

"""One-dimensional scalar Fresnel diffraction from a single slit.

All lengths are in metres. Propagation uses the Fourier transfer-function
method: U(x, z) = IFFT{ FFT{U(x, 0)} * H(f) }.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import fresnel


@dataclass(frozen=True)
class DiffractionResult:
    """Fields and intensities produced by one diffraction simulation."""

    x: np.ndarray
    aperture: np.ndarray
    field: np.ndarray
    intensity: np.ndarray
    normalized_intensity: np.ndarray


def _require_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive, finite number (got {value}).")


def create_spatial_grid(window_size: float, num_points: int) -> np.ndarray:
    """Return a uniform periodic grid covering [-window/2, window/2)."""
    _require_positive("window_size", window_size)
    if isinstance(num_points, bool) or not isinstance(num_points, (int, np.integer)):
        raise ValueError("num_points must be an integer.")
    if num_points < 16 or num_points % 2 != 0:
        raise ValueError("num_points must be an even integer of at least 16.")
    dx = window_size / num_points
    return (np.arange(num_points) - num_points // 2) * dx


def create_slit_aperture(x: np.ndarray, slit_width: float) -> np.ndarray:
    """Return the complex field just after a uniformly lit, centred slit.

    Each sample is weighted by the fraction of its grid cell that is open, so
    the discrete slit has the requested width even if an edge splits a cell.
    """
    _require_positive("slit_width", slit_width)
    dx = x[1] - x[0]
    if slit_width >= len(x) * dx:
        raise ValueError("slit_width must be smaller than the simulation window.")
    if slit_width < 4 * dx:
        raise ValueError(
            "slit_width must span at least 4 grid cells; "
            "increase num_points or reduce window_size."
        )
    open_fraction = np.clip((slit_width / 2 - np.abs(x)) / dx + 0.5, 0.0, 1.0)
    return open_fraction.astype(complex)


def fresnel_transfer_function(
    frequencies: np.ndarray, wavelength: float, distance: float
) -> np.ndarray:
    """Return H(f) = exp(i k z) exp(-i pi lambda z f^2)."""
    _require_positive("wavelength", wavelength)
    _require_positive("distance", distance)
    wavenumber = 2 * np.pi / wavelength
    return np.exp(1j * wavenumber * distance) * np.exp(
        -1j * np.pi * wavelength * distance * frequencies**2
    )


def propagate_fresnel(
    field: np.ndarray, dx: float, wavelength: float, distance: float
) -> np.ndarray:
    """Propagate a sampled complex field over the given distance."""
    _require_positive("dx", dx)
    frequencies = np.fft.fftfreq(len(field), d=dx)
    transfer = fresnel_transfer_function(frequencies, wavelength, distance)
    return np.fft.ifft(np.fft.fft(field) * transfer)


def max_sampled_distance(
    window_size: float, num_points: int, wavelength: float
) -> float:
    """Largest distance for which H(f) is adequately sampled: L * dx / lambda."""
    return window_size * (window_size / num_points) / wavelength


def analytical_slit_intensity(
    x: np.ndarray, slit_width: float, wavelength: float, distance: float
) -> np.ndarray:
    """Return the exact Fresnel-integral intensity, relative to incident light."""
    scale = math.sqrt(2 / (wavelength * distance))
    s_upper, c_upper = fresnel(scale * (x + slit_width / 2))
    s_lower, c_lower = fresnel(scale * (x - slit_width / 2))
    return 0.5 * ((c_upper - c_lower) ** 2 + (s_upper - s_lower) ** 2)


def simulate_single_slit(
    wavelength: float = 633e-9,
    slit_width: float = 0.5e-3,
    distance: float = 0.1,
    window_size: float = 20e-3,
    num_points: int = 4096,
) -> DiffractionResult:
    """Simulate unit-amplitude monochromatic light passing through a slit."""
    _require_positive("wavelength", wavelength)
    _require_positive("distance", distance)
    x = create_spatial_grid(window_size, num_points)
    aperture = create_slit_aperture(x, slit_width)
    field = propagate_fresnel(aperture, x[1] - x[0], wavelength, distance)
    intensity = np.abs(field) ** 2
    return DiffractionResult(
        x=x,
        aperture=aperture,
        field=field,
        intensity=intensity,
        normalized_intensity=intensity / intensity.max(),
    )

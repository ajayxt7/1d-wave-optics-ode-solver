# 1D Wave Optics & Numerical ODE Solver

## Overview

A personal computational physics project in Python with two modules: Fresnel diffraction from a single slit, and a hand-written fourth-order Runge-Kutta (RK4) solver applied to the simple harmonic oscillator. Both are checked against analytical solutions.

> All outputs are mathematical simulation results, not laboratory measurements.

## Objectives

- Simulate one-dimensional Fresnel diffraction.
- Solve ordinary differential equations numerically.
- Compare numerical results with analytical solutions.
- Plot and export the results.

## Features

- Complex-field propagation with NumPy FFTs
- Manual RK4 implementation that accepts any first-order ODE system
- Adjustable parameters with input validation
- Four PNG plots and two CSV files with units in the column names
- Automated tests with pytest

## Physics Background

**Diffraction.** Monochromatic light passing through a slit spreads and interferes. The scalar Fresnel approximation describes this at moderate distances when light travels at small angles to the optical axis. The Fresnel number `(a/2)^2 / (lambda z)`, for slit width `a`, indicates the regime: around 1 is near-field, and much less than 1 approaches the far field.

**Oscillator.** An undamped harmonic oscillator has a restoring acceleration proportional to its displacement. Its exact solution is known, which makes it a useful test for an ODE solver.

## Mathematical Models

Fresnel transfer function, with `k = 2 pi / lambda`:

```text
H(f)    = exp(i k z) * exp(-i pi lambda z f^2)
U(x, z) = IFFT{ FFT{U(x, 0)} * H(f) }
I(x, z) = |U(x, z)|^2
```

Harmonic oscillator:

```text
dx/dt = v
dv/dt = -omega^2 x
x(t)  = x0 cos(omega t) + (v0 / omega) sin(omega t)
```

## Numerical Methods

- **Aperture:** edge samples are weighted by the open fraction of their grid cell, so the slit keeps its requested width.
- **Diffraction check:** the FFT result is compared with the Fresnel-integral solution from `scipy.special.fresnel`.
- **RK4:** each step combines four derivative evaluations. The global error scales as `dt^4`.
- **Time grid:** if the duration is not a multiple of `dt`, the step is reduced slightly to end at the exact duration.

## Project Structure

```text
1d-wave-optics-ode-solver/
├── README.md
├── requirements.txt
├── pytest.ini
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── wave_optics.py
│   ├── ode_solver.py
│   └── main.py
├── tests/
│   ├── test_wave_optics.py
│   └── test_ode_solver.py
├── outputs/
│   └── .gitkeep
└── GITHUB_UPLOAD_GUIDE.txt
```

## Installation Instructions

Requires Python 3.9 or newer.

```bash
git clone https://github.com/ajayxt7/1d-wave-optics-ode-solver.git
cd 1d-wave-optics-ode-solver
python -m pip install -r requirements.txt
```

## How to Run

From the project root:

```bash
python -m src.main
```

With custom parameters:

```bash
python -m src.main --wavelength 532e-9 --slit-width 0.4e-3 --omega 3 --dt 0.01
```

Files written to `outputs/`:

- `aperture_profile.png`
- `fresnel_diffraction_intensity.png`
- `rk4_vs_analytical.png`
- `numerical_error.png`
- `diffraction_results.csv`
- `oscillator_results.csv`

## Simulation Parameters

| Option | Default | Unit |
|---|---|---|
| `--wavelength` | 633e-9 | m |
| `--slit-width` | 0.5e-3 | m |
| `--distance` | 0.1 | m |
| `--window-size` | 20e-3 | m |
| `--grid-points` | 4096 | even integer |
| `--omega` | 2.0 | rad/s |
| `--duration` | 20.0 | s |
| `--dt` | 0.05 | s |
| `--x0` | 1.0 | m |
| `--v0` | 0.0 | m/s |
| `--output-dir` | `outputs` | folder |

## Sample Results

Simulation results with the default parameters:

| Quantity | Value |
|---|---|
| Fresnel number | 0.987 |
| Peak intensity relative to incident light | 1.5970 |
| Maximum difference from Fresnel-integral intensity | 7.13e-04 |
| RK4 maximum absolute error | 3.279e-05 m |

## Testing

```bash
python -m pytest
```

The tests cover grid and aperture generation, energy conservation, agreement with analytical solutions, fourth-order convergence, invalid inputs, and output files.

## Limitations

- The model is scalar and paraxial. It ignores polarization and is unsuitable for wavelength-sized slits or large diffraction angles.
- The slit is ideal, infinitely long, and uniformly lit by fully coherent light.
- FFTs assume a periodic window, so light reaching one edge wraps to the other. The program warns when `distance` exceeds the transfer-function sampling limit `window_size^2 / (grid_points * wavelength)`.
- RK4 does not conserve oscillator energy exactly, so errors grow over long runs.
- The results have not been compared with physical experiments.

## Future Improvements

- Double slits and gratings
- Two-dimensional apertures
- Damped and driven oscillators
- Adaptive time steps

## Technologies Used

Python, NumPy, SciPy, Matplotlib, pytest

## Author

Ajay Bharti

"""Command-line application. Run from the project root: python -m src.main"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np

from src.ode_solver import OscillatorResult, simulate_oscillator
from src.wave_optics import (
    DiffractionResult,
    analytical_slit_intensity,
    max_sampled_distance,
    simulate_single_slit,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read simulation parameters from the command line."""
    parser = argparse.ArgumentParser(
        description="1D Fresnel diffraction and RK4 oscillator simulations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    optics = parser.add_argument_group("wave optics")
    optics.add_argument("--wavelength", type=float, default=633e-9, help="metres")
    optics.add_argument("--slit-width", type=float, default=0.5e-3, help="metres")
    optics.add_argument("--distance", type=float, default=0.1, help="metres")
    optics.add_argument("--window-size", type=float, default=20e-3, help="metres")
    optics.add_argument("--grid-points", type=int, default=4096, help="even integer")
    ode = parser.add_argument_group("harmonic oscillator")
    ode.add_argument("--omega", type=float, default=2.0, help="rad/s")
    ode.add_argument("--duration", type=float, default=20.0, help="seconds")
    ode.add_argument("--dt", type=float, default=0.05, help="seconds")
    ode.add_argument("--x0", type=float, default=1.0, help="metres")
    ode.add_argument("--v0", type=float, default=0.0, help="metres/second")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    args.parser = parser
    return args


def save_plot(
    path: Path, curves: list[tuple], title: str, xlabel: str, ylabel: str,
    xlim: tuple[float, float] | None = None,
) -> None:
    """Save a line plot; each curve is (x, y, label, line style)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for x, y, label, style in curves:
        ax.plot(x, y, style, label=label)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if xlim is not None:
        ax.set_xlim(xlim)
    if len(curves) > 1:
        ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_csv(path: Path, columns: dict[str, np.ndarray]) -> None:
    """Save equal-length arrays as a CSV file with a header row."""
    np.savetxt(
        path, np.column_stack(list(columns.values())),
        delimiter=",", header=",".join(columns), comments="", fmt="%.10e",
    )


def export_diffraction(
    result: DiffractionResult, reference: np.ndarray, args: argparse.Namespace
) -> None:
    """Write the diffraction plots and CSV file."""
    x_mm = result.x * 1e3
    # Show the slit plus the region reached by the first few side lobes.
    half_view = args.slit_width / 2 + 4 * args.wavelength * args.distance / args.slit_width
    half_view = min(max(half_view, args.slit_width), args.window_size / 2) * 1e3
    view = (-half_view, half_view)
    save_plot(
        args.output_dir / "aperture_profile.png",
        [(x_mm, result.aperture.real, "Aperture", "-")],
        "Single-slit aperture (simulation input)",
        "Position x (mm)", "Field amplitude (relative)", view,
    )
    save_plot(
        args.output_dir / "fresnel_diffraction_intensity.png",
        [
            (x_mm, result.normalized_intensity, "FFT transfer function", "-"),
            (x_mm, reference / result.intensity.max(), "Fresnel integrals", "--"),
        ],
        f"Simulated Fresnel diffraction at z = {args.distance:g} m",
        "Position x (mm)", "Normalized intensity", view,
    )
    save_csv(
        args.output_dir / "diffraction_results.csv",
        {
            "position_m": result.x,
            "aperture_amplitude_relative": result.aperture.real,
            "field_real_relative": result.field.real,
            "field_imag_relative": result.field.imag,
            "intensity_relative": result.intensity,
            "normalized_intensity": result.normalized_intensity,
        },
    )


def export_oscillator(result: OscillatorResult, output_dir: Path) -> None:
    """Write the oscillator plots and CSV file."""
    save_plot(
        output_dir / "rk4_vs_analytical.png",
        [
            (result.time, result.position, "RK4", "-"),
            (result.time, result.analytical_position, "Analytical", "--"),
        ],
        "Harmonic oscillator: RK4 and analytical solutions",
        "Time (s)", "Position (m)",
    )
    save_plot(
        output_dir / "numerical_error.png",
        [(result.time, result.absolute_error, "Absolute error", "-")],
        "RK4 absolute position error", "Time (s)", "Absolute error (m)",
    )
    save_csv(
        output_dir / "oscillator_results.csv",
        {
            "time_s": result.time,
            "position_rk4_m": result.position,
            "velocity_rk4_m_per_s": result.velocity,
            "position_analytical_m": result.analytical_position,
            "absolute_error_m": result.absolute_error,
        },
    )


def main(argv: list[str] | None = None) -> None:
    """Run both simulations and write all output files."""
    args = parse_arguments(argv)
    try:
        optics = simulate_single_slit(
            args.wavelength, args.slit_width, args.distance,
            args.window_size, args.grid_points,
        )
        oscillator = simulate_oscillator(
            args.omega, args.duration, args.dt, args.x0, args.v0
        )
    except ValueError as error:
        args.parser.error(str(error))

    limit = max_sampled_distance(args.window_size, args.grid_points, args.wavelength)
    if args.distance > limit:
        print(
            f"Warning: distance exceeds the {limit:.3g} m sampling limit for this "
            "grid. Use a larger window to avoid wrap-around artefacts."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = analytical_slit_intensity(
        optics.x, args.slit_width, args.wavelength, args.distance
    )
    export_diffraction(optics, reference, args)
    export_oscillator(oscillator, args.output_dir)

    fresnel_number = (args.slit_width / 2) ** 2 / (args.wavelength * args.distance)
    difference = np.max(np.abs(optics.intensity - reference))
    print(f"Fresnel number: {fresnel_number:.3f}")
    print(f"Peak intensity relative to incident light: {optics.intensity.max():.4f}")
    print(f"Max difference from Fresnel-integral intensity: {difference:.2e}")
    print(f"RK4 maximum absolute error: {oscillator.max_absolute_error:.3e} m")
    print(f"Outputs saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

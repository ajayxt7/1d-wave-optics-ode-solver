import numpy as np
import pytest

from src.main import main
from src.ode_solver import simulate_oscillator


def test_initial_condition():
    result = simulate_oscillator(x0=0.3, v0=-1.2)
    assert result.time[0] == 0
    assert result.position[0] == 0.3
    assert result.velocity[0] == -1.2


def test_matches_analytical_solution():
    result = simulate_oscillator(omega=2, duration=10, dt=0.01, x0=1, v0=0.5)
    assert result.max_absolute_error < 1e-6


def test_error_shows_fourth_order_convergence():
    coarse = simulate_oscillator(dt=0.05).max_absolute_error
    fine = simulate_oscillator(dt=0.025).max_absolute_error
    assert fine < coarse
    assert np.log2(coarse / fine) == pytest.approx(4, abs=0.2)


def test_time_grid_ends_at_duration():
    result = simulate_oscillator(duration=1, dt=0.3)
    assert result.time[-1] == 1
    assert np.max(np.diff(result.time)) <= 0.3
    assert len(simulate_oscillator(duration=0.3, dt=0.1).time) == 4


@pytest.mark.parametrize(
    "parameters",
    [
        {"omega": 0},
        {"duration": -1},
        {"dt": 0},
        {"dt": float("nan")},
        {"duration": 1, "dt": 2},
        {"omega": 100, "dt": 0.05},
        {"x0": float("inf")},
        {"v0": float("nan")},
    ],
)
def test_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        simulate_oscillator(**parameters)


def test_application_writes_all_outputs(tmp_path):
    main(["--output-dir", str(tmp_path)])
    assert {path.name for path in tmp_path.iterdir()} == {
        "aperture_profile.png",
        "fresnel_diffraction_intensity.png",
        "rk4_vs_analytical.png",
        "numerical_error.png",
        "diffraction_results.csv",
        "oscillator_results.csv",
    }

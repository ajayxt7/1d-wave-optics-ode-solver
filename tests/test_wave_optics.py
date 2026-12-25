import numpy as np
import pytest

from src.wave_optics import (
    analytical_slit_intensity,
    create_slit_aperture,
    create_spatial_grid,
    simulate_single_slit,
)


def test_spatial_grid():
    x = create_spatial_grid(0.02, 1024)
    assert len(x) == 1024
    assert x[0] == pytest.approx(-0.01)
    assert x[512] == 0
    assert np.allclose(np.diff(x), 0.02 / 1024)


@pytest.mark.parametrize("width", [0.5e-3, 0.777e-3])
def test_aperture_has_requested_width(width):
    x = create_spatial_grid(0.02, 4096)
    aperture = create_slit_aperture(x, width)
    assert np.iscomplexobj(aperture)
    assert aperture[2048] == 1
    assert aperture[0] == 0
    assert aperture.real.sum() * (x[1] - x[0]) == pytest.approx(width)


def test_output_dimensions_and_finite_values():
    result = simulate_single_slit(num_points=2048)
    for values in (result.x, result.aperture, result.field, result.intensity):
        assert values.shape == (2048,)
    assert np.all(np.isfinite(result.intensity))
    assert np.all(result.intensity >= 0)


def test_normalized_maximum_is_one():
    assert simulate_single_slit().normalized_intensity.max() == pytest.approx(1)


def test_propagation_conserves_energy():
    result = simulate_single_slit()
    assert np.sum(result.intensity) == pytest.approx(
        np.sum(np.abs(result.aperture) ** 2)
    )


def test_matches_fresnel_integral_solution():
    result = simulate_single_slit()
    exact = analytical_slit_intensity(result.x, 0.5e-3, 633e-9, 0.1)
    assert np.max(np.abs(result.intensity - exact)) < 0.02


@pytest.mark.parametrize(
    "parameters",
    [
        {"wavelength": 0},
        {"wavelength": float("nan")},
        {"slit_width": -1e-3},
        {"slit_width": 1e-6},
        {"slit_width": 0.03},
        {"distance": 0},
        {"window_size": float("inf")},
        {"num_points": 1001},
        {"num_points": 8},
        {"num_points": 1024.5},
    ],
)
def test_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        simulate_single_slit(**parameters)

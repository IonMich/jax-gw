"""Independent numerical/physical controls for the opt-in JAX contraction."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_gw.pipes.stationary_angular import known_noise_full_channel_fisher
from jax_gw.pipes.stationary_angular_jax import (
    known_noise_full_channel_fisher_core as core,
    known_noise_full_channel_fisher_jit as compiled,
    prepare_known_noise_full_channel_fisher as prepare,
)


def inputs():
    frequencies = np.array([0.7, 1.1, 1.8])
    covariance = np.array([[2.1, 0.3 + 0.2j], [0.3 - 0.2j, 1.4]])
    derivatives = np.array(
        [
            [[0.8, 0.2 + 0.4j], [0.2 - 0.4j, -0.1]],
            [[0.3, -0.5j], [0.5j, 0.7]],
        ]
    )
    noise = np.array([0.9, 1.1, 1.4])[:, None, None] * covariance * 1e-40
    overlap = np.array([1.2, 0.8, 1.1])[:, None, None, None] * derivatives
    spectrum = np.array([[0.7, 1.2], [1.1, 0.9], [0.8, 1.3]])
    return overlap, noise, frequencies, spectrum, 2.3


def assert_relative(actual, expected, tolerance=3e-12):
    scale = np.max(np.abs(expected))
    assert np.max(np.abs(np.asarray(actual) - expected)) <= tolerance * scale


def test_numpy_jit_eager_and_diagnostics_on_nonuniform_physical_grid():
    values = inputs()
    prepared, diagnostics = prepare(*values)
    expected, reference_diagnostics = known_noise_full_channel_fisher(*values)
    assert_relative(core(*prepared), expected)
    assert_relative(compiled(*prepared), expected)
    np.testing.assert_allclose(
        diagnostics.condition_numbers, reference_diagnostics.condition_numbers
    )
    np.testing.assert_allclose(
        diagnostics.solve_residuals, reference_diagnostics.solve_residuals
    )
    np.testing.assert_array_equal(
        np.asarray(compiled(*prepared)), np.asarray(compiled(*prepared)).T
    )
    assert (
        np.linalg.eigvalsh(np.asarray(compiled(*prepared)) / np.max(np.abs(expected)))[
            0
        ]
        >= -1e-12
    )


def test_off_diagonal_factor_two_diagonal_indefinite_zero_and_dependent_modes():
    off_diagonal = np.array([[0, 2 + 3j], [2 - 3j, 0]])
    modes = np.stack(
        [off_diagonal, 2 * off_diagonal, np.zeros((2, 2)), np.diag([1, -2])]
    )
    g = np.broadcast_to(modes, (3, 4, 2, 2))
    n = np.broadcast_to(np.diag([3.0, 5.0]), (3, 2, 2))
    prepared, _ = prepare(g, n, [1, 1.4, 2], np.ones(3), 7)
    fisher = np.asarray(compiled(*prepared))
    np.testing.assert_allclose(fisher[0, 0], 7 * 2 * 13 / 15, rtol=2e-14)
    np.testing.assert_allclose(fisher[3, 3], 7 * (1 / 9 + 4 / 25), rtol=2e-14)
    np.testing.assert_array_equal(fisher[2], 0)
    np.testing.assert_allclose(fisher[1], 2 * fisher[0], rtol=2e-14)


def test_general_complex_nonunitary_channel_change():
    g, n, f, e, t = inputs()
    change = np.array([[1.2 + 0.1j, -0.4j], [0.3 + 0.2j, 0.9 - 0.1j]])
    transformed_g = np.einsum("ab,fmbc,dc->fmad", change, g, change.conj())
    transformed_n = np.einsum("ab,fbc,dc->fad", change, n, change.conj())
    original, _ = prepare(g, n, f, e, t)
    transformed, _ = prepare(transformed_g, transformed_n, f, e, t)
    assert_relative(compiled(*transformed), np.asarray(compiled(*original)))


@pytest.mark.parametrize("scale", [1e-80, 1e40])
def test_simultaneous_physical_rescaling_and_exposure(scale):
    g, n, f, e, t = inputs()
    original, _ = prepare(g, n, f, e, t)
    scaled, _ = prepare(g * scale, n * scale, f, e, 2 * t)
    assert_relative(compiled(*scaled), 2 * np.asarray(compiled(*original)))


def test_real_spectral_and_known_noise_gradients_against_independent_finite_difference():
    g, n, f, _, t = inputs()
    prepared, _ = prepare(g, n, f, np.ones_like(f), t)

    def parameterized(parameters):
        alpha, log_noise = parameters
        return core(
            prepared.overlap_derivatives,
            prepared.noise_covariance * jnp.exp(log_noise),
            prepared.frequencies_hz,
            jnp.broadcast_to((prepared.frequencies_hz**alpha)[:, None], g.shape[:2]),
            prepared.exposure_s,
        )

    point = np.array([-0.7, 0.17])
    derivative = np.asarray(jax.jit(jax.jacfwd(parameterized))(jnp.asarray(point)))
    for index in range(2):
        step = np.zeros(2)
        step[index] = 1e-5
        plus, minus = point + step, point - step
        fp = known_noise_full_channel_fisher(
            g, n * np.exp(plus[1]), f, f ** plus[0], t
        )[0]
        fm = known_noise_full_channel_fisher(
            g, n * np.exp(minus[1]), f, f ** minus[0], t
        )[0]
        assert_relative(derivative[:, :, index], (fp - fm) / (2e-5), tolerance=2e-8)
    assert_relative(
        derivative[:, :, 1], -2 * np.asarray(parameterized(jnp.asarray(point)))
    )
    parameters = jnp.asarray([[-0.7, 0.0], [-0.2, 0.2], [0.1, -0.1]])
    actual = jax.jit(jax.vmap(parameterized))(parameters)
    expected = np.stack([np.asarray(parameterized(p)) for p in parameters])
    assert_relative(actual, expected)


@pytest.mark.parametrize(
    "mutation",
    [
        "singular",
        "indefinite",
        "ill_conditioned",
        "nonhermitian_noise",
        "nonhermitian_derivative",
        "bad_frequency",
        "complex_spectrum",
        "bad_spectrum_shape",
        "negative_exposure",
        "vector_exposure",
        "nonfinite",
    ],
)
def test_host_rejects_invalid_physical_inputs(mutation):
    g, n, f, e, t = inputs()
    if mutation == "singular":
        n[:] = 0
    elif mutation == "indefinite":
        n[:, 0, 0] *= -1
    elif mutation == "ill_conditioned":
        n[:] = np.diag([1, 1e-12])
    elif mutation == "nonhermitian_noise":
        n[:, 0, 1] += 1e-40j
    elif mutation == "nonhermitian_derivative":
        g[:, :, 0, 1] += 1j
    elif mutation == "bad_frequency":
        f = f[::-1]
    elif mutation == "complex_spectrum":
        e = e.astype(complex)
    elif mutation == "bad_spectrum_shape":
        e = e[:, :, None]
    elif mutation == "negative_exposure":
        t = -1
    elif mutation == "vector_exposure":
        t = [1, 2]
    else:
        g[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        prepare(g, n, f, e, t)


def test_host_preparation_is_not_a_traced_operation():
    g, n, f, e, t = inputs()
    with pytest.raises(TypeError, match="host preparation"):
        jax.jit(lambda x: prepare(g, x, f, e, t)[0].noise_covariance)(jnp.asarray(n))


def test_core_rejects_float32_values_without_mutating_precision():
    prepared, _ = prepare(*inputs())
    enabled_before = jax.config.jax_enable_x64
    with pytest.raises(TypeError, match="float64"):
        core(
            *prepared._replace(
                frequencies_hz=prepared.frequencies_hz.astype(jnp.float32)
            )
        )
    assert jax.config.jax_enable_x64 == enabled_before


def test_import_and_validation_do_not_enable_x64():
    environment = dict(os.environ, JAX_ENABLE_X64="0", JAX_PLATFORMS="cpu")
    source = """
import jax
from jax_gw.pipes.stationary_angular_jax import prepare_known_noise_full_channel_fisher
assert not jax.config.jax_enable_x64
try:
    prepare_known_noise_full_channel_fisher(None, None, None, None, None)
except RuntimeError:
    pass
else:
    raise AssertionError('x64-disabled preparation did not reject')
assert not jax.config.jax_enable_x64
"""
    subprocess.run(
        [sys.executable, "-c", source], env=environment, check=True, timeout=30
    )

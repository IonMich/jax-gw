"""Independent controls for stationary full-channel angular inference."""

import numpy as np
import pytest

from jax_gw.pipes.stationary_angular import (
    known_noise_full_channel_fisher,
    prepare_retained_common_power_model,
    uniform_common_power_posterior,
)


def test_off_diagonal_derivative_recovers_positive_frequency_factor_two():
    frequencies = np.array([1.0, 2.0])
    derivative = np.array([[0, 2 + 3j], [2 - 3j, 0]], complex)
    overlap = np.broadcast_to(derivative, (2, 1, 2, 2))
    noise = np.broadcast_to(np.diag([3.0, 5.0]), (2, 2, 2))
    fisher, _ = known_noise_full_channel_fisher(
        overlap, noise, frequencies, np.ones(2), 7.0
    )
    expected = 7.0 * 2.0 * (2.0**2 + 3.0**2) / (3.0 * 5.0)
    np.testing.assert_allclose(fisher, [[expected]], rtol=2e-15, atol=0)


def test_general_complex_channel_change_preserves_full_fisher():
    frequencies = np.array([0.7, 1.1, 1.8])
    noise = np.array([[2.1, 0.3 + 0.2j], [0.3 - 0.2j, 1.4]], dtype=complex)
    derivatives = np.array(
        [
            [[0.8, 0.2 + 0.4j], [0.2 - 0.4j, -0.1]],
            [[0.3, -0.5j], [0.5j, 0.7]],
        ],
        dtype=complex,
    )
    noise_grid = np.broadcast_to(noise, (3, 2, 2))
    derivative_grid = np.broadcast_to(derivatives, (3, 2, 2, 2))
    spectral = np.array([[0.7, 1.2], [1.1, 0.9], [0.8, 1.3]])
    reference, _ = known_noise_full_channel_fisher(
        derivative_grid, noise_grid, frequencies, spectral, 2.3
    )
    change = np.array([[1.2 + 0.1j, -0.4j], [0.3 + 0.2j, 0.9 - 0.1j]])
    transformed_noise = np.einsum(
        "ab,fbc,dc->fad", change, noise_grid, change.conj(), optimize=True
    )
    transformed_derivatives = np.einsum(
        "ab,fmbc,dc->fmad", change, derivative_grid, change.conj(), optimize=True
    )
    transformed, _ = known_noise_full_channel_fisher(
        transformed_derivatives, transformed_noise, frequencies, spectral, 2.3
    )
    np.testing.assert_allclose(transformed, reference, rtol=2e-14, atol=2e-14)


def test_scalar_uniform_power_posterior_matches_analytic_reference():
    # Independently integrated N(q)=1.7+0.8q, z=1.3 gives these quantiles.
    whitened_z = np.array([1.3 / np.sqrt(1.7)])
    signal = np.array([[0.8 / 1.7]])
    posterior = uniform_common_power_posterior(
        whitened_z, signal, np.linspace(0, 4, 100_001), (0.0, 4.0)
    )
    expected = np.array([0.1827360424002181, 1.889247077353822, 3.777249215753032])
    np.testing.assert_allclose(
        posterior.quantiles_05_50_95, expected, atol=3e-8, rtol=0
    )
    np.testing.assert_allclose(
        np.trapezoid(posterior.density, posterior.q), 1, atol=2e-15
    )
    assert posterior.cdf[0] == 0 and posterior.cdf[-1] == 1


def test_retained_model_preserves_physical_scale_and_fixes_monopole():
    fisher = np.diag([12.0, 6.0, 3.0, 1.5])
    labels = np.array([[0, 0], [1, -1], [1, 0], [1, 1]])
    model = prepare_retained_common_power_model(fisher, labels)
    assert model.map_scale == np.trace(fisher) / 4
    np.testing.assert_allclose(
        model.map_scale
        * model.retained_basis
        @ np.diag(model.retained_eigenvalues)
        @ model.retained_basis.T,
        fisher,
    )
    assert np.linalg.matrix_rank(model.signal_covariance, tol=1e-12) == 3


def test_projection_cutoff_cannot_hide_indefinite_or_small_nonsymmetric_fisher():
    labels = np.array([[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="negative eigenvalue"):
        prepare_retained_common_power_model(
            np.diag([-0.5, 1.0]), labels, relative_eigencut=0.75
        )
    small_nonsymmetric = np.array([[1.0e-30, 4.0e-31], [0.0, 1.0e-30]])
    with pytest.raises(ValueError, match="symmetric"):
        prepare_retained_common_power_model(small_nonsymmetric, labels)


def test_small_negative_signal_covariance_is_not_hidden_by_absolute_floor():
    with pytest.raises(ValueError, match="positive semidefinite"):
        uniform_common_power_posterior(
            np.array([1.0]),
            np.array([[-1.0e-12]]),
            np.linspace(0.0, 2.0e12, 101),
            (0.0, 2.0e12),
        )


def test_impossible_harmonic_label_is_rejected():
    with pytest.raises(ValueError, match=r"abs\(m\)<=ell"):
        prepare_retained_common_power_model(np.eye(2), np.array([[0, 0], [1, 2]]))


@pytest.mark.parametrize(
    "mutation, match",
    [
        ("nonhermitian_noise", "non-Hermitian"),
        ("singular_noise", "positive definite"),
        ("ill_conditioned_noise", "exceeds"),
        ("nonhermitian_derivative", "non-Hermitian"),
        ("bad_frequency", "strictly increasing"),
        ("bad_spectral", "spectral_derivatives"),
        ("bad_exposure", "exposure_s"),
    ],
)
def test_invalid_full_channel_inputs_are_rejected(mutation, match):
    frequency = np.array([1.0, 2.0])
    derivative = np.broadcast_to(np.eye(2), (2, 1, 2, 2)).astype(complex).copy()
    noise = np.broadcast_to(np.eye(2), (2, 2, 2)).astype(complex).copy()
    spectral = np.ones(2)
    exposure = 1.0
    kwargs = {}
    if mutation == "nonhermitian_noise":
        noise[0, 0, 1] = 0.2j
    elif mutation == "singular_noise":
        noise[0, 1, 1] = 0
    elif mutation == "ill_conditioned_noise":
        noise[0, 1, 1] = 1e-12
    elif mutation == "nonhermitian_derivative":
        derivative[0, 0, 0, 1] = 0.2j
    elif mutation == "bad_frequency":
        frequency = frequency[::-1]
    elif mutation == "bad_spectral":
        spectral = np.ones((2, 2, 1))
    elif mutation == "bad_exposure":
        exposure = 0
    with pytest.raises(ValueError, match=match):
        known_noise_full_channel_fisher(
            derivative, noise, frequency, spectral, exposure, **kwargs
        )

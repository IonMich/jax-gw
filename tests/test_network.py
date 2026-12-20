"""Independent checks for full correlated-channel network diagnostics."""

import numpy as np
import pytest

from jax_gw.detector import network


def response_from_frequency_first(values):
    """Convert [F,L,S,P] fixtures to the public [L,S,F,P] convention."""

    return np.transpose(values, (1, 2, 0, 3))


def test_single_channel_matches_direct_complex_covariance_formula():
    covariance = np.array(
        [
            [[2.0, 0.4 + 0.3j], [0.4 - 0.3j, 1.5]],
            [[1.2, -0.2j], [0.2j, 0.9]],
        ],
        dtype=np.complex128,
    )
    coefficients = np.array(
        [[[1.0 + 0.2j, -0.3j]], [[-0.4 + 0.7j, 1.1]]],
        dtype=np.complex128,
    )
    rng = np.random.default_rng(831)
    links = rng.normal(size=(2, 2, 3, 2)) + 1j * rng.normal(size=(2, 2, 3, 2))
    response = response_from_frequency_first(links)
    weights = np.array([0.2, 0.3, 0.5])

    result = network.analyze_network(
        coefficients, response, weights, covariance, rtol=1e-13
    )
    expected_covariance = np.einsum(
        "fcl,flm,fdm->fcd", coefficients, covariance, coefficients.conj()
    )
    combined = np.einsum("fcl,flsp->fcsp", coefficients, links)
    expected_information = np.empty(2)
    for frequency in range(2):
        power = (
            0.5
            * np.einsum(
                "s,csp,csp->", weights, combined[frequency], combined[frequency].conj()
            ).real
        )
        expected_information[frequency] = (
            power / expected_covariance[frequency, 0, 0].real
        )

    np.testing.assert_allclose(
        result.channel_covariance, expected_covariance, rtol=2e-15
    )
    np.testing.assert_allclose(result.information, expected_information, rtol=3e-15)
    np.testing.assert_allclose(result.strain_asd, 1 / np.sqrt(expected_information))
    np.testing.assert_array_equal(result.rank, 1)


def test_redundant_rows_and_nonsingular_complex_channel_changes_are_invariant():
    rng = np.random.default_rng(419)
    frequencies, channels, links, sky = 3, 3, 4, 5
    coefficients = rng.normal(size=(frequencies, channels, links)) + 1j * rng.normal(
        size=(frequencies, channels, links)
    )
    response = response_from_frequency_first(
        rng.normal(size=(frequencies, links, sky, 2))
        + 1j * rng.normal(size=(frequencies, links, sky, 2))
    )
    amplitudes = rng.normal(size=(frequencies, links, links)) + 1j * rng.normal(
        size=(frequencies, links, links)
    )
    covariance = amplitudes @ np.swapaxes(amplitudes.conj(), -1, -2)
    covariance += 0.4 * np.eye(links)[None]
    weights = np.arange(1.0, sky + 1)
    weights /= weights.sum()
    reference = network.analyze_network(
        coefficients, response, weights, covariance, rtol=2e-12
    )

    transforms = np.array(
        [
            [[2.0, 0.2j, 0.1], [-0.3j, 0.7, 0.1j], [0.2, -0.1j, 1.3]],
            [[0.8, 0.1, -0.2j], [0.3j, 1.7, 0.1], [0.0, -0.2, 0.9]],
            [[1.2, -0.2j, 0.1], [0.1, 0.9, 0.3j], [-0.2j, 0.2, 1.5]],
        ],
        dtype=np.complex128,
    )
    mixed = np.einsum("fab,fbl->fal", transforms, coefficients)
    changed = network.analyze_network(mixed, response, weights, covariance, rtol=2e-12)
    redundant = np.concatenate(
        [coefficients, (coefficients[:, :1] - 0.7j * coefficients[:, 1:2])], axis=1
    )
    embedded = network.analyze_network(
        redundant, response, weights, covariance, rtol=2e-12
    )

    for actual in (changed, embedded):
        np.testing.assert_array_equal(actual.rank, reference.rank)
        np.testing.assert_allclose(actual.projector, reference.projector, atol=2e-13)
        np.testing.assert_allclose(
            actual.information, reference.information, rtol=2e-13
        )
        np.testing.assert_allclose(actual.strain_asd, reference.strain_asd, rtol=1e-13)


def test_full_cross_covariance_is_retained_and_selected_noise_is_identity():
    coefficients = np.array(
        [[[1.0, 0.4j, -0.2], [0.3, 1.0, 0.5j]]], dtype=np.complex128
    )
    covariance = 1e-40 * np.array(
        [[[2.0, 0.4 + 0.25j, -0.1], [0.4 - 0.25j, 1.3, 0.2j], [-0.1, -0.2j, 0.8]]],
        dtype=np.complex128,
    )
    response = np.array(
        [[[[1.0, 0.0]]], [[[0.3j, 0.2]]], [[[0.1, -0.4j]]]],
        dtype=np.complex128,
    )
    result = network.analyze_network(
        coefficients, response, np.ones(1), covariance, rtol=1e-13
    )
    direct = coefficients[0] @ covariance[0] @ coefficients[0].conj().T
    diagonal_only = (
        coefficients[0] @ np.diag(np.diag(covariance[0])) @ coefficients[0].conj().T
    )
    np.testing.assert_allclose(result.channel_covariance[0], direct, rtol=3e-15)
    assert np.max(np.abs(direct - diagonal_only)) > 1e-42
    transform = result.selected_basis[0, : result.rank[0]]
    np.testing.assert_allclose(
        transform @ result.channel_covariance[0] @ transform.conj().T,
        np.eye(result.rank[0]),
        atol=8e-16,
    )


def test_rank_zero_and_declared_near_cutoff_behavior():
    response = np.array([[[[1.0, 0.0]]], [[[0.0, 1.0]]]], dtype=np.complex128)
    zero = network.analyze_network(
        np.zeros((1, 2, 2), dtype=np.complex128), response, [1.0]
    )
    assert zero.rank[0] == 0
    assert zero.information[0] == 0.0
    assert np.isinf(zero.strain_asd[0])
    np.testing.assert_array_equal(zero.projector, 0.0)

    coefficients = np.array([[[1.0, 0.0], [0.0, 1e-8]]])
    coarse = network.analyze_network(coefficients, response, [1.0], rtol=1e-7)
    fine = network.analyze_network(coefficients, response, [1.0], rtol=1e-9)
    assert coarse.rank[0] == 1
    assert fine.rank[0] == 2
    assert coarse.cutoff[0] == pytest.approx(1e-7)
    np.testing.assert_allclose(coarse.information, 0.5)
    np.testing.assert_allclose(fine.information, 1.0)


def test_gram_entry_matches_raw_when_cancellation_is_not_ill_conditioned():
    rng = np.random.default_rng(74)
    coefficients = rng.normal(size=(2, 2, 3)) + 1j * rng.normal(size=(2, 2, 3))
    response = response_from_frequency_first(
        rng.normal(size=(2, 3, 4, 2)) + 1j * rng.normal(size=(2, 3, 4, 2))
    )
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    gram = 0.5 * np.einsum("s,lsfp,msfp->flm", weights, response, response.conj())
    direct = network.analyze_network(coefficients, response, weights)
    compressed = network.analyze_network_gram(coefficients, gram)
    np.testing.assert_allclose(
        compressed.channel_signal_gram,
        direct.channel_signal_gram,
        rtol=2e-14,
        atol=2e-14,
    )
    np.testing.assert_allclose(compressed.information, direct.information, rtol=2e-14)


def test_raw_response_is_combined_before_squaring_for_deep_cancellation():
    epsilon = 1e-10
    coefficients = np.array([[[1.0, -1.0]]], dtype=np.complex128)
    response = np.array([[[[1.0 + epsilon, 0.0]]], [[[1.0, 0.0]]]], dtype=np.complex128)
    result = network.analyze_network(coefficients, response, [1.0])
    np.testing.assert_allclose(
        result.channel_response[0, 0, 0, 0], epsilon, rtol=1e-6, atol=0.0
    )
    np.testing.assert_allclose(
        result.information[0], epsilon**2 / 4.0, rtol=2e-6, atol=0.0
    )


def test_noise_whitened_nuisance_nullspace_and_channel_completeness():
    covariance = np.array(
        [[[2.0, 0.3 + 0.2j, -0.1], [0.3 - 0.2j, 1.4, 0.15j], [-0.1, -0.15j, 0.9]]],
        dtype=np.complex128,
    )
    factor = np.linalg.cholesky(covariance[0])
    whitened_nuisance = np.array([[1.0], [2.0j], [-0.5]], dtype=np.complex128)
    nuisance = (factor @ whitened_nuisance)[None]
    null = network.noise_whitened_left_nullspace(nuisance, covariance, rtol=1e-13)
    assert null.nuisance_rank[0] == 1
    assert null.retained_rank[0] == 2
    physical_basis = null.basis[0, :2]
    np.testing.assert_allclose(physical_basis @ nuisance[0], 0.0, atol=5e-16)
    np.testing.assert_allclose(
        physical_basis @ covariance[0] @ physical_basis.conj().T,
        np.eye(2),
        atol=7e-16,
    )

    coefficients = physical_basis[None]
    response = np.ones((3, 1, 1, 2), dtype=np.complex128)
    channels = network.analyze_network(
        coefficients, response, [1.0], covariance, rtol=1e-13
    )
    np.testing.assert_allclose(channels.projector, null.projector, atol=8e-16)


def test_invalid_noise_and_quadrature_are_rejected():
    coefficients = np.ones((1, 1, 2), dtype=np.complex128)
    response = np.ones((2, 2, 1, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="positive definite"):
        network.analyze_network(coefficients, response, [0.5, 0.5], np.zeros((1, 2, 2)))
    nonhermitian = np.array([[[1.0, 0.2j], [0.2j, 1.0]]])
    with pytest.raises(ValueError, match="Hermitian"):
        network.analyze_network(coefficients, response, [0.5, 0.5], nonhermitian)
    with pytest.raises(ValueError, match="sum to one"):
        network.analyze_network(coefficients, response, [0.2, 0.2])

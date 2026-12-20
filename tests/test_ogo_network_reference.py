"""Independent Eq.1/Eq.14 checks of the frozen OGO network.

References are constructed from geometry, endpoint phases and NumPy SVD;
production noise-transfer and network-information functions are not used in
reference quantities. Unit linear-polarization averaging contributes 1/2.
"""

import numpy as np

from jax_gw.detector import link_model, ogo
from test_ogo import C_AU, LABELS, endpoint_links


def reference_nuisance(positions_au, frequencies):
    """Eq.1, 6 shared lasers followed by 6x3 shared displacement components."""
    positions = np.asarray(positions_au) / C_AU
    result = np.zeros((len(frequencies), 24, 24), dtype=complex)
    for ell, (receiver, emitter) in enumerate(ogo.OGO_LINKS):
        baseline = positions[receiver] - positions[emitter]
        tau = np.linalg.norm(baseline)
        direction = baseline / tau
        delay = np.exp(-2j * np.pi * frequencies * tau)
        result[:, ell, emitter] = delay
        result[:, ell, receiver] = -1
        result[:, ell, 6 + 3 * emitter : 9 + 3 * emitter] = delay[:, None] * direction
        result[:, ell, 6 + 3 * receiver : 9 + 3 * receiver] = -direction
    return result


def reference_null_projector(matrix, rtol=1e-10):
    u, singular, _ = np.linalg.svd(matrix, full_matrices=True)
    rank = np.count_nonzero(singular > singular[0] * rtol)
    null = u[:, rank:]
    return null @ null.conj().T, rank


def reference_row_projector(coefficients, rtol=1e-10):
    _, singular, vh = np.linalg.svd(coefficients, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0] * rtol)
    rows = vh[:rank]
    return rows.conj().T @ rows, rank


def reference_sky(n_mu=20, n_phi=40):
    mu, weight = np.polynomial.legendre.leggauss(n_mu)
    phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    mu, phi = np.meshgrid(mu, phi, indexing="ij")
    mu, phi = mu.ravel(), phi.ravel()
    sin_theta = np.sqrt(1 - mu**2)
    k = np.column_stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), mu])
    p = np.column_stack([mu * np.cos(phi), mu * np.sin(phi), -sin_theta])
    q = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros_like(mu)])
    return (k, p, q), np.repeat(weight, n_phi) / (2 * n_phi)


def reference_fibonacci_sky(count=8000):
    mu = 1 - 2 * (np.arange(count) + 0.5) / count
    phi = np.pi * (3 - np.sqrt(5)) * np.arange(count)
    sin_theta = np.sqrt(1 - mu**2)
    k = np.column_stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), mu])
    p = np.column_stack([mu * np.cos(phi), mu * np.sin(phi), -sin_theta])
    q = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros_like(mu)])
    return (k, p, q), np.full(count, 1 / count)


def reference_links(positions, frequencies, basis):
    values = endpoint_links(positions, frequencies, basis)
    return np.stack([values[LABELS[e] + LABELS[r]] for r, e in ogo.OGO_LINKS])


def reference_information(projectors, response, weights):
    # Response [link, sky, frequency, polarization]; output [frequency].
    # Project amplitudes before squaring: the quadratic R†PR contraction loses
    # relative accuracy when the DFI projection removes its leading f and f²
    # terms, leaving response O(f³).
    result = []
    for frequency, projector in enumerate(projectors):
        eigenvalues, vectors = np.linalg.eigh(projector)
        rows = vectors[:, eigenvalues > 0.5].conj().T
        projected = np.einsum("cl,lsp->csp", rows, response[:, :, frequency, :])
        result.append(0.5 * np.einsum("csp,s->", np.abs(projected) ** 2, weights))
    return np.asarray(result)


def test_independent_primitive_rank_and_isolated_frequency_nullities():
    positions = np.asarray(ogo.ogo_positions(float(C_AU)))
    frequencies = np.array([0.0, 0.0001, 0.013, 0.123, 0.25, 0.499999, 0.5, 0.75, 1.0])
    matrix = reference_nuisance(positions, frequencies)
    expected = [17, 20, 20, 20, 20, 20, 17, 20, 17]
    for rtol in [1e-8, 1e-10, 1e-12]:
        assert [reference_null_projector(m, rtol)[1] for m in matrix] == expected
    model = ogo.ogo_model(float(C_AU))
    production = np.concatenate(
        [
            np.asarray(link_model.laser_transfer_matrix(model, frequencies)),
            np.asarray(
                link_model.displacement_transfer_matrix(model, frequencies)
            ).reshape(-1, 24, 18),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(production, matrix, atol=1e-15, rtol=0)


def test_reference_sky_quadrature_converges_with_independent_fibonacci_sampling():
    positions = np.asarray(ogo.ogo_positions(float(C_AU)))
    frequencies = np.array([0.003, 0.031, 0.17, 0.49, 0.83, 1.27])
    matrices = reference_nuisance(positions, frequencies)
    projectors = np.stack([reference_null_projector(m)[0] for m in matrices])
    estimates = []
    for basis, weights in [
        reference_sky(16, 32),
        reference_sky(24, 48),
        reference_fibonacci_sky(8000),
    ]:
        links = reference_links(positions, frequencies, basis)
        estimates.append(reference_information(projectors, links, weights))
    np.testing.assert_allclose(estimates[0], estimates[1], rtol=2e-7, atol=2e-16)
    np.testing.assert_allclose(estimates[2], estimates[1], rtol=2e-4, atol=2e-16)


def test_published_family_completes_generic_nullspace_and_contains_y_family():
    from jax_gw.detector import ogo_channels

    positions = np.asarray(ogo.ogo_positions(float(C_AU)))
    model = ogo.ogo_model(float(C_AU))
    frequencies = np.array([0.0, 0.0001, 0.013, 0.123, 0.25, 0.499999, 0.5, 0.75, 1.0])
    primitive = reference_nuisance(positions, frequencies)
    family = np.asarray(ogo_channels.s_coefficients(model, frequencies))
    y = np.asarray(ogo_channels.y_coefficients(model, frequencies))
    np.testing.assert_allclose(family @ primitive, 0, atol=4e-15, rtol=0)
    np.testing.assert_allclose(
        y[:, :1], ogo.y1_coefficients(model, frequencies), atol=2e-15, rtol=0
    )
    for index, frequency in enumerate(frequencies):
        family_projector, family_rank = reference_row_projector(family[index])
        primitive_projector, primitive_rank = reference_null_projector(primitive[index])
        assert family_rank == 4
        assert reference_row_projector(y[index])[1] == 3
        np.testing.assert_allclose(y[index] @ family_projector, y[index], atol=1e-13)
        if frequency in (0.0, 0.5, 1.0):
            # Isolated-frequency solutions cannot be promoted to a continuous
            # band of independent finite-delay observables.
            assert primitive_rank == 17
            np.testing.assert_allclose(
                np.linalg.norm(primitive_projector - family_projector),
                np.sqrt(3),
                atol=3e-15,
            )
        else:
            assert primitive_rank == 20
            np.testing.assert_allclose(
                primitive_projector, family_projector, atol=5e-11
            )


def test_printed_eq9_noise_normalization_from_raw_link_coefficients():
    from jax_gw.detector import ogo_channels

    f = np.array([0.003, 0.051, 0.231, 0.49, 0.731, 1.31])
    g = np.asarray(ogo_channels.s_coefficients(ogo.ogo_model(float(C_AU)), f))
    epsilon = np.pi * f
    c2, c4 = np.cos(2 * epsilon), np.cos(4 * epsilon)
    # Independently transcribed Eq9; factor4epsilon² converts a strain-like
    # one-link PSD to fractional-frequency PSD. It is not a channel delay.
    printed = (
        16
        * epsilon[:, None] ** 2
        * np.stack(
            [
                9 + 2 * c2 + 3 * c4,
                np.full_like(c2, 10),
                3 * (2 - c2),
                24 - 13 * c2 + 6 * c4,
                9 - 2 * c2 + 3 * c4,
                45 - 6 * c2 + 17 * c4,
                3 * (2 + c2),
            ],
            axis=-1,
        )
    )
    np.testing.assert_allclose(
        4 * epsilon[:, None] ** 2 * np.sum(np.abs(g) ** 2, axis=-1),
        printed,
        rtol=5e-15,
        atol=2e-13,
    )


def test_package_network_matches_endpoint_nullspace_reference_and_basis_changes():
    from jax_gw.detector import network, ogo_channels

    f = np.array([0.0001, 0.001, 0.01, 0.1, 0.49, 0.5, 0.75, 1.0, 1.27])
    model = ogo.ogo_model(float(C_AU))
    positions = np.asarray(model.positions_au)
    basis, weights = reference_sky(20, 40)
    reference = reference_links(positions, f, basis)
    production = np.asarray(link_model.link_response(model, f, basis))
    g = np.asarray(ogo_channels.s_coefficients(model, f))
    nuisance = reference_nuisance(positions, f)
    # Generic bins independently use the entire primitive left nullspace;
    # isolated frequencies use the continuously defined polynomial-family row
    # space, whose rank remains four instead of the pointwise nullity seven.
    projectors = np.stack(
        [
            reference_row_projector(g[i])[0]
            if value in (0.5, 1.0)
            else reference_null_projector(nuisance[i])[0]
            for i, value in enumerate(f)
        ]
    )
    expected = reference_information(projectors, reference, weights)
    rng = np.random.default_rng(82913)
    unitary, _ = np.linalg.qr(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)))
    mixture = unitary @ np.diag(np.linspace(0.5, 2.0, 7))
    variants = [
        g,
        np.einsum("dc,fcl->fdl", mixture, g),
        g[:, [0, 2, 4, 6], :],
        np.concatenate([g, 2 * g, -1j * g], axis=1),
    ]
    for variant in variants:
        for cutoff in (1e-8, 1e-10, 1e-12):
            actual = network.analyze_network(variant, production, weights, rtol=cutoff)
            np.testing.assert_array_equal(actual.rank, 4)
            np.testing.assert_allclose(actual.information, expected, rtol=3e-8, atol=0)
            np.testing.assert_allclose(
                actual.strain_asd, 1 / np.sqrt(expected), rtol=2e-8, atol=0
            )
    one = network.analyze_network(
        np.asarray(ogo.y1_coefficients(model, f)), production, weights
    )
    y = np.asarray(ogo_channels.y_coefficients(model, f))
    y_projectors = np.stack([reference_row_projector(row[[0]])[0] for row in y])
    y_expected = reference_information(y_projectors, reference, weights)
    np.testing.assert_allclose(one.information, y_expected, rtol=3e-8, atol=0)
    np.testing.assert_allclose(expected[:2] / y_expected[:2], 3.0, rtol=6e-8)

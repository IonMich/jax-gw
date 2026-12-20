"""Independent OGO Y1 references from Wang et al., arXiv:1306.3865.

Equations 1 and 5a define primitive injections and Y1; Eq.14 defines the
complex GW endpoint response. We intentionally do not use printed Eq.18,
whose stated normalized sinc convention is inconsistent with Eq.14.
"""
import numpy as np

from jax_gw.detector import link_model, ogo

C_AU = 0.0020039888
LABELS = "ABCDEF"


def sky_basis():
    # Includes a direction aligned with an octahedron edge (removable pole).
    k = np.array(
        [
            [0.3, -0.4, np.sqrt(0.75)],
            [0.0, 0.0, 1.0],
            [1 / np.sqrt(2), 0.0, -1 / np.sqrt(2)],
        ]
    )
    aux = np.tile([0.0, 0.0, 1.0], (len(k), 1))
    aux[np.abs(k[:, 2]) > 0.9] = [0.0, 1.0, 0.0]
    p = np.cross(aux, k)
    p /= np.linalg.norm(p, axis=1)[:, None]
    return k, p, np.cross(k, p)


def eq5a(values, delay):
    """Paper subscripts are emitter then receiver, unlike package link tuples."""
    return (
        (values["CD"] + delay * values["AC"])
        - (values["CA"] + delay * values["DC"])
        + (values["FD"] + delay * values["AF"])
        - (values["FA"] + delay * values["DF"])
        - (
            (values["BD"] + delay * values["AB"])
            - (values["BA"] + delay * values["DB"])
            + (values["ED"] + delay * values["AE"])
            - (values["EA"] + delay * values["DE"])
        )
    )


def endpoint_links(positions, frequencies, basis):
    """Direct Eq.14, per unit TT metric polarization, exp(+i omega t)."""
    r = positions / C_AU
    k, p, q = basis
    omega = 2 * np.pi * frequencies
    result = {}
    for receiver, emitter in ogo.OGO_LINKS:
        diff = r[receiver] - r[emitter]
        tau = np.linalg.norm(diff)
        n = diff / tau
        denominator = 1 - k @ n
        antenna = np.stack(
            [(p @ n) ** 2 - (q @ n) ** 2, 2 * (p @ n) * (q @ n)], axis=-1
        )
        ratio = np.empty((len(k), len(frequencies)), complex)
        for s, den in enumerate(denominator):
            ratio[s] = (
                np.expm1(-1j * omega * tau * den) / den
                if abs(den) > 1e-14
                else -1j * omega * tau
            )
        result[LABELS[emitter] + LABELS[receiver]] = (
            0.5
            * antenna[:, None, :]
            * ratio[:, :, None]
            * np.exp(-1j * (k @ r[receiver])[:, None, None] * omega[None, :, None])
        )
    return result


def setup_model(tau=1.0):
    r = np.asarray(ogo.ogo_positions(float(tau * C_AU)))
    return r, link_model.prepare_static_links(r, ogo.OGO_LINKS)


def test_frozen_octahedron_has_24_directed_equal_edges():
    r, model = setup_model(8.0)
    assert r.shape == (6, 3)
    assert len(ogo.OGO_LINKS) == len(set(ogo.OGO_LINKS)) == 24
    for i, j in ogo.OGO_LINKS:
        assert (j, i) in ogo.OGO_LINKS
        np.testing.assert_allclose(np.linalg.norm(r[i] - r[j]) / C_AU, 8.0, rtol=2e-15)
    # Opposite pairs are the axes of the Eq.5a octahedron.
    for a, b in [("A", "D"), ("B", "E"), ("C", "F")]:
        assert (LABELS.index(a), LABELS.index(b)) not in ogo.OGO_LINKS


def test_every_laser_and_shared_cartesian_noise_cancels_with_delay_negative_control():
    r, model = setup_model()
    f = np.array([0.0, 0.0001, 0.027, 0.183, 0.471])
    matrix = np.asarray(ogo.y1_coefficients(model, f))
    laser = np.asarray(link_model.laser_transfer_matrix(model, f))
    displacement = np.asarray(link_model.displacement_transfer_matrix(model, f))
    assert laser.shape == (len(f), 24, 6)
    assert displacement.shape == (len(f), 24, 6, 3)
    independent = np.zeros((len(f), 24, 24), complex)
    for link, (receiver, emitter) in enumerate(ogo.OGO_LINKS):
        baseline = (r[receiver] - r[emitter]) / C_AU
        tau = np.linalg.norm(baseline)
        n = baseline / tau
        d = np.exp(-2j * np.pi * f * tau)
        independent[:, link, emitter] = d
        independent[:, link, receiver] = -1
        for axis in range(3):
            independent[:, link, 6 + 3 * emitter + axis] = d * n[axis]
            independent[:, link, 6 + 3 * receiver + axis] = -n[axis]
    np.testing.assert_allclose(laser, independent[:, :, :6], atol=1e-15, rtol=0)
    np.testing.assert_allclose(
        displacement.reshape(len(f), 24, 18), independent[:, :, 6:], atol=1e-15, rtol=0
    )
    residual = matrix @ independent
    np.testing.assert_allclose(residual, 0.0, atol=3e-15, rtol=0)
    # Deliberately lose the delayed AC term. At DC D=1, but generic f leaks.
    broken = matrix.copy()
    ac = ogo.OGO_LINKS.index((LABELS.index("C"), LABELS.index("A")))
    broken[:, 0, ac] = 1.0
    assert np.max(np.abs(broken @ independent)) > 0.5


def test_y1_complex_gw_response_matches_independent_endpoint_equation():
    r, model = setup_model(8.0)
    f = np.geomspace(1e-5, 0.31, 39)
    basis = sky_basis()
    links = endpoint_links(r, f, basis)
    expected = eq5a(links, np.exp(-2j * np.pi * f * 8)[None, :, None])
    actual = np.asarray(
        combine_signal(
            ogo.y1_coefficients(model, f), link_model.link_response(model, f, basis)
        )
    )
    assert actual.shape == (1, len(basis[0]), len(f), 2)
    np.testing.assert_allclose(actual[0], expected, rtol=0, atol=5e-13)
    assert np.max(np.abs(actual)) > 0.1
    # A common displacement of the entire detector changes only plane-wave phase.
    shift = np.array([0.13, -0.02, 0.04])
    shifted = link_model.prepare_static_links(r + shift, ogo.OGO_LINKS)
    shifted_response = np.asarray(
        combine_signal(
            ogo.y1_coefficients(shifted, f), link_model.link_response(shifted, f, basis)
        )
    )
    phase = np.exp(-2j * np.pi * (basis[0] @ (shift / C_AU))[:, None] * f)
    np.testing.assert_allclose(
        shifted_response, actual * phase[None, :, :, None], rtol=0, atol=1e-12
    )


def test_shot_noise_and_fractional_frequency_low_frequency_power():
    _, model = setup_model()
    f = np.geomspace(1e-4, 1e-3, 5)
    matrix = np.asarray(ogo.y1_coefficients(model, f))
    sy = 2.3 + f
    link_cov = sy[:, None, None] * np.eye(24)[None, :, :]
    cov = np.asarray(link_model.combine_link_covariance(matrix, link_cov))
    np.testing.assert_allclose(cov[:, 0, 0], 16 * sy, rtol=3e-15)
    response = np.asarray(
        combine_signal(matrix, link_model.link_response(model, f, sky_basis()))
    )
    y_amplitude = np.linalg.norm(response[0, 0], axis=-1)
    timing_amplitude = y_amplitude / (2 * np.pi * f)
    slope_y = np.polyfit(np.log(f), np.log(y_amplitude), 1)[0]
    slope_timing = np.polyfit(np.log(f), np.log(timing_amplitude), 1)[0]
    assert abs(slope_y - 3.0) < 2e-4
    assert abs(slope_timing - 2.0) < 2e-4
    # A white timing/phase shot spectrum becomes S_y=omega²*S_timing.
    st = 1.7e-38
    cy = np.asarray(
        link_model.combine_link_covariance(
            matrix, ((2 * np.pi * f) ** 2 * st)[:, None, None] * np.eye(24)[None]
        )
    )[:, 0, 0].real
    np.testing.assert_allclose(
        cy / y_amplitude**2, 16 * st / timing_amplitude**2, rtol=3e-15
    )


def test_eq5a_coefficients_are_applied_in_paper_direction_order():
    _, model = setup_model()
    f = np.array([0.031, 0.19])
    rng = np.random.default_rng(276)
    values = rng.normal(size=(24, 3, 2, 2)) + 1j * rng.normal(size=(24, 3, 2, 2))
    by_name = {
        LABELS[j] + LABELS[i]: values[n] for n, (i, j) in enumerate(ogo.OGO_LINKS)
    }
    reference = eq5a(by_name, np.exp(-2j * np.pi * f)[None, :, None])
    actual = combine_signal(ogo.y1_coefficients(model, f), values)
    np.testing.assert_allclose(actual[0], reference, atol=3e-15, rtol=2e-15)


def test_readout_units_and_noise_sensitivity_invariance():
    _, model = setup_model()
    f = np.array([0.01, 0.05, 0.2])
    carrier = 2.8e14
    matrix = ogo.y1_coefficients(model, f)
    responses = {}
    covariances = {}
    for readout in ["fractional_frequency", "timing", "phase"]:
        responses[readout] = np.asarray(
            combine_signal(
                matrix,
                link_model.link_response(
                    model, f, sky_basis(), readout=readout, carrier_hz=carrier
                ),
            )
        )
        covariances[readout] = np.asarray(
            link_model.primitive_noise_covariance(
                matrix,
                model,
                f,
                shot_covariance=2e-40,
                readout=readout,
                carrier_hz=carrier,
            )
        )
    omega = 2 * np.pi * f[None, None, :, None]
    np.testing.assert_allclose(
        responses["fractional_frequency"],
        -1j * omega * responses["timing"],
        rtol=5e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        responses["phase"],
        -2 * np.pi * carrier * responses["timing"],
        rtol=5e-12,
        atol=10.0,
    )
    cy = covariances["fractional_frequency"][:, 0, 0].real
    ct = covariances["timing"][:, 0, 0].real
    cp = covariances["phase"][:, 0, 0].real
    np.testing.assert_allclose(ct, cy / (2 * np.pi * f) ** 2, rtol=2e-14, atol=0)
    np.testing.assert_allclose(cp, cy * (carrier / f) ** 2, rtol=2e-14, atol=0)
    np.testing.assert_allclose(
        np.abs(responses["fractional_frequency"][0, 0, :, 0]) ** 2 / cy,
        np.abs(responses["phase"][0, 0, :, 0]) ** 2 / cp,
        rtol=2e-11,
    )


def test_cancelled_primitive_power_does_not_numerically_swamp_shot_noise():
    _, model = setup_model()
    f = np.array([0.01, 0.071, 0.19])
    matrix = ogo.y1_coefficients(model, f)
    actual = np.asarray(
        link_model.primitive_noise_covariance(
            matrix,
            model,
            f,
            laser_covariance=1e12,
            displacement_covariance=1e12,
            shot_covariance=1.0,
        )
    )
    np.testing.assert_allclose(actual[:, 0, 0], 16.0, rtol=1e-13, atol=1e-13)


def combine_signal(coefficients, links):
    return np.moveaxis(
        link_model.apply_link_combination(coefficients, np.moveaxis(links, 2, 0)), 0, 2
    )

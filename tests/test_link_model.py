"""Reuse checks for link machinery, with independently injected noise sources."""
import numpy as np

from jax_gw.detector import link_model, static_tdi

C_AU = 0.0020039888


def triangle():
    return (
        np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [4.5, 4.5 * np.sqrt(3), 0.0]])
        * C_AU
    )


def basis():
    k = np.array([[0.3, -0.4, np.sqrt(0.75)], [0.0, 0.0, 1.0]])
    p = np.array([[0.8, 0.6, 0.0], [1.0, 0.0, 0.0]])
    return k, p, np.cross(k, p)


def test_xyz_signal_reuses_generic_link_combination():
    r = triangle()
    f = np.array([0.0, 1e-5, 0.013, 0.041, 0.079])
    model = link_model.prepare_static_links(r, static_tdi.LINKS)
    matrix = static_tdi.static_tdi_matrix(r, f)
    for readout, carrier in [
        ("fractional_frequency", None),
        ("timing", None),
        ("phase", 2.8e14),
    ]:
        actual = combine_signal(
            matrix,
            link_model.link_response(
                model, f, basis(), readout=readout, carrier_hz=carrier
            ),
        )
        expected = static_tdi.static_tdi_response(
            r, f, basis(), readout=readout, carrier_hz=carrier
        )
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=5e-12 if carrier is None else 1e4
        )


def test_xyz_covariance_reuses_generic_propagation_without_losing_shared_proof_masses():
    r = triangle()
    f = np.array([0.003, 0.017, 0.045])
    matrix = static_tdi.static_tdi_matrix(r, f)
    so = np.arange(1.0, 19.0).reshape(3, 6)
    sp = so[::-1] * 0.37
    # Build the six optical and six proof-mass contributions as physical
    # injections. Each proof mass enters both orientations of its arm.
    link_cov = np.zeros((len(f), 6, 6), complex)
    for primitive, (i, j) in enumerate(static_tdi.LINKS):
        optical = np.zeros((len(f), 6), complex)
        proof = np.zeros_like(optical)
        optical[:, primitive] = 1
        proof[:, primitive] = 1
        proof[:, static_tdi.LINKS.index((j, i))] = np.exp(
            -2j * np.pi * f * np.linalg.norm(r[i] - r[j]) / C_AU
        )
        for injection, spectrum in [
            (optical, so[:, primitive]),
            (proof, sp[:, primitive]),
        ]:
            link_cov += (
                spectrum[:, None, None]
                * injection[:, :, None]
                * injection[:, None, :].conj()
            )
    actual = np.asarray(link_model.combine_link_covariance(matrix, link_cov))
    expected = np.asarray(static_tdi.static_tdi_noise_covariance(r, f, so, sp))
    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=2e-13)
    # Dropping correlations between opposite links must be detected.
    diagonal_only = np.zeros_like(link_cov)
    for i in range(6):
        diagonal_only[:, i, i] = link_cov[:, i, i]
    wrong = np.asarray(link_model.combine_link_covariance(matrix, diagonal_only))
    assert np.max(np.abs(actual - wrong)) > 1.0


def test_shared_laser_and_displacement_covariance_against_independent_latent_injections():
    r = triangle()
    f = np.array([0.001, 0.02, 0.07])
    model = link_model.prepare_static_links(r, static_tdi.LINKS)
    # Two shared latent laser noises and three shared Cartesian displacement
    # noises deliberately correlate different spacecraft and components.
    rng = np.random.default_rng(609)
    laser_amplitudes = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    displacement_amplitudes = rng.normal(size=(3, 3, 3)) + 1j * rng.normal(
        size=(3, 3, 3)
    )
    lc = laser_amplitudes @ laser_amplitudes.conj().T
    flat_displacement = displacement_amplitudes.reshape(9, 3)
    dc = flat_displacement @ flat_displacement.conj().T
    shot = 0.43 * np.eye(6)
    reference = np.broadcast_to(shot, (len(f), 6, 6)).astype(complex).copy()
    for family, count in [("laser", 2), ("displacement", 3)]:
        for source in range(count):
            values = np.zeros((len(f), 6), complex)
            for link, (receiver, emitter) in enumerate(static_tdi.LINKS):
                baseline = (r[receiver] - r[emitter]) / C_AU
                tau = np.linalg.norm(baseline)
                d = np.exp(-2j * np.pi * f * tau)
                if family == "laser":
                    values[:, link] = (
                        d * laser_amplitudes[emitter, source]
                        - laser_amplitudes[receiver, source]
                    )
                else:
                    n = baseline / tau
                    values[:, link] = (
                        d * (n @ displacement_amplitudes[emitter, :, source])
                        - n @ displacement_amplitudes[receiver, :, source]
                    )
            reference += values[:, :, None] * values[:, None, :].conj()
    actual = np.asarray(
        link_model.link_noise_covariance(
            model,
            f,
            laser_covariance=np.broadcast_to(lc, (len(f), 3, 3)),
            displacement_covariance=np.broadcast_to(dc, (len(f), 9, 9)),
            shot_covariance=np.broadcast_to(shot, (len(f), 6, 6)),
        )
    )
    np.testing.assert_allclose(actual, reference, rtol=2e-14, atol=1e-13)
    assert np.linalg.eigvalsh(actual).min() > -0.0000000001


def combine_signal(coefficients, links):
    return np.moveaxis(
        link_model.apply_link_combination(coefficients, np.moveaxis(links, 2, 0)), 0, 2
    )


def test_unphysical_covariances_rejected_at_realistic_psd_scale():
    import pytest

    model = link_model.prepare_static_links(triangle(), static_tdi.LINKS)
    f = np.array([0.001, 0.017, 0.031])
    with pytest.raises(ValueError, match="positive|nonnegative"):
        link_model.link_noise_covariance(model, f, shot_covariance=-1e-40)
    asymmetric = np.broadcast_to(1e-40 * np.eye(6), (3, 6, 6)).astype(complex).copy()
    asymmetric[:, 0, 1] = 0.1j * 1e-40
    with pytest.raises(ValueError, match="Hermitian"):
        link_model.link_noise_covariance(model, f, shot_covariance=asymmetric)

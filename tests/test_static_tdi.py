"""Independent static-TDI endpoint and primitive-noise checks.

Reference is implemented here from the equations, never generated from consumer
output. Provenance and unresolved source Eq.35 mapping are in STATIC_TDI.md.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from jax_gw.detector.static_tdi import (
    AET_MATRIX,
    LINKS,
    MICHELSON_PATHS,
    static_tdi_matrix,
    static_tdi_response,
    static_link_laser_matrix,
    static_tdi_noise_covariance,
    timing_readout_factor,
)

# The existing API's declared AU/s constant, not read from consumer output.
# Its known 2.046e-9 SI difference is separate from a transfer-convention test.
C_AU = 0.0020039888


def geometry(equal=False, shifted=False):
    a, b = 8.0, 8.0 if equal else 9.0
    r = (
        np.array([[0.0, 0.0, 0.0], [a, 0.0, 0.0], [b / 2, b * np.sqrt(3) / 2, 0.0]])
        * C_AU
    )
    if shifted:
        r += np.array([1.0, 0.2, -0.4])
    return r


def basis():
    k = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.3, -0.4, np.sqrt(0.75)]]
    )
    aux = np.tile([0.0, 0.0, 1.0], (len(k), 1))
    aux[np.abs(k[:, 2]) > 0.9] = [0.0, 1.0, 0.0]
    p = np.cross(aux, k)
    p /= np.linalg.norm(p, axis=1)[:, None]
    q = np.cross(k, p)
    return k, p, q


def independent_endpoint_xyz(positions, f, basis):
    # Endpoint Doppler difference, plus an explicitly expanded eight-term X.
    r = positions / C_AU
    k, p, q = basis
    omega = 2 * np.pi * f
    links = {}
    delays = {}
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            diff = r[i] - r[j]
            tau = np.linalg.norm(diff)
            u = diff / tau
            den = 1 - k @ u
            antenna = np.stack(
                [(p @ u) ** 2 - (q @ u) ** 2, 2 * (p @ u) * (q @ u)], axis=-1
            )
            z = np.expm1(-1j * den[:, None] * tau * omega)
            ratio = np.zeros_like(z)
            np.divide(z, den[:, None], out=ratio, where=den[:, None] != 0)
            ratio[den == 0] = -1j * tau * omega
            links[i, j] = (
                0.5
                * antenna[:, None, :]
                * np.exp(-1j * (k @ r[i])[:, None, None] * omega[None, :, None])
                * ratio[:, :, None]
            )
            delays[i, j] = np.exp(-1j * omega * tau)[None, :, None]
    xyz = []
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        da, db = delays[i, a], delays[i, b]
        xyz.append(
            links[i, a]
            + da * links[a, i]
            - db**2 * links[i, a]
            - db**2 * da * links[a, i]
            - links[i, b]
            - db * links[b, i]
            + da**2 * links[i, b]
            + da**2 * db * links[b, i]
        )
    return np.array(xyz)


@pytest.mark.parametrize(
    "equal,shifted", [(False, False), (True, False), (False, True)]
)
def test_actual_four_segment_paths_against_endpoint_expression(equal, shifted):
    f = np.geomspace(1e-6, 0.11, 31)
    r = geometry(equal, shifted)
    b = basis()
    actual = np.asarray(static_tdi_response(r, f, b))
    reference = independent_endpoint_xyz(r, f, b)
    assert actual.shape == (3, 4, 31, 2)
    assert actual.dtype == np.complex128
    np.testing.assert_allclose(actual, reference, rtol=0, atol=3e-12)
    assert np.max(np.abs(actual)) > 1
    assert MICHELSON_PATHS[0] == (0, 1, 0, 2, 0)
    assert MICHELSON_PATHS[1] == (0, 2, 0, 1, 0)


def test_all_three_lasers_and_missing_delay_negative_control():
    f = np.geomspace(1e-6, 0.11, 41)
    r = geometry()
    m = np.asarray(static_tdi_matrix(r, f))
    # Build the three independent laser links directly, without consumer L.
    rng = np.random.default_rng(47)
    c = rng.normal(size=(len(f), 3)) + 1j * rng.normal(size=(len(f), 3))
    links = np.array(
        [
            np.exp(-2j * np.pi * f * np.linalg.norm(r[i] - r[j]) / C_AU) * c[:, j]
            - c[:, i]
            for i, j in LINKS
        ]
    ).T
    residual = np.abs(np.einsum("fcl,fl->fc", m, links))
    roundoff_scale = np.sum(np.abs(m * links[:, None, :]), axis=-1)
    assert np.all(residual <= 32 * np.finfo(np.float64).eps * roundoff_scale)
    np.testing.assert_allclose(m @ static_link_laser_matrix(r, f), 0, atol=2e-15)
    wrong = m.copy()
    wrong[:, 0, 0] = 1
    assert np.max(np.abs(np.einsum("fcl,fl->fc", wrong, links))) > 0.5


def test_general_scalene_triangle_outside_the_sixty_degree_fixture():
    r = np.array([[0.4, 0.2, -0.1], [0.416, 0.205, -0.098], [0.405, 0.218, -0.096]])
    f = np.array([1e-4, 0.003, 0.04])
    b = basis()
    np.testing.assert_allclose(
        static_tdi_response(r, f, b),
        independent_endpoint_xyz(r, f, b),
        rtol=0,
        atol=3e-12,
    )
    np.testing.assert_allclose(
        static_tdi_matrix(r, f) @ static_link_laser_matrix(r, f), 0, atol=2e-15
    )


def test_equal_arm_primary_noise_formulas_and_AET():
    f = np.geomspace(1e-5, 0.11, 51)
    x = 2 * np.pi * f * 8
    r = geometry(True)
    o = np.asarray(AET_MATRIX)
    so = 1.3 + f
    sp = 0.7 + f**2
    cov = np.asarray(static_tdi_noise_covariance(r, f, so, sp))
    diag = 16 * np.sin(x) ** 2 * (so + 2 * (1 + np.cos(x) ** 2) * sp)
    cross = -8 * np.sin(x) ** 2 * np.cos(x) * (so + 4 * sp)
    expected = np.array(
        [
            np.full((3, 3), cross[i]) + np.eye(3) * (diag[i] - cross[i])
            for i in range(len(f))
        ]
    )
    np.testing.assert_allclose(cov, expected, rtol=2e-13, atol=8e-14)
    ae = (
        8
        * np.sin(x) ** 2
        * ((2 + np.cos(x)) * so + 2 * (3 + 2 * np.cos(x) + np.cos(2 * x)) * sp)
    )
    t = (
        32 * np.sin(x) ** 2 * np.sin(x / 2) ** 2 * so
        + 128 * np.sin(x) ** 2 * np.sin(x / 2) ** 4 * sp
    )
    target = np.array([np.diag([ae[i], ae[i], t[i]]) for i in range(len(f))])
    np.testing.assert_allclose(o @ cov @ o.T, target, rtol=2e-13, atol=1e-13)


def test_independent_source_injections_retain_opposite_link_proof_mass_correlation():
    r = geometry()
    f = np.array([0.003, 0.017, 0.045])
    m = np.asarray(static_tdi_matrix(r, f))
    # Use distinct PSD for every primitive to detect swapped/merged identities.
    so = np.arange(1.0, 19.0).reshape(3, 6)
    sp = so[::-1] * 0.37
    predicted = np.zeros((3, 3, 3), complex)
    for primitive in range(6):
        optical = np.zeros((3, 6), complex)
        proof = np.zeros((3, 6), complex)
        optical[:, primitive] = 1
        proof[:, primitive] = 1
        i, j = LINKS[primitive]
        reverse = LINKS.index((j, i))
        proof[:, reverse] = np.exp(-2j * np.pi * f * np.linalg.norm(r[i] - r[j]) / C_AU)
        for signal, psd in [(optical, so[:, primitive]), (proof, sp[:, primitive])]:
            channel = np.einsum("fcl,fl->fc", m, signal)
            predicted += (
                psd[:, None, None] * channel[:, :, None] * channel[:, None, :].conj()
            )
    actual = np.asarray(static_tdi_noise_covariance(r, f, so, sp))
    np.testing.assert_allclose(actual, predicted, rtol=2e-15, atol=2e-13)
    np.testing.assert_allclose(
        actual, actual.conj().swapaxes(-1, -2), rtol=0, atol=3e-14
    )
    assert np.linalg.eigvalsh(actual).min() > -1e-13
    aet = np.asarray(AET_MATRIX) @ actual @ np.asarray(AET_MATRIX).T
    assert np.max(np.abs(aet[:, 0, 1])) > 1


def test_unequal_arms_AET_not_diagonal_even_with_identical_sources():
    f = np.array([0.01, 0.03, 0.07])
    o = np.asarray(AET_MATRIX)
    cov = np.asarray(static_tdi_noise_covariance(geometry(), f, 1.0, 2.0))
    aet = o @ cov @ o.T
    assert np.max(np.abs(aet[:, 0, 1])) > 0.1


def test_common_signal_and_one_sided_noise_readout_transform():
    r = geometry()
    f = np.array([0.001, 0.009, 0.03])
    b = basis()
    nu = 2.8e14
    timing = np.asarray(static_tdi_response(r, f, b, readout="timing"))
    y = np.asarray(static_tdi_response(r, f, b))
    phase = np.asarray(static_tdi_response(r, f, b, readout="phase", carrier_hz=nu))
    np.testing.assert_allclose(
        y, -2j * np.pi * f[None, None, :, None] * timing, rtol=2e-15
    )
    np.testing.assert_allclose(phase, -2 * np.pi * nu * timing, rtol=2e-15)
    cy = np.asarray(static_tdi_noise_covariance(r, f, 1e-40, 2e-40))
    ct = np.asarray(static_tdi_noise_covariance(r, f, 1e-40, 2e-40, readout="timing"))
    cp = np.asarray(
        static_tdi_noise_covariance(r, f, 1e-40, 2e-40, readout="phase", carrier_hz=nu)
    )
    np.testing.assert_allclose(
        ct, cy / (2 * np.pi * f[:, None, None]) ** 2, rtol=3e-15, atol=0
    )
    np.testing.assert_allclose(
        cp, cy * (nu / f[:, None, None]) ** 2, rtol=3e-15, atol=0
    )
    # Signal/noise ratio for one vertex/direction/polarization is invariant.
    np.testing.assert_allclose(
        np.abs(y[0, 0, :, 0]) ** 2 / cy[:, 0, 0],
        np.abs(phase[0, 0, :, 0]) ** 2 / cp[:, 0, 0],
        rtol=5e-15,
    )


def test_DC_and_low_frequency_limit():
    r = geometry(True)
    f = np.array([0.0, 1e-6, 2e-6])
    b = basis()
    actual = np.asarray(static_tdi_response(r, f, b))
    np.testing.assert_array_equal(actual[:, :, 0], 0)
    k, p, q = b
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.5, np.sqrt(3) / 2, 0.0])
    response = 0.5 * ((p @ u) ** 2 - (q @ u) ** 2 - (p @ v) ** 2 + (q @ v) ** 2)
    np.testing.assert_allclose(
        actual[0, :, 1, 0] / (4 * (2 * np.pi * f[1] * 8) ** 2),
        response,
        rtol=0,
        atol=2e-4,
    )
    with pytest.raises(ValueError, match="strictly positive"):
        static_tdi_noise_covariance(r, f, 1.0, 1.0, readout="timing")


@pytest.mark.parametrize(
    "mutation,exception",
    [
        ("position_float32", TypeError),
        ("frequency_float32", TypeError),
        ("duplicate", ValueError),
        ("negative_frequency", ValueError),
        ("bad_shape", ValueError),
        ("invalid_basis", ValueError),
        ("bad_psd", ValueError),
        ("negative_psd", ValueError),
    ],
)
def test_input_boundaries(mutation, exception):
    r = geometry()
    f = np.array([0.01, 0.02])
    b = basis()
    with pytest.raises(exception):
        if mutation == "position_float32":
            static_tdi_response(r.astype("float32"), f, b)
        elif mutation == "frequency_float32":
            static_tdi_response(r, f.astype("float32"), b)
        elif mutation == "duplicate":
            r[1] = r[0]
            static_tdi_matrix(r, f)
        elif mutation == "negative_frequency":
            static_tdi_matrix(r, -f)
        elif mutation == "bad_shape":
            static_tdi_matrix(r[..., None], f)
        elif mutation == "invalid_basis":
            static_tdi_response(r, f, (b[0], b[1], -b[2]))
        elif mutation == "bad_psd":
            static_tdi_noise_covariance(r, f, np.ones(7), 1.0)
        elif mutation == "negative_psd":
            static_tdi_noise_covariance(r, f, 1.0, -1.0)


def test_phase_requires_carrier_and_unknown_readout_rejected():
    f = np.array([0.01])
    with pytest.raises(ValueError, match="carrier_hz"):
        timing_readout_factor(f, "phase")
    with pytest.raises(ValueError, match="readout"):
        timing_readout_factor(f, "strain")


def test_import_does_not_enable_x64():
    env = os.environ.copy()
    env["JAX_ENABLE_X64"] = "0"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import jax; import jax_gw.detector.static_tdi; assert not jax.config.jax_enable_x64",
        ],
        env=env,
        check=True,
    )

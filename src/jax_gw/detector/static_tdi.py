"""Host-validated first-generation TDI for three frozen, reciprocal spacecraft.

This additive helper uses the existing photon-path response. Positions are AU,
frequencies Hz. No global JAX configuration, moving delays, optical-bench/clock
reduction, mission noise defaults or fitted strain curves are supplied.

References and derivation: STATIC_TDI.md. These public wrappers validate on the
host and are not advertised as jittable/differentiable entry points.
"""

import jax.numpy as jnp
import numpy as np

from jax_gw.detector import response


# Receiver first, emitter second; matches response.py's flattened pair order.
LINKS = ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1))
_INDEX = {link: index for index, link in enumerate(LINKS)}
# Lookback order. Each pair differs only in the order of two round trips.
MICHELSON_PATHS = tuple(
    path
    for i in range(3)
    for path in (
        (i, (i + 1) % 3, i, (i + 2) % 3, i),
        (i, (i + 2) % 3, i, (i + 1) % 3, i),
    )
)
AET_MATRIX = (
    (-1 / np.sqrt(2), 0.0, 1 / np.sqrt(2)),
    (1 / np.sqrt(6), -2 / np.sqrt(6), 1 / np.sqrt(6)),
    (1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)),
)


def _frequencies(frequencies_hz):
    f = np.asarray(frequencies_hz)
    if f.dtype != np.float64:
        raise TypeError(
            "frequencies_hz must be float64; enable JAX x64 before creating arrays"
        )
    if f.ndim != 1 or f.size == 0 or not np.all(np.isfinite(f)) or np.any(f < 0):
        raise ValueError("frequencies_hz must be a nonempty finite nonnegative vector")
    if jnp.asarray(f).dtype != jnp.float64:
        raise TypeError(
            "Enable JAX x64 before creating arrays; this module never changes global config"
        )
    return jnp.asarray(f)


def _inputs(positions_au, frequencies_hz):
    r = np.asarray(positions_au)
    f = _frequencies(frequencies_hz)
    if r.dtype != np.float64:
        raise TypeError(
            "positions_au must be float64 before AU-scale geometry is constructed"
        )
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        raise ValueError(
            "positions_au must contain three finite Cartesian positions with shape (3, 3)"
        )
    tau = (
        np.array([np.linalg.norm(r[i] - r[j]) for i, j in LINKS])
        / response.C_IN_AU_PER_S
    )
    if np.any(tau <= 0):
        raise ValueError("All three spacecraft must have distinct positions")
    return jnp.asarray(r), f, jnp.asarray(tau)


def _matrix(f, tau):
    d = jnp.exp(-2j * jnp.pi * f[:, None] * tau[None, :])
    m = jnp.zeros((f.size, 3, 6), dtype=jnp.complex128)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        ia, ib = _INDEX[i, a], _INDEX[i, b]
        fa = -jnp.expm1(-4j * jnp.pi * f * tau[ib])
        fb = -jnp.expm1(-4j * jnp.pi * f * tau[ia])
        m = m.at[:, i, ia].set(fa)
        m = m.at[:, i, _INDEX[a, i]].set(fa * d[:, ia])
        m = m.at[:, i, ib].set(-fb)
        m = m.at[:, i, _INDEX[b, i]].set(-fb * d[:, ib])
    return m, d


def static_tdi_matrix(positions_au, frequencies_hz):
    """Return M[f, XYZ, link], X=(1-Db²)(eta_ia+Da eta_ai)-(1-Da²)(eta_ib+Db eta_bi).

    Inputs are float64 (3,3) AU positions and (F,) Hz frequencies. Link ordering
    is LINKS. M is dimensionless and acts on any consistently defined readout.
    """
    _, f, tau = _inputs(positions_au, frequencies_hz)
    return _matrix(f, tau)[0]


def static_link_laser_matrix(positions_au, frequencies_hz):
    """Return L[f, link, laser] for eta_ij = D_ij C_j - C_i.

    One effective independent laser per spacecraft is assumed; six-laser
    intra-spacecraft reduction is outside this helper. M @ L cancels statically.
    """
    _, f, tau = _inputs(positions_au, frequencies_hz)
    d = jnp.exp(-2j * jnp.pi * f[:, None] * tau)
    laser = jnp.zeros((f.size, 6, 3), dtype=jnp.complex128)
    for ell, (i, j) in enumerate(LINKS):
        laser = laser.at[:, ell, j].set(d[:, ell])
        laser = laser.at[:, ell, i].set(-1)
    return laser


def timing_readout_factor(
    frequencies_hz, readout="fractional_frequency", *, carrier_hz=None
):
    """Multiply timing seconds by 1, -2*pi*nu0, or -2*pi*i*f.

    Readouts: timing seconds; received-minus-local phase radians; received-minus-
    local fractional frequency. Fourier convention is exp(+2*pi*i*f*t).
    """
    f = _frequencies(frequencies_hz)
    if readout == "timing":
        return jnp.ones_like(f)
    if readout == "fractional_frequency":
        return -2j * jnp.pi * f
    if readout == "phase":
        if carrier_hz is None or not np.isfinite(carrier_hz) or carrier_hz <= 0:
            raise ValueError("phase readout requires a finite positive carrier_hz")
        return jnp.full_like(f, -2 * jnp.pi * carrier_hz)
    raise ValueError("readout must be timing, phase, or fractional_frequency")


def static_tdi_response(
    positions_au,
    frequencies_hz,
    sky_basis,
    *,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """Actual two four-segment photon paths per vertex; output [XYZ, sky, f, pol].

    sky_basis=(k,p,q), each float64 (sky,3): unit propagation k and orthonormal
    transverse p,q with p cross q=k. Output is response per unit TT metric
    amplitude, with units selected by readout. Frozen reciprocal geometry only.
    """
    r, f, _ = _inputs(positions_au, frequencies_hz)
    basis = tuple(np.asarray(v) for v in sky_basis)
    if len(basis) != 3 or any(v.dtype != np.float64 for v in basis):
        raise TypeError("sky_basis must contain three float64 arrays")
    if (
        any(v.ndim != 2 or v.shape[1] != 3 or v.shape != basis[0].shape for v in basis)
        or not basis[0].shape[0]
    ):
        raise ValueError("sky_basis arrays must share nonempty shape (sky,3)")
    k, p, q = basis
    if (
        any(not np.all(np.isfinite(v)) for v in basis)
        or any(
            not np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-10, rtol=0.0)
            for v in basis
        )
        or not np.allclose(np.cross(p, q), k, atol=1e-10, rtol=0.0)
    ):
        raise ValueError(
            "sky_basis must be finite, orthonormal and right-handed with p cross q=k"
        )
    orbits = r[..., None]
    geometry = response.prepare_response_geometry(orbits)
    links, _ = response.response_from_geometry(
        geometry, f, tuple(map(jnp.asarray, basis))
    )
    paths, _ = response.get_path_response(
        jnp.asarray(MICHELSON_PATHS), f, geometry.arm_lengths, links
    )
    timing = paths[::2, 0] - paths[1::2, 0]
    factor = timing_readout_factor(f, readout, carrier_hz=carrier_hz)
    return timing * factor[None, None, :, None]


def _spectrum(value, n_frequency, name):
    value = np.asarray(value)
    if np.iscomplexobj(value) or not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError(name + " must be real, finite and nonnegative")
    if value.shape == (n_frequency,):
        value = value[:, None]
    elif value.ndim != 0 and value.shape != (n_frequency, 6):
        raise ValueError(name + " must be scalar, (F,), or (F,6) in LINKS order")
    try:
        return jnp.asarray(np.broadcast_to(value, (n_frequency, 6)), dtype=jnp.float64)
    except ValueError as exc:
        raise ValueError(
            name + " must be scalar, (F,), or (F,6) in LINKS order"
        ) from exc


def static_tdi_noise_covariance(
    positions_au,
    frequencies_hz,
    optical_psd,
    proof_mass_psd,
    *,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """One-sided C[f,XYZ,XYZ], retaining shared proof-mass identities.

    Each input is a primitive fractional-frequency PSD in Hz^-1, scalar, (F,),
    or (F,6) in LINKS order. Six optical noises and six proof masses are mutually
    independent, but n_ij=o_ij+p_ij+D_ij p_ji makes opposite LINKS correlated.
    Caller supplies physical spectra; there are no mission defaults. Output is
    Hz^-1, s²/Hz or rad²/Hz for fractional_frequency, timing or phase respectively.
    Recovering timing/phase from fractional-frequency noise excludes f=0.
    """
    _, f, tau = _inputs(positions_au, frequencies_hz)
    m, d = _matrix(f, tau)
    so = _spectrum(optical_psd, f.size, "optical_psd")
    sp = _spectrum(proof_mass_psd, f.size, "proof_mass_psd")
    bp = jnp.broadcast_to(jnp.eye(6, dtype=jnp.complex128), (f.size, 6, 6))
    for ell, (i, j) in enumerate(LINKS):
        bp = bp.at[:, ell, _INDEX[j, i]].add(d[:, ell])
    mp = m @ bp
    cov = jnp.einsum("fcl,fl,fdl->fcd", m, so, m.conj())
    cov += jnp.einsum("fcl,fl,fdl->fcd", mp, sp, mp.conj())
    factor = timing_readout_factor(f, readout, carrier_hz=carrier_hz)
    if readout != "fractional_frequency":
        if np.any(np.asarray(f) == 0):
            raise ValueError(
                "Timing/phase noise conversion requires strictly positive frequencies"
            )
        conversion = factor / (-2j * jnp.pi * f)
        cov *= jnp.abs(conversion[:, None, None]) ** 2
    return cov

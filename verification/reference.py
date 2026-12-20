"""Independent frozen-node GW timing oracle.

No jax_gw imports. Coordinates are light-seconds, frequencies are Hz.
Paths are chronological (emitter first, final receiver last).
The metric convention is h_ab(t,x) = e_ab exp(+2πif(t-k·x)).
Integration is over the unperturbed null ray, not the production transfer formula.
See ../derivations.md for the derivation and source equation map.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss


def sky_basis(theta, phi):
    """Source colatitude/longitude -> propagation k and transverse p,q."""
    theta, phi = np.broadcast_arrays(theta, phi)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    k = -np.stack((st * cp, st * sp, ct), axis=-1)
    p = np.stack((ct * cp, ct * sp, -st), axis=-1)
    q = np.stack((-sp, cp, np.zeros_like(sp)), axis=-1)
    return k, p, q


def tensors(p, q):
    return np.stack(
        (
            np.einsum("sa,sb->sab", p, p) - np.einsum("sa,sb->sab", q, q),
            np.einsum("sa,sb->sab", p, q) + np.einsum("sa,sb->sab", q, p),
        ),
        axis=1,
    )


def ray_integral(nodes, path, frequencies, basis, order=64):
    """Return (epoch, frequency, sky, polarization) timing response in seconds.

    For every segment evaluate the field directly at quadrature points along
    the chronological null ray, with t=0 at final reception. No pair flattening,
    sinc, or production delay/antenna routines are used.
    """
    nodes, frequencies = np.asarray(nodes), np.asarray(frequencies)
    k, p, q = basis
    e = tensors(p, q)
    abscissa, weights = leggauss(order)
    fraction, weights = (abscissa + 1) / 2, weights / 2
    vertices = nodes[:, path]
    displacement = np.diff(vertices, axis=1)
    length = np.linalg.norm(displacement, axis=-1)
    result = np.zeros((len(nodes), len(frequencies), len(k), 2), dtype=complex)
    for j in range(len(path) - 1):
        direction = displacement[:, j] / length[:, j, None]
        # Geometric tensor contraction, independently from antenna_pattern.
        contraction = np.einsum("ta,spab,tb->tsp", direction, e, direction)
        x = (
            vertices[:, j, None, :]
            + fraction[None, :, None] * displacement[:, j, None, :]
        )
        arrival_lookback = length[:, j + 1 :].sum(axis=1)
        t = -arrival_lookback[:, None] - length[:, j, None] * (1 - fraction[None, :])
        field_argument = t[:, :, None] - np.einsum("tqa,sa->tqs", x, k)
        field = np.exp(
            2j * np.pi * frequencies[None, :, None, None] * field_argument[:, None]
        )
        integrated_field = (
            np.einsum("tfqs,q->tfs", field, weights) * length[:, j, None, None]
        )
        result += 0.5 * integrated_field[..., None] * contraction[:, None]
    return result


def dc_path(nodes, path, basis):
    """Constant metric integral: half the sum of length-weighted projections."""
    _, p, q = basis
    d = np.diff(np.asarray(nodes)[:, path], axis=1)
    length = np.linalg.norm(d, axis=-1)
    return 0.5 * np.einsum("tja,spab,tjb,tj->tsp", d, tensors(p, q), d, 1 / length)


def round_trip_tensor(arm, frequencies, basis):
    """Closed round-trip timing formula, Romano & Cornish (2017), Eq. 5.27.

    The origin is at the beam splitter. Their n=-k, and numpy.sinc uses πx.
    This analytic comparator is separate from the null-ray quadrature oracle.
    """
    k, p, q = basis
    length = np.linalg.norm(arm)
    unit = np.asarray(arm) / length
    n_dot_u = -k @ unit
    a = np.pi * np.asarray(frequencies)[:, None] * length
    transfer = (
        length
        * np.exp(-2j * a)
        * (
            np.exp(-1j * a * (1 - n_dot_u)) * np.sinc(a * (1 + n_dot_u) / np.pi)
            + np.exp(1j * a * (1 + n_dot_u)) * np.sinc(a * (1 - n_dot_u) / np.pi)
        )
    )
    return (
        0.5
        * transfer[..., None]
        * np.einsum("a,spab,b->sp", unit, tensors(p, q), unit)[None]
    )


def michelson_dc(arm_u, arm_v, basis):
    """Standard equal-arm strain detector tensor D=(u⊗u-v⊗v)/2."""
    u, v = np.asarray(arm_u), np.asarray(arm_v)
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    detector = 0.5 * (np.outer(u, u) - np.outer(v, v))
    return np.einsum("ab,spab->sp", detector, tensors(*basis[1:]))

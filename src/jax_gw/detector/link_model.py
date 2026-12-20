"""Frozen directed-link models for interferometric detector graphs.

The public constructors validate ordinary host arrays.  The transfer matrices
and contractions are array-only JAX operations once a :class:`StaticDirectedLinks`
has been prepared.  Links are always stored as ``(receiver, emitter)`` pairs.

The Fourier convention is ``exp(+2*pi*i*f*t)``.  Thus a link light-time delay
is ``D=exp(-2*pi*i*f*tau)`` and a timing response is converted to received-minus-
local fractional frequency with ``-2*pi*i*f``.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from jax_gw.detector import response


class StaticDirectedLinks(NamedTuple):
    """Array-only description of a frozen directed graph.

    ``positions_au`` has axes ``[node, xyz]`` and ``links`` has axes
    ``[link, (receiver, emitter)]``.  ``arms_au`` and ``directions`` point from
    emitter to receiver.  Lengths are AU and light times are seconds.
    """

    positions_au: jnp.ndarray
    links: jnp.ndarray
    arms_au: jnp.ndarray
    lengths_au: jnp.ndarray
    directions: jnp.ndarray
    light_times_s: jnp.ndarray


def prepare_static_links(positions_au, links) -> StaticDirectedLinks:
    """Validate and prepare a nonempty frozen directed graph.

    Positions must be finite float64 values in AU.  ``links`` must explicitly
    list unique, non-self directed edges as receiver first, emitter second.
    Only listed edges are present; the graph need not be complete or reciprocal.
    """

    positions = np.asarray(positions_au)
    edge_array = np.asarray(links)
    if positions.dtype != np.float64:
        raise TypeError(
            "positions_au must be float64 before AU-scale geometry is constructed"
        )
    if (
        positions.ndim != 2
        or positions.shape[0] < 2
        or positions.shape[1] != 3
        or not np.all(np.isfinite(positions))
    ):
        raise ValueError("positions_au must have finite shape (N_nodes >= 2, 3)")
    if edge_array.ndim != 2 or edge_array.shape[0] < 1 or edge_array.shape[1] != 2:
        raise ValueError("links must have shape (N_links >= 1, 2)")
    if not np.issubdtype(edge_array.dtype, np.integer):
        raise TypeError("links must contain integer (receiver, emitter) labels")
    edge_array = edge_array.astype(np.int32, copy=False)
    if np.any(edge_array < 0) or np.any(edge_array >= positions.shape[0]):
        raise ValueError("link node labels must lie in [0, N_nodes)")
    if np.any(edge_array[:, 0] == edge_array[:, 1]):
        raise ValueError("self-links are not allowed")
    if len({tuple(edge) for edge in edge_array.tolist()}) != edge_array.shape[0]:
        raise ValueError("links must not contain duplicate directed edges")

    arms = positions[edge_array[:, 0]] - positions[edge_array[:, 1]]
    lengths = np.linalg.norm(arms, axis=-1)
    if np.any(lengths <= 0.0):
        raise ValueError("the endpoints of every listed link must be distinct")
    if jnp.asarray(positions).dtype != jnp.float64:
        raise TypeError(
            "Enable JAX x64 before creating arrays; this module never changes global config"
        )
    return StaticDirectedLinks(
        positions_au=jnp.asarray(positions),
        links=jnp.asarray(edge_array),
        arms_au=jnp.asarray(arms),
        lengths_au=jnp.asarray(lengths),
        directions=jnp.asarray(arms / lengths[:, None]),
        light_times_s=jnp.asarray(lengths / response.C_IN_AU_PER_S),
    )


def _frequencies(frequencies_hz):
    frequencies = np.asarray(frequencies_hz)
    if frequencies.dtype != np.float64:
        raise TypeError(
            "frequencies_hz must be float64; enable JAX x64 before creating arrays"
        )
    if (
        frequencies.ndim != 1
        or frequencies.size == 0
        or not np.all(np.isfinite(frequencies))
        or np.any(frequencies < 0.0)
    ):
        raise ValueError("frequencies_hz must be a nonempty finite nonnegative vector")
    if jnp.asarray(frequencies).dtype != jnp.float64:
        raise TypeError(
            "Enable JAX x64 before creating arrays; this module never changes global config"
        )
    return jnp.asarray(frequencies)


def delay_factors(model: StaticDirectedLinks, frequencies_hz):
    """Return ``D[f, link] = exp(-2*pi*i*f*light_time)``."""

    frequencies = jnp.asarray(frequencies_hz)
    return jnp.exp(-2j * jnp.pi * frequencies[:, None] * model.light_times_s[None, :])


def laser_transfer_matrix(model: StaticDirectedLinks, frequencies_hz):
    """Return ``B_C[f, link, node]`` for ``D C_emitter - C_receiver``."""

    frequencies = jnp.asarray(frequencies_hz)
    delays = delay_factors(model, frequencies)
    n_nodes = model.positions_au.shape[0]
    matrix = jnp.zeros(
        (frequencies.shape[0], model.links.shape[0], n_nodes),
        dtype=jnp.complex128,
    )
    link_index = jnp.arange(model.links.shape[0])
    receivers, emitters = model.links.T
    matrix = matrix.at[:, link_index, emitters].set(delays)
    return matrix.at[:, link_index, receivers].add(-1.0)


def displacement_transfer_matrix(model: StaticDirectedLinks, frequencies_hz):
    """Return ``B_v[f, link, node, xyz]`` for endpoint displacement noise.

    The primitive is dimensionless Cartesian velocity ``v/c`` at each node.
    For the unit vector ``n`` pointing emitter to receiver, the link readout is
    ``n dot (D v_emitter/c - v_receiver/c)``.  A coordinate displacement in
    metres must first be converted in Fourier space to ``(2*pi*i*f/c) x``;
    with this module's convention, velocity is ``+2*pi*i*f*x``.
    """

    frequencies = jnp.asarray(frequencies_hz)
    delays = delay_factors(model, frequencies)
    n_nodes = model.positions_au.shape[0]
    matrix = jnp.zeros(
        (frequencies.shape[0], model.links.shape[0], n_nodes, 3),
        dtype=jnp.complex128,
    )
    link_index = jnp.arange(model.links.shape[0])
    receivers, emitters = model.links.T
    matrix = matrix.at[:, link_index, emitters, :].set(
        delays[..., None] * model.directions[None, :, :]
    )
    return matrix.at[:, link_index, receivers, :].add(-model.directions[None, :, :])


def shot_transfer_matrix(model: StaticDirectedLinks, frequencies_hz):
    """Return the identity map ``B_s[f, link, shot_link]``."""

    frequencies = jnp.asarray(frequencies_hz)
    identity = jnp.eye(model.links.shape[0], dtype=jnp.complex128)
    return jnp.broadcast_to(identity, (frequencies.shape[0],) + identity.shape)


def noise_transfer_matrices(model: StaticDirectedLinks, frequencies_hz):
    """Return laser, endpoint-velocity, and per-link shot transfer matrices."""

    return (
        laser_transfer_matrix(model, frequencies_hz),
        displacement_transfer_matrix(model, frequencies_hz),
        shot_transfer_matrix(model, frequencies_hz),
    )


def _sky_basis(sky_basis):
    basis = tuple(np.asarray(value) for value in sky_basis)
    if len(basis) != 3 or any(value.dtype != np.float64 for value in basis):
        raise TypeError("sky_basis must contain three float64 arrays")
    if (
        any(value.ndim != 2 or value.shape[1] != 3 for value in basis)
        or any(value.shape != basis[0].shape for value in basis)
        or basis[0].shape[0] == 0
    ):
        raise ValueError("sky_basis arrays must share nonempty shape (sky, 3)")
    k_hat, u_hat, v_hat = basis
    if any(not np.all(np.isfinite(value)) for value in basis):
        raise ValueError("sky_basis must be finite")
    if any(
        not np.allclose(np.linalg.norm(value, axis=1), 1.0, atol=1e-10, rtol=0.0)
        for value in basis
    ):
        raise ValueError("sky_basis vectors must be unit length")
    if (
        not np.allclose(np.sum(k_hat * u_hat, axis=1), 0.0, atol=1e-10, rtol=0.0)
        or not np.allclose(np.sum(k_hat * v_hat, axis=1), 0.0, atol=1e-10, rtol=0.0)
        or not np.allclose(np.cross(u_hat, v_hat), k_hat, atol=1e-10, rtol=0.0)
    ):
        raise ValueError(
            "sky_basis must be orthonormal and right-handed (u cross v = k)"
        )
    return tuple(jnp.asarray(value) for value in basis)


def readout_factor(frequencies_hz, readout="fractional_frequency", *, carrier_hz=None):
    """Return the multiplier from timing seconds to the requested link readout."""

    frequencies = jnp.asarray(frequencies_hz)
    if readout == "timing":
        return jnp.ones_like(frequencies)
    if readout == "fractional_frequency":
        return -2j * jnp.pi * frequencies
    if readout == "phase":
        if carrier_hz is None or not np.isfinite(carrier_hz) or carrier_hz <= 0:
            raise ValueError("phase readout requires a finite positive carrier_hz")
        return jnp.full_like(frequencies, -2.0 * jnp.pi * carrier_hz)
    raise ValueError("readout must be timing, phase, or fractional_frequency")


def link_response(
    model: StaticDirectedLinks,
    frequencies_hz,
    sky_basis,
    *,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """Return directed-link GW response with axes ``[link, sky, frequency, pol]``.

    The existing response engine computes timing seconds per unit TT metric
    amplitude for every ordered pair.  This wrapper selects the graph edges and
    defaults to received-minus-local fractional-frequency readout.
    """

    frequencies = _frequencies(frequencies_hz)
    basis = _sky_basis(sky_basis)
    geometry = response.prepare_response_geometry(model.positions_au[..., None])
    all_links, _ = response.response_from_geometry(geometry, frequencies, basis)
    n_nodes = model.positions_au.shape[0]
    indices = response.flat_index(model.links[:, 0], model.links[:, 1], n_nodes)
    timing = all_links[indices, 0]
    factor = readout_factor(frequencies, readout=readout, carrier_hz=carrier_hz)
    return timing * factor[None, None, :, None]


def apply_link_combination(coefficients, link_values):
    """Apply ``G[f, channel, link]`` to values with axes ``[f, link, ...]``.

    The result has axes ``[f, channel, ...]``.  This is a pure JAX contraction;
    callers may JIT it after host-side shape validation at their API boundary.
    """

    return jnp.einsum("fcl,fl...->fc...", coefficients, link_values)


def combination_noise_covariance(coefficients, link_covariance):
    """Apply ``G[f,channel,link]`` to ``C[f,link,link]``.

    Returns ``G C G^dagger`` with axes ``[frequency, channel, channel]``.
    This low-level function is useful for an already assembled full link
    covariance.  When primitive laser terms cancel exactly, use
    :func:`primitive_noise_covariance`, which combines their amplitudes before
    squaring and therefore retains substantially more floating-point dynamic
    range.
    """

    return jnp.einsum(
        "fcl,flm,fdm->fcd", coefficients, link_covariance, coefficients.conj()
    )


# Descriptive alias for callers that prefer to name the input object.
combine_link_covariance = combination_noise_covariance


def combination_response(
    coefficients,
    model: StaticDirectedLinks,
    frequencies_hz,
    sky_basis,
    *,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """Return a combined GW response with axes ``[channel, sky, f, pol]``."""

    links = link_response(
        model,
        frequencies_hz,
        sky_basis,
        readout=readout,
        carrier_hz=carrier_hz,
    )
    frequency_first = jnp.moveaxis(links, 2, 0)
    combined = apply_link_combination(coefficients, frequency_first)
    return jnp.moveaxis(combined, 0, 2)


def _source_covariance(value, n_frequency, source_shape, name):
    """Host validation/broadcasting for diagonal or full primitive spectra."""

    array = np.asarray(value)
    n_source = int(np.prod(source_shape))
    full_shape = (n_frequency, n_source, n_source)
    structured_full = (n_frequency,) + source_shape + source_shape
    diagonal_shape = (n_frequency,) + source_shape

    diagonal_input = False
    if array.ndim == 0:
        diagonal_input = True
        diagonal = np.broadcast_to(array, diagonal_shape)
        flat = diagonal.reshape(n_frequency, n_source)
        result = np.eye(n_source)[None, :, :] * flat[:, None, :]
    elif array.shape == (n_frequency,):
        diagonal_input = True
        diagonal = np.broadcast_to(
            array.reshape((n_frequency,) + (1,) * len(source_shape)), diagonal_shape
        )
        flat = diagonal.reshape(n_frequency, n_source)
        result = np.eye(n_source)[None, :, :] * flat[:, None, :]
    elif array.shape == source_shape:
        diagonal_input = True
        diagonal = np.broadcast_to(array, diagonal_shape)
        flat = diagonal.reshape(n_frequency, n_source)
        result = np.eye(n_source)[None, :, :] * flat[:, None, :]
    elif array.shape == diagonal_shape:
        diagonal_input = True
        flat = array.reshape(n_frequency, n_source)
        result = np.eye(n_source)[None, :, :] * flat[:, None, :]
    elif array.shape == structured_full:
        result = array.reshape(full_shape)
    elif array.shape == full_shape:
        result = array
    else:
        raise ValueError(
            f"{name} must be scalar, (F,), diagonal {source_shape} or "
            f"(F,{','.join(map(str, source_shape))}), or a full covariance"
        )

    if not np.all(np.isfinite(result)):
        raise ValueError(name + " must be finite")
    if diagonal_input and (
        np.any(np.imag(array) != 0.0) or np.any(np.real(array) < 0.0)
    ):
        raise ValueError(name + " diagonal spectra must be real and nonnegative")
    scale = np.max(np.abs(result), axis=(-2, -1))
    hermitian_error = np.max(
        np.abs(result - np.swapaxes(result.conj(), -1, -2)), axis=(-2, -1)
    )
    if np.any(hermitian_error > 1e-12 * scale):
        raise ValueError(name + " must be Hermitian")
    eigenvalues = np.linalg.eigvalsh(result)
    if np.any(eigenvalues < -1e-12 * scale[:, None]):
        raise ValueError(name + " must be positive semidefinite")
    return jnp.asarray(result, dtype=jnp.complex128)


def link_noise_covariance(
    model: StaticDirectedLinks,
    frequencies_hz,
    *,
    laser_covariance=0.0,
    displacement_covariance=0.0,
    shot_covariance=0.0,
):
    """Return full link covariance ``C[f, link, link]`` in ``Hz^-1``.

    All primitives are fractional-frequency amplitude streams and covariance
    inputs are their one-sided PSD matrices in ``Hz^-1``.  Diagonal shorthand
    is accepted: laser ``[f,node]``, displacement ``[f,node,xyz]``, and shot
    ``[f,link]``.  Full shapes are respectively ``[f,node,node]``,
    ``[f,node,xyz,node,xyz]``, and ``[f,link,link]``.  Reusing the same node
    columns in the transfer matrices preserves endpoint sharing between links.
    """

    frequencies = _frequencies(frequencies_hz)
    n_frequency = frequencies.shape[0]
    n_nodes = model.positions_au.shape[0]
    n_links = model.links.shape[0]
    laser_cov = _source_covariance(
        laser_covariance, n_frequency, (n_nodes,), "laser_covariance"
    )
    displacement_cov = _source_covariance(
        displacement_covariance,
        n_frequency,
        (n_nodes, 3),
        "displacement_covariance",
    )
    shot_cov = _source_covariance(
        shot_covariance, n_frequency, (n_links,), "shot_covariance"
    )
    laser, displacement, shot = noise_transfer_matrices(model, frequencies)
    displacement = displacement.reshape(n_frequency, n_links, 3 * n_nodes)

    def propagate(matrix, covariance):
        return jnp.einsum("fli,fij,fkj->flk", matrix, covariance, matrix.conj())

    return (
        propagate(laser, laser_cov)
        + propagate(displacement, displacement_cov)
        + propagate(shot, shot_cov)
    )


def primitive_noise_covariance(
    coefficients,
    model: StaticDirectedLinks,
    frequencies_hz,
    *,
    laser_covariance=0.0,
    displacement_covariance=0.0,
    shot_covariance=0.0,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """Return combined covariance ``C[f, channel, channel]``.

    ``coefficients`` has axes ``[frequency, channel, link]``.  Primitive noise
    covariances are defined in fractional-frequency units.  The laser,
    displacement, and shot families are mutually uncorrelated; full covariance
    within each family is allowed.  Transfer amplitudes are combined before
    multiplying by primitive PSDs, so small cancellation residuals are not
    swamped by first forming a large link covariance.  Optional timing or phase
    output applies the same readout conversion as the signal and requires
    strictly positive frequencies.
    """

    frequencies = _frequencies(frequencies_hz)
    coefficients = jnp.asarray(coefficients)
    expected = (frequencies.shape[0], model.links.shape[0])
    if (
        coefficients.ndim != 3
        or coefficients.shape[0] != expected[0]
        or coefficients.shape[2] != expected[1]
    ):
        raise ValueError("coefficients must have shape (F, N_channels, N_links)")
    n_frequency = frequencies.shape[0]
    n_nodes = model.positions_au.shape[0]
    n_links = model.links.shape[0]
    laser_cov = _source_covariance(
        laser_covariance, n_frequency, (n_nodes,), "laser_covariance"
    )
    displacement_cov = _source_covariance(
        displacement_covariance,
        n_frequency,
        (n_nodes, 3),
        "displacement_covariance",
    )
    shot_cov = _source_covariance(
        shot_covariance, n_frequency, (n_links,), "shot_covariance"
    )
    laser, displacement, shot = noise_transfer_matrices(model, frequencies)
    displacement = displacement.reshape(n_frequency, n_links, 3 * n_nodes)

    def combined_source_covariance(matrix, covariance):
        transfer = jnp.einsum("fcl,fli->fci", coefficients, matrix)
        return jnp.einsum("fci,fij,fdj->fcd", transfer, covariance, transfer.conj())

    combined = (
        combined_source_covariance(laser, laser_cov)
        + combined_source_covariance(displacement, displacement_cov)
        + combined_source_covariance(shot, shot_cov)
    )
    if readout != "fractional_frequency":
        if np.any(np.asarray(frequencies) == 0.0):
            raise ValueError(
                "timing/phase noise conversion requires positive frequencies"
            )
        factor = readout_factor(frequencies, readout=readout, carrier_hz=carrier_hz) / (
            -2j * jnp.pi * frequencies
        )
        combined = combined * jnp.abs(factor[:, None, None]) ** 2
    else:
        readout_factor(frequencies, readout=readout, carrier_hz=carrier_hz)
    return combined

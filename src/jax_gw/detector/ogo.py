"""Frozen equal-arm Octahedral Gravitational Observatory (OGO) Y1 channel.

This module implements the published first Y combination as an explicit linear
combination of one-way directed links.  It is a fixed observable for a regular
octahedron, not a causal path compiler or a delay-algebra optimizer.
"""

import jax.numpy as jnp
import numpy as np

from jax_gw.detector import link_model


NODES = ("A", "B", "C", "D", "E", "F")
NODE_INDEX = {name: index for index, name in enumerate(NODES)}
OPPOSITE = {0: 3, 3: 0, 1: 4, 4: 1, 2: 5, 5: 2}

# The 24 physical directed octahedron edges.  Every vertex connects to all
# vertices except itself and its antipode.  Pair order is receiver, emitter.
OGO_LINKS = tuple(
    (receiver, emitter)
    for receiver in range(6)
    for emitter in range(6)
    if emitter != receiver and emitter != OPPOSITE[receiver]
)
LINK_INDEX = {link: index for index, link in enumerate(OGO_LINKS)}


def ogo_positions(arm_length_au):
    """Return regular-octahedron vertices ``[A..F, xyz]`` in AU.

    The opposite pairs are A/D on x, B/E on y, and C/F on z.  Their radius is
    ``arm_length/sqrt(2)``, so every one of the 24 listed directed edges has the
    requested arm length.  The origin and global orientation are conventional.
    """

    arm_length = np.asarray(arm_length_au)
    if arm_length.dtype != np.float64 or arm_length.ndim != 0:
        raise TypeError("arm_length_au must be a float64 scalar")
    if not np.isfinite(arm_length) or arm_length <= 0.0:
        raise ValueError("arm_length_au must be finite and positive")
    radius = arm_length / np.sqrt(2.0)
    return jnp.asarray(
        radius
        * np.array(
            [
                [1.0, 0.0, 0.0],  # A
                [0.0, 1.0, 0.0],  # B
                [0.0, 0.0, 1.0],  # C
                [-1.0, 0.0, 0.0],  # D
                [0.0, -1.0, 0.0],  # E
                [0.0, 0.0, -1.0],  # F
            ],
            dtype=np.float64,
        )
    )


def ogo_model(arm_length_au):
    """Prepare the 24 directed links of a frozen regular OGO octahedron."""

    return link_model.prepare_static_links(ogo_positions(arm_length_au), OGO_LINKS)


def _edge(emitter, receiver):
    """Map paper notation s_IJ (emitter I, receiver J) to link index."""

    return LINK_INDEX[(NODE_INDEX[receiver], NODE_INDEX[emitter])]


# Eq. (5a), represented as (undelayed sign, delayed sign) entries.  D is the
# common equal-arm delay.  Labels follow the paper's emitter-first s_IJ.
_Y1_TERMS = (
    (+1, False, "C", "D"),
    (+1, True, "A", "C"),
    (-1, False, "C", "A"),
    (-1, True, "D", "C"),
    (+1, False, "F", "D"),
    (+1, True, "A", "F"),
    (-1, False, "F", "A"),
    (-1, True, "D", "F"),
    (-1, False, "B", "D"),
    (-1, True, "A", "B"),
    (+1, False, "B", "A"),
    (+1, True, "D", "B"),
    (-1, False, "E", "D"),
    (-1, True, "A", "E"),
    (+1, False, "E", "A"),
    (+1, True, "D", "E"),
)


def y1_coefficients(model, frequencies_hz):
    """Return published OGO Y1 coefficients ``G[f, 1, link]`` (Eq. 5a).

    The model must use ``OGO_LINKS`` in their declared order and equal light
    times.  Keeping the model argument explicit makes the delay derive from the
    actual AU geometry rather than a second arm-length convention.
    """

    if model.links.shape != (len(OGO_LINKS), 2) or not np.array_equal(
        np.asarray(model.links), np.asarray(OGO_LINKS)
    ):
        raise ValueError("model must use OGO_LINKS in their declared order")
    light_times = np.asarray(model.light_times_s)
    if not np.allclose(light_times, light_times[0], rtol=1e-12, atol=0.0):
        raise ValueError("Y1 requires a frozen equal-arm OGO model")
    frequencies = jnp.asarray(frequencies_hz)
    delay = jnp.exp(-2j * jnp.pi * frequencies * model.light_times_s[0])
    coefficients = jnp.zeros(
        (frequencies.shape[0], 1, len(OGO_LINKS)), dtype=jnp.complex128
    )
    for sign, delayed, emitter, receiver in _Y1_TERMS:
        value = sign * (delay if delayed else jnp.ones_like(delay))
        coefficients = coefficients.at[:, 0, _edge(emitter, receiver)].add(value)
    return coefficients


def y1_response(
    model,
    frequencies_hz,
    sky_basis,
    *,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """Return OGO Y1 GW response with axes ``[1, sky, frequency, pol]``."""

    coefficients = y1_coefficients(model, frequencies_hz)
    return link_model.combination_response(
        coefficients,
        model,
        frequencies_hz,
        sky_basis,
        readout=readout,
        carrier_hz=carrier_hz,
    )


def y1_noise_covariance(
    model,
    frequencies_hz,
    *,
    laser_covariance=0.0,
    displacement_covariance=0.0,
    shot_covariance=0.0,
    readout="fractional_frequency",
    carrier_hz=None,
):
    """Return OGO Y1 covariance ``[frequency, 1, 1]``.

    Covariance inputs follow :func:`link_model.link_noise_covariance`.  In
    particular, a scalar shot PSD supplies one independent source per directed
    edge; Y1 contains sixteen nonzero link coefficients and hence has
    ``16*S_shot`` shot PSD for equal scalar ``S_shot``.
    """

    coefficients = y1_coefficients(model, frequencies_hz)
    return link_model.primitive_noise_covariance(
        coefficients,
        model,
        frequencies_hz,
        laser_covariance=laser_covariance,
        displacement_covariance=displacement_covariance,
        shot_covariance=shot_covariance,
        readout=readout,
        carrier_hz=carrier_hz,
    )

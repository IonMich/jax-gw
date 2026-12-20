"""Published frozen equal-arm OGO displacement-noise-free combinations.

The source is Wang et al., arXiv:1306.3865v2, Eqs. (6a-c) and (8a-g):
https://arxiv.org/pdf/1306.3865v2 . Polynomial coefficients below are integers
in ascending delay power, with the emitter-first link ordering printed after
Eq. (6). They are reordered into :data:`ogo.OGO_LINKS` at evaluation time.

Seven polynomial generators do not imply seven independent measurements at a
fixed frequency. Use their full noise covariance, including cross terms.
"""

import jax.numpy as jnp
import numpy as np

from jax_gw.detector import link_model, ogo


PAPER_LINKS = (
    "BA",
    "EA",
    "CA",
    "FA",
    "BD",
    "ED",
    "CD",
    "FD",
    "AB",
    "DB",
    "CB",
    "FB",
    "AE",
    "DE",
    "CE",
    "FE",
    "AC",
    "DC",
    "BC",
    "EC",
    "AF",
    "DF",
    "BF",
    "EF",
)
S_NAMES = tuple(f"S{i}" for i in range(1, 8))
Y_NAMES = tuple(f"Y{i}" for i in range(1, 4))

# Each entry is (D**0, D**1, ...). A singleton zero is a zero polynomial.
_S_POLYNOMIALS = (
    # Eq. (8a)
    (
        (0,),
        (0, 1, 1),
        (0,),
        (0, -1, -1),
        (1, -1),
        (1, 0, 1),
        (-1, 1),
        (-1, 0, -1),
        (0, 1, -1),
        (0,),
        (0, -1),
        (0, 0, 1),
        (-1, 0, -1),
        (-1, -1),
        (1,),
        (1, 1, 1),
        (0, -1, 1),
        (0,),
        (0, 1),
        (0, 0, -1),
        (1, 0, 1),
        (1, 1),
        (-1,),
        (-1, -1, -1),
    ),
    # Eq. (8b)
    (
        (1, 1),
        (1, 1),
        (-1, -1),
        (-1, -1),
        (-1, 1),
        (-1, 1),
        (1, -1),
        (1, -1),
        (0, -2),
        (0,),
        (0, 1),
        (0, 1),
        (0, -2),
        (0,),
        (0, 1),
        (0, 1),
        (0, 2),
        (0,),
        (0, -1),
        (0, -1),
        (0, 2),
        (0,),
        (0, -1),
        (0, -1),
    ),
    # Eq. (8c)
    (
        (0,),
        (0, 1),
        (0, -1),
        (0,),
        (-1,),
        (-1, 1),
        (1, -1),
        (1,),
        (1, -1),
        (1,),
        (-1, 1),
        (-1,),
        (0, -1),
        (0,),
        (0, 1),
        (0,),
        (0, 1),
        (0,),
        (0,),
        (0, -1),
        (-1, 1),
        (-1,),
        (1,),
        (1, -1),
    ),
    # Eq. (8d)
    (
        (0, 1),
        (0, -1, 1),
        (0, 1),
        (0, -1, -1),
        (2,),
        (2, -2, 1),
        (-2, 2),
        (-2, 0, -1),
        (-2, 2, -1),
        (-2,),
        (2, -2),
        (2, 0, 1),
        (0, 1, -1),
        (0, -1),
        (0, -1),
        (0, 1, 1),
        (0, -2, 1),
        (0,),
        (0,),
        (0, 2, -1),
        (2, -1, 1),
        (2, 1),
        (-2, -1),
        (-2, 1, -1),
    ),
    # Eq. (8e)
    (
        (0,),
        (0, 1, 1),
        (0, 0, -1),
        (0, -1),
        (1, -1),
        (1, 0, 1),
        (-1, 1, -1),
        (-1,),
        (0, 1, -1),
        (0,),
        (0, -1, 1),
        (0,),
        (-1, 0, -1),
        (-1, -1),
        (1, 0, 1),
        (1, 1),
        (0, 0, 1),
        (0, 1),
        (0,),
        (0, -1, -1),
        (1, -1, 1),
        (1,),
        (-1, 1),
        (-1, 0, -1),
    ),
    # Eq. (8f)
    (
        (2, 1, 1),
        (2, 1, 0, 1),
        (-2, -1, 1),
        (-2, -1, -2, -1),
        (-2, 2),
        (-2, 2, -1, 1),
        (2, -2, 2),
        (2, -2, -1, -1),
        (0, -4, 1, -1),
        (0,),
        (0, 2, -2),
        (0, 2, 1, 1),
        (0, -3, 0, -1),
        (0, 1, -1),
        (0, 1, -1),
        (0, 1, 2, 1),
        (0, 2, -1, 1),
        (0, -2),
        (0,),
        (0, 0, 1, -1),
        (0, 5, 0, 1),
        (0, 1, 1),
        (0, -3, -1),
        (0, -3, 0, -1),
    ),
    # Eq. (8g)
    (
        (1,),
        (1, 1),
        (-1,),
        (-1, -1),
        (0,),
        (0, 1),
        (0,),
        (0, -1),
        (0, -1),
        (0,),
        (0,),
        (0, 1),
        (-1, -1),
        (-1,),
        (1,),
        (1, 1),
        (0, 1),
        (0,),
        (0,),
        (0, -1),
        (1, 1),
        (1,),
        (-1,),
        (-1, -1),
    ),
)

_Y_POLYNOMIALS = (
    (
        (1,),
        (1,),
        (-1,),
        (-1,),
        (-1,),
        (-1,),
        (1,),
        (1,),
        (0, -1),
        (0, 1),
        (0,),
        (0,),
        (0, -1),
        (0, 1),
        (0,),
        (0,),
        (0, 1),
        (0, -1),
        (0,),
        (0,),
        (0, 1),
        (0, -1),
        (0,),
        (0,),
    ),
    (
        (0, -1),
        (0, 1),
        (0,),
        (0,),
        (0, -1),
        (0, 1),
        (0,),
        (0,),
        (1,),
        (1,),
        (-1,),
        (-1,),
        (-1,),
        (-1,),
        (1,),
        (1,),
        (0,),
        (0,),
        (0, 1),
        (0, -1),
        (0,),
        (0,),
        (0, 1),
        (0, -1),
    ),
    (
        (0,),
        (0,),
        (0, 1),
        (0, -1),
        (0,),
        (0,),
        (0, 1),
        (0, -1),
        (0,),
        (0,),
        (0, -1),
        (0, 1),
        (0,),
        (0,),
        (0, -1),
        (0, 1),
        (-1,),
        (-1,),
        (1,),
        (1,),
        (1,),
        (1,),
        (-1,),
        (-1,),
    ),
)


def _dense_polynomials(polynomials):
    result = np.zeros((len(polynomials), 24, 4), dtype=np.int64)
    for channel, entries in enumerate(polynomials):
        if len(entries) != 24:
            raise RuntimeError("published OGO channel must contain 24 entries")
        for link, coefficients in enumerate(entries):
            result[channel, link, : len(coefficients)] = coefficients
    result.setflags(write=False)
    return result


S_POLYNOMIALS = _dense_polynomials(_S_POLYNOMIALS)
Y_POLYNOMIALS = _dense_polynomials(_Y_POLYNOMIALS)
_PAPER_TO_OGO = np.asarray(
    [
        ogo.LINK_INDEX[(ogo.NODE_INDEX[label[1]], ogo.NODE_INDEX[label[0]])]
        for label in PAPER_LINKS
    ]
)
_OGO_TO_PAPER = np.argsort(_PAPER_TO_OGO)


def published_coefficients(model, frequencies_hz, *, family="S"):
    """Return ``G[frequency, channel, link]`` for the published combinations.

    ``family`` is ``"S"`` (S1..S7), ``"Y"`` (Y1..Y3), or ``"all"``
    (S1..S7 followed by Y1..Y3). A regular equal-arm model must use
    :data:`ogo.OGO_LINKS`. The common delay is ``exp(-2*pi*i*f*tau)``.
    """
    if model.links.shape != (24, 2) or not np.array_equal(
        np.asarray(model.links), np.asarray(ogo.OGO_LINKS)
    ):
        raise ValueError("model must use OGO_LINKS in their declared order")
    light_times = np.asarray(model.light_times_s)
    if not np.allclose(light_times, light_times[0], rtol=1e-12, atol=0.0):
        raise ValueError("published OGO channels require frozen equal arms")
    frequencies = link_model._frequencies(frequencies_hz)
    if family == "S":
        polynomials = S_POLYNOMIALS
    elif family == "Y":
        polynomials = Y_POLYNOMIALS
    elif family == "all":
        polynomials = np.concatenate((S_POLYNOMIALS, Y_POLYNOMIALS))
    else:
        raise ValueError("family must be 'S', 'Y', or 'all'")
    delay = jnp.exp(-2j * jnp.pi * frequencies * model.light_times_s[0])
    powers = delay[:, None] ** jnp.arange(4)[None, :]
    return jnp.einsum(
        "fk,clk->fcl", powers, jnp.asarray(polynomials[:, _OGO_TO_PAPER, :])
    )


def s_coefficients(model, frequencies_hz):
    """Return S1..S7 coefficients with shape ``[frequency, 7, 24]``."""
    return published_coefficients(model, frequencies_hz, family="S")


def y_coefficients(model, frequencies_hz):
    """Return Y1..Y3 coefficients with shape ``[frequency, 3, 24]``."""
    return published_coefficients(model, frequencies_hz, family="Y")


def paper_shot_noise_factors(frequencies_hz, light_time_s):
    """Return Eq. (9a-g) factors ``S_n / S_sn``, shape ``[frequency, 7]``.

    The paper's strain-equivalent one-link shot PSD ``S_sn`` must be converted
    to fractional-frequency PSD by ``(2*pi*f*tau)**2 = 4*epsilon**2``.
    These factors therefore equal ``4*epsilon**2 * sum_link(abs(S_i)**2)``;
    they are not raw fractional-frequency link PSD multipliers. Their zero at
    zero frequency comes from readout conversion, not cancellation of shot
    noise by the polynomial combinations.
    """
    epsilon = jnp.pi * jnp.asarray(frequencies_hz) * light_time_s
    c2, c4 = jnp.cos(2 * epsilon), jnp.cos(4 * epsilon)
    return (
        16
        * epsilon[:, None] ** 2
        * jnp.stack(
            (
                9 + 2 * c2 + 3 * c4,
                jnp.full_like(c2, 10),
                3 * (2 - c2),
                24 - 13 * c2 + 6 * c4,
                9 - 2 * c2 + 3 * c4,
                45 - 6 * c2 + 17 * c4,
                3 * (2 + c2),
            ),
            axis=-1,
        )
    )

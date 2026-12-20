"""Regenerate the independent fixture without importing JAX-GW.

SciPy is used for spherical harmonics and frequency integration.  The response
equations are implemented directly here so fixture production does not consume
the package API under test.
"""

from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import sph_harm_y


C_M_S = 299_792_458.0
JULIAN_YEAR_S = 365.25 * 86400.0
EXPOSURE_S = 4.0 * JULIAN_YEAR_S
ARM_LENGTH_M = 5.0e7
REFERENCE_HZ = 0.1
SPECTRAL_INDEX = -2.3
L_MAX = 6


def sky_grid():
    mu, mu_weights = np.polynomial.legendre.leggauss(40)
    phi = np.arange(80) * np.pi / 40
    theta, phi = np.meshgrid(np.arccos(mu), phi, indexing="ij")
    theta, phi = theta.ravel(), phi.ravel()
    k = np.array(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ]
    ).T
    p = np.array(
        [
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
            -np.sin(theta),
        ]
    ).T
    q = np.array([-np.sin(phi), np.cos(phi), np.zeros(len(phi))]).T
    polarization = np.stack(
        [
            np.einsum("si,sj->sij", p, p) - np.einsum("si,sj->sij", q, q),
            np.einsum("si,sj->sij", p, q) + np.einsum("si,sj->sij", q, p),
        ],
        axis=1,
    )
    weights = np.repeat(mu_weights, 80) * np.pi / 40
    labels, harmonics = [], []
    for ell in range(L_MAX + 1):
        for m in range(-ell, ell + 1):
            complex_y = sph_harm_y(ell, abs(m), theta, phi)
            if m == 0:
                real_y = complex_y.real
            elif m > 0:
                real_y = np.sqrt(2.0) * complex_y.real
            else:
                real_y = np.sqrt(2.0) * complex_y.imag
            labels.append((ell, m))
            harmonics.append(real_y)
    return k, polarization, weights, np.asarray(harmonics), np.asarray(labels)


def static_nodes_light_seconds():
    angles = np.arange(3) * 2.0 * np.pi / 3.0
    triangles = np.array(
        [
            np.column_stack(
                [
                    np.cos(angles + phase),
                    np.sin(angles + phase),
                    np.zeros(3),
                ]
            )
            for phase in (0.0, np.pi)
        ]
    )
    triangles *= ARM_LENGTH_M / np.sqrt(3.0) / C_M_S
    cy, sy = np.cos(0.71), np.sin(0.71)
    cz, sz = np.cos(0.29), np.sin(0.29)
    rotation = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    )
    return triangles @ rotation.T


def responses(nodes, k, polarization, frequencies):
    def link(start, end):
        arm = end - start
        light_time = np.linalg.norm(arm)
        direction = arm / light_time
        chi = np.pi * frequencies[None, :] * light_time * (1.0 - k @ direction)[:, None]
        contraction = np.einsum("i,spij,j->sp", direction, polarization, direction)
        receiver_phase = np.exp(
            -2j * np.pi * (k @ end)[:, None, None] * frequencies[None, :, None]
        )
        return (
            light_time
            / 2.0
            * contraction[:, None, :]
            * receiver_phase
            * np.exp(-1j * chi[:, :, None])
            * np.sinc(chi[:, :, None] / np.pi)
        )

    result = []
    for triangle in nodes:
        vertex, arm_b, arm_c = triangle

        def round_trip(endpoint):
            light_time = np.linalg.norm(endpoint - vertex)
            outbound_delay = np.exp(-2j * np.pi * frequencies * light_time)
            return (
                link(endpoint, vertex)
                + link(vertex, endpoint) * outbound_delay[None, :, None]
            )

        result.append(
            (round_trip(arm_b) - round_trip(arm_c)) / (2 * ARM_LENGTH_M / C_M_S)
        )
    return np.asarray(result)


def main():
    k, polarization, sky_weights, harmonics, labels = sky_grid()
    frequencies = np.geomspace(0.01, 10.0, 384)
    response = responses(static_nodes_light_seconds(), k, polarization, frequencies)
    directional_overlap = np.einsum("asfp,bsfp->absf", response, response.conj()) / 2.0
    overlap_modes = np.einsum(
        "qs,s,absf->abfq", harmonics, sky_weights, directional_overlap, optimize=True
    )
    noise_psd = (
        4.0 / ARM_LENGTH_M**2 * (2.0e-34 + 9.0e-34 / (2.0 * np.pi * frequencies) ** 4)
    )
    frequency_weight = (frequencies / REFERENCE_HZ) ** (
        2.0 * SPECTRAL_INDEX
    ) / noise_psd**2
    cross_modes = overlap_modes[0, 1]
    cross_fisher = (
        2.0
        * EXPOSURE_S
        * trapezoid(
            frequency_weight[:, None, None]
            * np.real(cross_modes[:, :, None].conj() * cross_modes[:, None, :]),
            frequencies,
            axis=0,
        )
    )
    full_fisher = EXPOSURE_S * trapezoid(
        frequency_weight[:, None, None]
        * np.einsum("abfq,abfr->fqr", overlap_modes.conj(), overlap_modes).real,
        frequencies,
        axis=0,
    )
    noise_ell = np.array(
        [
            (2 * ell + 1)
            / np.trace(cross_fisher[np.ix_(labels[:, 0] == ell, labels[:, 0] == ell)])
            for ell in range(L_MAX + 1)
        ]
    )
    output = Path(__file__).with_name("bbo_cross_pair_reference.npz")
    np.savez_compressed(
        output,
        f=frequencies,
        P=noise_psd,
        G=overlap_modes,
        Fcross=cross_fisher,
        Ffull=full_fisher,
        labels=labels,
        N=noise_ell,
    )
    print(output)


if __name__ == "__main__":
    main()

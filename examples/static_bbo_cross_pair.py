"""Run the experimental cross-pair calculation on one static BBO-like pair.

This connects the existing JAX-GW Michelson response implementation to the new
full-real-mode Fisher kernel.  It is a static independent-noise calculation,
not a time-scanned BBO forecast.
"""

import argparse
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jax_gw.detector.overlap import unpolarized_cross_overlap  # noqa: E402
from jax_gw.detector.pixel import (  # noqa: E402
    get_directional_basis,
    get_sph_harm_values,
)
from jax_gw.detector.response import create_cyclic_permutation_paths  # noqa: E402
from jax_gw.pipes.N_ell import get_michelson_triplet  # noqa: E402
from jax_gw.pipes.cross_pair import (  # noqa: E402
    cross_pair_fisher,
    cross_pair_trace_summary,
)


AU_M = 149_597_870_700.0
JULIAN_YEAR_S = 365.25 * 86400.0


def static_triangle_nodes_au(arm_length_m):
    """Two interlaced equal-arm triangles with one generic rigid orientation."""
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
    triangles *= arm_length_m / np.sqrt(3.0) / AU_M
    cy, sy = np.cos(0.71), np.sin(0.71)
    cz, sz = np.cos(0.29), np.sin(0.29)
    rotation = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    )
    return triangles @ rotation.T


def sky_grid_and_real_modes(n_theta, n_phi, l_max):
    mu, mu_weights = np.polynomial.legendre.leggauss(n_theta)
    theta = np.arccos(mu)
    phi = np.arange(n_phi) * (2.0 * np.pi / n_phi)
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    sky_basis = get_directional_basis(theta_grid.ravel(), phi_grid.ravel())
    sky_weights = np.repeat(mu_weights, n_phi) * (2.0 * np.pi / n_phi)

    complex_modes = get_sph_harm_values(l_max, theta, phi)
    labels = []
    real_modes = []
    for ell in range(l_max + 1):
        for m in range(-ell, ell + 1):
            value = complex_modes[ell, abs(m)]
            if m == 0:
                value = jnp.real(value)
            elif m > 0:
                value = jnp.sqrt(2.0) * jnp.real(value)
            else:
                value = jnp.sqrt(2.0) * jnp.imag(value)
            labels.append((ell, m))
            real_modes.append(value)
    return sky_basis, jnp.asarray(sky_weights), jnp.stack(real_modes), np.array(labels)


def calculate(args):
    frequencies_hz = jnp.geomspace(args.f_min_hz, args.f_max_hz, args.n_frequency)
    sky_basis, sky_weights, real_modes, labels = sky_grid_and_real_modes(
        args.n_theta, args.n_phi, args.l_max
    )
    paths = create_cyclic_permutation_paths(jnp.array([0, 1, 0]), 3)
    responses = []
    for triangle in static_triangle_nodes_au(args.arm_length_m):
        orbits = jnp.asarray(triangle)[..., None]
        responses.append(
            get_michelson_triplet(orbits, frequencies_hz, sky_basis, paths)[0, 0]
        )

    directional_overlap = unpolarized_cross_overlap(responses[0], responses[1])
    g_modes = jnp.einsum("ms,s,sf->fm", real_modes, sky_weights, directional_overlap)[
        None, ...
    ]
    noise_psd = (
        4.0
        / args.arm_length_m**2
        * (
            args.position_noise_m2_hz
            + args.acceleration_noise_m2_s4_hz / (2.0 * jnp.pi * frequencies_hz) ** 4
        )
    )
    exposure_s = args.exposure_years * JULIAN_YEAR_S
    spectral_shape = (
        frequencies_hz / args.reference_frequency_hz
    ) ** args.spectral_index
    fisher = cross_pair_fisher(
        g_modes,
        noise_psd[None, :],
        noise_psd[None, :],
        frequencies_hz,
        jnp.array([exposure_s]),
        spectral_shape,
    )
    summary = cross_pair_trace_summary(fisher, labels)
    return frequencies_hz, noise_psd, labels, fisher, summary, exposure_s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=Path("bbo-cross-pair-output")
    )
    parser.add_argument("--arm-length-m", type=float, default=5.0e7)
    parser.add_argument("--f-min-hz", type=float, default=1.0e-2)
    parser.add_argument("--f-max-hz", type=float, default=1.0e1)
    parser.add_argument("--n-frequency", type=int, default=96)
    parser.add_argument("--n-theta", type=int, default=16)
    parser.add_argument("--n-phi", type=int, default=32)
    parser.add_argument("--l-max", type=int, default=4)
    parser.add_argument("--exposure-years", type=float, default=4.0)
    parser.add_argument("--reference-frequency-hz", type=float, default=0.1)
    parser.add_argument("--spectral-index", type=float, default=-2.3)
    parser.add_argument("--position-noise-m2-hz", type=float, default=2.0e-34)
    parser.add_argument("--acceleration-noise-m2-s4-hz", type=float, default=9.0e-34)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frequencies, noise_psd, labels, fisher, summary, exposure_s = calculate(args)

    matrix_path = args.output_dir / "static_bbo_cross_pair.npz"
    np.savez_compressed(
        matrix_path,
        fisher=np.asarray(fisher),
        mode_labels=labels,
        frequencies_hz=np.asarray(frequencies),
        channel_a_noise_psd=np.asarray(noise_psd),
        channel_b_noise_psd=np.asarray(noise_psd),
        exposure_weights_s=np.array([exposure_s]),
        ell=np.asarray(summary.ell),
        fisher_trace=np.asarray(summary.fisher_trace),
        noise_ell=np.asarray(summary.noise_ell),
    )
    record = {
        "scope": "experimental static independent-cross-pair calculation; not a full BBO forecast",
        "geometry": "two static interlaced equal-arm triangles; one existing JAX-GW Michelson per triangle",
        "basis": "orthonormal full real spherical harmonics ordered by ell, m=-ell..ell",
        "mode_labels": labels.tolist(),
        "fisher_matrix": np.asarray(fisher).tolist(),
        "trace_summary": {
            "ell": np.asarray(summary.ell).tolist(),
            "mode_count": np.asarray(summary.mode_count).tolist(),
            "fisher_trace": np.asarray(summary.fisher_trace).tolist(),
            "information_per_mode": np.asarray(summary.information_per_mode).tolist(),
            "noise_ell": np.asarray(summary.noise_ell).tolist(),
        },
        "settings": {
            "arm_length_m": args.arm_length_m,
            "frequency_hz": [args.f_min_hz, args.f_max_hz],
            "frequency_samples": args.n_frequency,
            "sky_nodes": [args.n_theta, args.n_phi],
            "l_max": args.l_max,
            "exposure_weights_s": [exposure_s],
            "spectral_shape": {
                "form": "(f/reference_frequency_hz)**spectral_index",
                "reference_frequency_hz": args.reference_frequency_hz,
                "spectral_index": args.spectral_index,
            },
            "channel_noise": {
                "form": "4/L**2 * (position + acceleration/(2*pi*f)**4)",
                "position_noise_m2_hz": args.position_noise_m2_hz,
                "acceleration_noise_m2_s4_hz": args.acceleration_noise_m2_s4_hz,
                "psd_units": "strain^2/Hz",
                "independent_channels": True,
            },
            "units": {
                "frequency": "Hz",
                "exposure": "s",
                "response": "dimensionless strain",
                "fisher": "inverse squared map-amplitude units under the caller's intensity convention",
                "noise_ell": "squared map-amplitude units under the caller's intensity convention",
            },
        },
        "array_file": matrix_path.name,
    }
    json_path = args.output_dir / "static_bbo_cross_pair.json"
    json_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"json": str(json_path), "arrays": str(matrix_path)}))


if __name__ == "__main__":
    main()

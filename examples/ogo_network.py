"""Full covariance of the published frozen OGO channel family.

Produces sky/polarization-averaged deterministic strain sensitivity, not an
SGWB likelihood forecast. Run with JAX_ENABLE_X64=1; see OGO_NETWORK.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
from numpy.polynomial.legendre import leggauss

from jax_gw.detector import link_model, network, ogo, ogo_channels
from jax_gw.detector.response import C_IN_AU_PER_S


def sky_quadrature(order):
    mu, weight = leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    z, az = np.meshgrid(mu, phi, indexing="ij")
    z, az = z.ravel(), az.ravel()
    st = np.sqrt(1 - z * z)
    k = np.stack((st * np.cos(az), st * np.sin(az), z), axis=-1)
    p = np.stack((z * np.cos(az), z * np.sin(az), -st), axis=-1)
    q = np.cross(k, p)
    weights = np.repeat(weight / (4 * order), 2 * order)
    return (k, p, q), weights


def sweep(model, frequencies, order, rtol=1e-10, diagnostics=True):
    basis, weights = sky_quadrature(order)
    pieces = []
    for start in range(0, len(frequencies), 8):
        f = frequencies[start : start + 8]
        g = np.asarray(ogo_channels.s_coefficients(model, f))
        links = np.asarray(link_model.link_response(model, f, basis))
        result = network.analyze_network(g, links, weights, rtol=rtol)
        single = network.analyze_network(g[:, 4:5], links, weights, rtol=rtol)
        y1 = network.analyze_network(
            np.asarray(ogo.y1_coefficients(model, f)), links, weights, rtol=rtol
        )
        values = dict(
            information=result.information,
            s5_information=single.information,
            y1_information=y1.information,
            rank=result.rank,
            channel_covariance=result.channel_covariance,
            channel_signal_gram=result.channel_signal_gram,
            singular_values=result.singular_values,
            cutoff=result.cutoff,
        )
        if diagnostics:
            # Direct nuisance-matrix kernel is an independent spanning-space
            # check, not additional finite-band information at isolated zeros.
            b = np.concatenate(
                (
                    np.asarray(link_model.laser_transfer_matrix(model, f)),
                    np.asarray(
                        link_model.displacement_transfer_matrix(model, f)
                    ).reshape(len(f), 24, 18),
                ),
                axis=-1,
            )
            null = network.noise_whitened_left_nullspace(b, rtol=rtol)
            values["null_rank"] = null.retained_rank
            values["projector_error"] = np.linalg.norm(
                result.projector - null.projector, axis=(1, 2)
            )
            # Nonunitary invertible mixing of all seven written channels.
            mixing = np.eye(7, dtype=complex) + 0.17 * np.roll(np.eye(7), 1, axis=1) * (
                1 + 1j
            )
            mixed = network.analyze_network(mixing[None] @ g, links, weights, rtol=rtol)
            values["basis_relative_error"] = np.abs(
                mixed.information / result.information - 1
            )
            diagonal = np.diagonal(result.channel_covariance, axis1=1, axis2=2).real
            signal_diagonal = np.diagonal(
                result.channel_signal_gram, axis1=1, axis2=2
            ).real
            values["incorrect_independent_channel_information"] = np.sum(
                signal_diagonal / diagonal, axis=1
            )
        pieces.append(values)
    return {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}


def calculate(order=32, refinement_order=48):
    au_m = 149597870700.0
    arm_m = 1414000.0
    model = ogo.ogo_model(float(arm_m / au_m))
    tau = float(model.light_times_s[0])
    x = np.geomspace(0.003, 4.7, 97)
    f = x / tau
    data = sweep(model, f, order)
    fine = sweep(model, f, refinement_order, diagnostics=False)
    convergence = np.abs(fine["information"] / data["information"] - 1)
    # Use the refined calculation for plotted sensitivities.
    hbar, wavelength, power = 1.054571817e-34, 532e-9, 10.0
    c_native = C_IN_AU_PER_S * au_m
    single_link_strain_psd = hbar * c_native * wavelength / (np.pi * power * arm_m**2)
    fractional_frequency_psd = (2 * np.pi * f * tau) ** 2 * single_link_strain_psd
    full_asd = np.sqrt(fractional_frequency_psd / fine["information"])
    s5_asd = np.sqrt(fractional_frequency_psd / fine["s5_information"])
    y1_asd = np.sqrt(fractional_frequency_psd / fine["y1_information"])
    approximation_asd = s5_asd / np.sqrt(12)
    ratio = full_asd / approximation_asd
    # Special frequency rows are diagnostics, excluded from the continuous
    # sensitivity sweep. Their pointwise kernel has extra directions.
    xf = np.array([0.0, 0.001, 0.25, 0.5, 0.500001, 0.75, 1.0, 1.001])
    gf = np.asarray(ogo_channels.s_coefficients(model, xf / tau))
    bf = np.concatenate(
        (
            np.asarray(link_model.laser_transfer_matrix(model, xf / tau)),
            np.asarray(
                link_model.displacement_transfer_matrix(model, xf / tau)
            ).reshape(len(xf), 24, 18),
        ),
        axis=-1,
    )
    threshold_ranks = {}
    for threshold in (1e-8, 1e-10, 1e-12):
        ss = np.linalg.svd(gf, compute_uv=False)
        sn = np.linalg.svd(bf, compute_uv=False)
        threshold_ranks[str(threshold)] = {
            "family_rank": np.sum(ss > ss[:, :1] * threshold, axis=1).tolist(),
            "pointwise_nullity": (
                24 - np.sum(sn > sn[:, :1] * threshold, axis=1)
            ).tolist(),
        }
    summary = {
        "observable": "sky/polarization-averaged deterministic inverse-noise information; ASD=1/sqrt(mean information)",
        "scope": "frozen equal-arm OGO S1..S7, equal independent directed-link shot PSD; full cross-channel covariance",
        "reference": "arXiv:1306.3865v2 Eqs1,8,9,11,14,19 and section IVB S5/sqrt12 approximation",
        "rank_values": np.unique(data["rank"]).tolist(),
        "null_rank_values": np.unique(data["null_rank"]).tolist(),
        "max_projector_difference": float(data["projector_error"].max()),
        "max_basis_information_relative_error": float(
            data["basis_relative_error"].max()
        ),
        "max_sky_refinement_relative_error": float(convergence.max()),
        "sky_orders": [order, refinement_order],
        "sky_points": [2 * order**2, 2 * refinement_order**2],
        "polarization_average": 0.5,
        "sky_weights_sum": 1.0,
        "arm_metres": arm_m,
        "light_time_seconds": tau,
        "native_c_m_per_second": c_native,
        "laser_power_watt": power,
        "laser_wavelength_metres": wavelength,
        "single_link_strain_psd": single_link_strain_psd,
        "shot_conversion": "S_y=(2*pi*f*tau)^2*S_sn; factor fixed by paper Eq9",
        "exact_over_paper_approximation_asd_range": [
            float(ratio.min()),
            float(ratio.max()),
        ],
        "minimum_network_asd": float(full_asd.min()),
        "minimum_frequency_hz": float(f[full_asd.argmin()]),
        "special_f_tau": xf.tolist(),
        "rank_threshold_sweep": threshold_ranks,
        "runtime": {
            "jax": jax.__version__,
            "numpy": np.__version__,
            "device": str(jax.devices()[0]),
        },
        "passed": bool(
            np.all(data["rank"] == 4)
            and np.all(data["null_rank"] == 4)
            and data["projector_error"].max() < 1e-8
            and data["basis_relative_error"].max() < 1e-7
            and convergence.max() < 2e-5
        ),
    }
    arrays = dict(
        frequency_hz=f,
        f_tau=x,
        fractional_frequency_shot_psd=fractional_frequency_psd,
        network_asd=full_asd,
        s5_asd=s5_asd,
        y1_asd=y1_asd,
        paper_approximation_asd=approximation_asd,
        exact_over_approximation=ratio,
        sky_refinement_relative_error=convergence,
        refined_information=fine["information"],
        refined_s5_information=fine["s5_information"],
        refined_y1_information=fine["y1_information"],
        **data,
    )
    return summary, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("ogo-network-output"))
    parser.add_argument("--order", type=int, default=32)
    parser.add_argument("--refinement-order", type=int, default=48)
    args = parser.parse_args()
    summary, arrays = calculate(args.order, args.refinement_order)
    files = [Path(__file__)] + [
        Path(m.__file__) for m in (link_model, network, ogo, ogo_channels)
    ]
    summary["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(args.output_dir / "arrays.npz", **arrays)
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

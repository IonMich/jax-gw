"""Static unequal-arm TDI to a common angular-power posterior.

This bounded example requires ``JAX_ENABLE_X64=1`` at program entry. It uses
representative primitive PSDs and a fixed stationary geometry, not mission
defaults or a moving-detector forecast.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from scipy.special import sph_harm_y

from jax_gw.detector.response import C_IN_AU_PER_S
from jax_gw.detector.static_tdi import (
    static_tdi_noise_covariance,
    static_tdi_response,
)
from jax_gw.pipes.stationary_angular import (
    known_noise_full_channel_fisher,
    prepare_retained_common_power_model,
    uniform_common_power_posterior,
)


def sky_and_real_harmonics(order: int, lmax: int):
    """Gauss-Legendre by uniform-azimuth sky and orthonormal real harmonics."""
    mu, mu_weights = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    theta, phi = np.meshgrid(np.arccos(mu), phi, indexing="ij")
    theta, phi = theta.ravel(), phi.ravel()
    k = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    p = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
    )
    q = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(phi.size)))
    harmonics, labels = [], []
    for ell in range(lmax + 1):
        for m in range(-ell, ell + 1):
            harmonic = sph_harm_y(ell, abs(m), theta, phi)
            real = (
                harmonic.real
                if m == 0
                else np.sqrt(2) * (harmonic.real if m > 0 else harmonic.imag)
            )
            harmonics.append(real)
            labels.append((ell, m))
    weights = np.repeat(mu_weights, 2 * order) * np.pi / order
    return (k, p, q), weights, np.asarray(harmonics), np.asarray(labels)


def calculate(*, fisher_only=False, jax_check=False):
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "Set JAX_ENABLE_X64=1 before program entry for physical PSD units"
        )
    reference_hz = 0.01
    frequencies_hz = np.geomspace(0.003, 0.04, 97)
    exposure_s = 31_557_600.0
    positions_au = (
        np.asarray([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [4.5, 9 * np.sqrt(3) / 2, 0.0]])
        * C_IN_AU_PER_S
    )
    basis, sky_weights, harmonics, labels = sky_and_real_harmonics(12, 4)
    optical_psd = 1.0e-40 * (frequencies_hz / reference_hz) ** 2
    proof_mass_psd = 4.0e-41 * (reference_hz / frequencies_hz) ** 2
    noise = np.asarray(
        static_tdi_noise_covariance(
            positions_au, frequencies_hz, optical_psd, proof_mass_psd
        )
    )

    overlap_blocks = []
    response_blocks = []
    for start in range(0, len(frequencies_hz), 24):
        block_frequencies = frequencies_hz[start : start + 24]
        response = np.asarray(
            static_tdi_response(positions_au, block_frequencies, basis)
        )
        if fisher_only:
            response_blocks.append(response)
        directional = (
            np.einsum("asfp,bsfp->fsab", response, response.conj(), optimize=True) / 2
        )
        overlap_blocks.append(
            np.einsum(
                "ms,s,fsab->fmab",
                harmonics,
                sky_weights,
                directional,
                optimize=True,
            )
        )
    overlap_derivatives = np.concatenate(overlap_blocks)
    spectral_shape = (frequencies_hz / reference_hz) ** -2.3
    fisher, diagnostics = known_noise_full_channel_fisher(
        overlap_derivatives,
        noise,
        frequencies_hz,
        spectral_shape,
        exposure_s,
    )
    if fisher_only:
        result = {
            "frequencies_hz": frequencies_hz,
            "positions_au": positions_au,
            "response_XYZ": np.concatenate(response_blocks, axis=2),
            "noise_covariance": noise,
            "optical_psd": optical_psd,
            "proof_mass_psd": proof_mass_psd,
            "overlap_derivatives": overlap_derivatives,
            "fisher": fisher,
            "labels": labels,
            "diagnostics": diagnostics,
            "sky_basis": np.asarray(basis),
            "sky_weights": sky_weights,
            "real_harmonics": harmonics,
            "spectral_shape": spectral_shape,
            "exposure_s": exposure_s,
        }
        if jax_check:
            from jax_gw.pipes.stationary_angular_jax import (
                known_noise_full_channel_fisher_core,
                prepare_known_noise_full_channel_fisher,
            )

            inputs, _ = prepare_known_noise_full_channel_fisher(
                overlap_derivatives, noise, frequencies_hz, spectral_shape, exposure_s
            )
            compiled = np.asarray(
                jax.jit(known_noise_full_channel_fisher_core)(*inputs)
            )
            error = float(np.max(np.abs(compiled - fisher)) / np.max(np.abs(fisher)))
            if error > 2e-12:
                raise AssertionError(f"JAX versus NumPy Fisher relative error {error}")
            result["fisher_jax"] = compiled
            result["jax_fisher_relative_error"] = error
        return result
    model = prepare_retained_common_power_model(
        fisher, labels, relative_eigencut=1.0e-10, prior_bounds=(0.0, 4.0)
    )

    generating_q = 2.0
    rng = np.random.default_rng(2026091205)
    non_monopole = (labels[:, 0] != 0).astype(float)
    dimensionless_map = (
        rng.normal(size=len(labels)) * np.sqrt(generating_q) * non_monopole
    )
    full_map_noise = rng.normal(size=len(labels))
    map_noise = model.retained_basis.T @ full_map_noise
    whitened_observation = model.map_factor @ dimensionless_map + map_noise
    q_grid = np.linspace(*model.prior_bounds, 4097)
    posterior = uniform_common_power_posterior(
        whitened_observation, model.signal_covariance, q_grid, model.prior_bounds
    )
    return {
        "frequencies_hz": frequencies_hz,
        "positions_au": positions_au,
        "noise_covariance": noise,
        "overlap_derivatives": overlap_derivatives,
        "fisher": fisher,
        "labels": labels,
        "diagnostics": diagnostics,
        "model": model,
        "generating_q": generating_q,
        "dimensionless_map": dimensionless_map,
        "full_map_noise": full_map_noise,
        "map_noise": map_noise,
        "whitened_observation": whitened_observation,
        "posterior": posterior,
        "settings": {
            "arms_seconds": [8.0, 9.0, float(np.sqrt(73))],
            "band_hz": [0.003, 0.04],
            "frequency_count": 97,
            "sky_quadrature": "12 Gauss-Legendre polar by 24 uniform azimuth",
            "lmax": 4,
            "exposure_s": exposure_s,
            "spectral_shape": "(f / 0.01 Hz)^-2.3",
            "optical_psd": "1e-40 (f / 0.01 Hz)^2 Hz^-1",
            "proof_mass_psd": "4e-41 (0.01 Hz / f)^2 Hz^-1",
            "intensity": "one-sided polarization-summed metric PSD per solid angle",
            "readout": "received-minus-local fractional frequency",
            "prior_q": "Uniform(0,4), q = map_scale * common physical power",
            "noise_draw": "standard normal in fixed full harmonic coordinates, projected by U.T",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to outputs/lisa-angular-fisher for --fisher-only, otherwise outputs/lisa-angular-power",
    )
    parser.add_argument(
        "--fisher-only",
        action="store_true",
        help="Save deterministic response, shared noise and full Fisher; skip map/posterior draws",
    )
    parser.add_argument(
        "--jax-check",
        action="store_true",
        help="With --fisher-only, compare the opt-in JIT JAX contraction to NumPy",
    )
    args = parser.parse_args()
    if args.jax_check and not args.fisher_only:
        parser.error("--jax-check requires --fisher-only")
    if args.output_dir is None:
        args.output_dir = Path(
            "outputs/lisa-angular-fisher"
            if args.fisher_only
            else "outputs/lisa-angular-power"
        )
    if args.fisher_only:
        existing = [
            args.output_dir / name
            for name in ("summary.json", "arrays.npz")
            if (args.output_dir / name).exists()
        ]
        if existing:
            parser.error(
                "Fisher-only output already exists; choose a fresh --output-dir. "
                + ", ".join(str(path) for path in existing)
            )
    result = calculate(fisher_only=args.fisher_only, jax_check=args.jax_check)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.fisher_only:
        import importlib
        import importlib.metadata
        import sys

        names = ["jax_gw.detector.static_tdi", "jax_gw.pipes.stationary_angular"]
        if args.jax_check:
            names.append("jax_gw.pipes.stationary_angular_jax")
        origins = {
            name: str(Path(importlib.import_module(name).__file__).resolve())
            for name in names
        }
        diagnostics = result["diagnostics"]
        arrays = {
            key: value
            for key, value in result.items()
            if key not in {"diagnostics", "jax_fisher_relative_error"}
        }
        arrays.update(
            condition_numbers=diagnostics.condition_numbers,
            solve_residuals=diagnostics.solve_residuals,
        )
        summary = {
            "status": "PASS",
            "scope": "Existing static unequal-arm fixture; known shared XYZ noise; deterministic full angular Fisher only",
            "not_a_claim": "No moving detector, mission defaults, event likelihood, posterior draw or sensitivity calibration",
            "response_axes": ["XYZ", "sky", "frequency", "plus_cross"],
            "response_shape": list(result["response_XYZ"].shape),
            "response_units": "received-minus-local fractional frequency per unit TT metric amplitude",
            "noise_axes": ["frequency", "XYZ", "XYZ"],
            "noise_units": "one-sided fractional-frequency PSD, Hz^-1; shared proof-mass identities retained",
            "fisher_axes": ["real_harmonic_mode", "real_harmonic_mode"],
            "fisher_shape": list(result["fisher"].shape),
            "fisher_units": "inverse squared map-amplitude units; one-sided polarization-summed metric PSD per solid angle",
            "frequency_count": len(result["frequencies_hz"]),
            "band_hz": [
                float(result["frequencies_hz"][0]),
                float(result["frequencies_hz"][-1]),
            ],
            "sky_quadrature": "12 Gauss-Legendre polar by 24 uniform azimuth; lmax=4",
            "exposure_s": result["exposure_s"],
            "primitive_psds": "optical=1e-40*(f/0.01)^2, proof_mass=4e-41*(0.01/f)^2 Hz^-1; representative inputs",
            "spectral_shape": "(f/0.01 Hz)^-2.3",
            "channel_condition_max": float(np.max(diagnostics.condition_numbers)),
            "channel_solve_residual_max": float(np.max(diagnostics.solve_residuals)),
            "fisher_trace": float(np.trace(result["fisher"])),
            "jax_check_requested": args.jax_check,
            "jax_fisher_relative_error": result.get("jax_fisher_relative_error"),
            "module_origins": origins,
            "python": sys.version,
            "environment_prefix": sys.prefix,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ["jax-gw", "jax", "jaxlib", "numpy", "scipy"]
            },
            "backend": jax.default_backend(),
        }
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        np.savez_compressed(args.output_dir / "arrays.npz", **arrays)
        print(json.dumps(summary, indent=2))
        return
    diagnostics, model, posterior = (
        result["diagnostics"],
        result["model"],
        result["posterior"],
    )
    summary = {
        "scope": "static unequal-arm native TDI, known noise, full XYZ autos and crosses",
        "settings": result["settings"],
        "map_scale": model.map_scale,
        "retained_map_directions": len(model.retained_eigenvalues),
        "total_real_harmonics": len(result["labels"]),
        "relative_eigencut": model.relative_eigencut,
        "channel_condition_min": float(np.min(diagnostics.condition_numbers)),
        "channel_condition_max": float(np.max(diagnostics.condition_numbers)),
        "channel_solve_residual_max": float(np.max(diagnostics.solve_residuals)),
        "generating_q": result["generating_q"],
        "posterior_q05_q50_q95": posterior.quantiles_05_50_95.tolist(),
        "posterior_mean_q": posterior.mean,
        "observation_scope": "one reproducible illustrative draw with a portable fixed-coordinate noise convention; no calibration or coverage claim",
        "fisher_trace": float(np.trace(result["fisher"])),
        "fisher_units": "inverse squared map-amplitude units under the declared intensity convention",
        "computation_status": "completed",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "arrays.npz",
        frequencies_hz=result["frequencies_hz"],
        positions_au=result["positions_au"],
        noise_covariance=result["noise_covariance"],
        overlap_derivatives=result["overlap_derivatives"],
        fisher=result["fisher"],
        mode_labels=result["labels"],
        condition_numbers=diagnostics.condition_numbers,
        solve_residuals=diagnostics.solve_residuals,
        map_scale=model.map_scale,
        retained_basis=model.retained_basis,
        retained_eigenvalues=model.retained_eigenvalues,
        signal_covariance=model.signal_covariance,
        generating_q=result["generating_q"],
        dimensionless_map=result["dimensionless_map"],
        full_map_noise=result["full_map_noise"],
        map_noise=result["map_noise"],
        whitened_observation=result["whitened_observation"],
        posterior_q=posterior.q,
        posterior_density=posterior.density,
        posterior_cdf=posterior.cdf,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Reproduce frozen OGO Y1 with shared noise and native finite-arm response.

Run with JAX_ENABLE_X64=1. The shot-noise input is illustrative white timing
noise, not an optical-budget or full-network mission forecast. See OGO_Y1.md.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import jax
import numpy as np

from jax_gw.detector import link_model, ogo
from jax_gw.detector.response import C_IN_AU_PER_S


def calculate():
    au_m = 149597870700.0
    arm_m = 1414000.0
    positions = np.asarray(ogo.ogo_positions(arm_m / au_m))
    model = link_model.prepare_static_links(positions, ogo.OGO_LINKS)
    tau = arm_m / au_m / C_IN_AU_PER_S
    f = np.geomspace(1e-3, 3.0, 121) / tau
    k = np.array([[0.3, -0.4, np.sqrt(0.75)]])
    p = np.cross(np.array([[0.0, 0.0, 1.0]]), k)
    p /= np.linalg.norm(p, axis=1)[:, None]
    q = np.cross(k, p)
    basis = k, p, q
    g = np.asarray(ogo.y1_coefficients(model, f))
    lasers = np.asarray(link_model.laser_transfer_matrix(model, f))
    motion = np.asarray(link_model.displacement_transfer_matrix(model, f)).reshape(
        len(f), 24, 18
    )
    laser_residual = g @ lasers
    motion_residual = g @ motion
    wrong = g.copy()
    # s_AC is delayed in Eq.5a. Remove that delay without changing any source.
    ac = list(ogo.OGO_LINKS).index((2, 0))
    wrong[:, 0, ac] = 1.0
    wrong_laser = wrong @ lasers
    wrong_motion = wrong @ motion
    response = np.asarray(ogo.y1_response(model, f, basis))
    timing = response / (-2j * np.pi * f[None, None, :, None])
    # An explicitly supplied white timing PSD, consistently differentiated.
    timing_psd = 1e-44
    link_y_psd = (2 * np.pi * f) ** 2 * timing_psd
    covariance = np.asarray(
        ogo.y1_noise_covariance(model, f, shot_covariance=link_y_psd)
    )
    power = covariance[:, 0, 0].real
    amplitude = np.linalg.norm(response[0, 0], axis=-1)
    timing_amplitude = np.linalg.norm(timing[0, 0], axis=-1)
    slope_y = np.polyfit(np.log(f[:8]), np.log(amplitude[:8]), 1)[0]
    slope_t = np.polyfit(np.log(f[:8]), np.log(timing_amplitude[:8]), 1)[0]
    noise_error = np.max(np.abs(power / (16 * link_y_psd) - 1))
    passed = (
        np.max(np.abs(laser_residual)) < 1e-13
        and np.max(np.abs(motion_residual)) < 1e-13
        and np.max(np.abs(wrong_laser)) > 0.1
        and np.max(np.abs(wrong_motion)) > 0.1
        and amplitude.max() > 0.01
        and abs(slope_y - 3) < 0.001
        and abs(slope_t - 2) < 0.001
        and noise_error < 1e-13
    )
    summary = {
        "scope": "Frozen equal-arm published Y1; one direction; illustrative white timing shot noise",
        "source": "Wang et al., arXiv:1306.3865v2, Eqs. 1, 5a, 14",
        "arm_metres": arm_m,
        "arm_light_seconds": tau,
        "au_metres": au_m,
        "native_c_au_per_second": C_IN_AU_PER_S,
        "node_labels": list(ogo.NODES),
        "positions_au": positions.tolist(),
        "links_receiver_emitter": np.asarray(ogo.OGO_LINKS).tolist(),
        "propagation_and_polarization_basis": np.asarray(basis).tolist(),
        "readout": "received-minus-local fractional frequency; exp(+2pi*i*f*t)",
        "response_axes": ["channel", "sky", "frequency", "plus_cross"],
        "primitive_timing_psd_s2_per_hz": timing_psd,
        "max_laser_transfer_residual": float(np.max(np.abs(laser_residual))),
        "max_velocity_over_c_transfer_residual": float(np.max(np.abs(motion_residual))),
        "wrong_delay_laser_transfer": float(np.max(np.abs(wrong_laser))),
        "wrong_delay_velocity_transfer": float(np.max(np.abs(wrong_motion))),
        "max_polarization_norm_response": float(amplitude.max()),
        "shot_psd_relative_error_against_16_links": float(noise_error),
        "low_frequency_fractional_frequency_amplitude_slope": float(slope_y),
        "low_frequency_timing_amplitude_slope": float(slope_t),
        "low_frequency_fit_f_tau_range": [float(f[0] * tau), float(f[7] * tau)],
        "runtime": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "numpy": np.__version__,
            "device": str(jax.devices()[0]),
        },
        "passed": bool(passed),
    }
    return summary, dict(
        frequency_hz=f,
        positions_au=positions,
        response_Y1=response,
        timing_response_Y1=timing,
        shot_noise_Y1=power,
        primitive_fractional_frequency_psd=link_y_psd,
        laser_transfer=laser_residual,
        motion_transfer=motion_residual,
        wrong_delay_laser_transfer=wrong_laser,
        wrong_delay_motion_transfer=wrong_motion,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("ogo-y1-output"))
    args = parser.parse_args()
    summary, arrays = calculate()
    source_files = [Path(__file__)] + [Path(m.__file__) for m in (link_model, ogo)]
    summary["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(args.output_dir / "arrays.npz", **arrays)
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

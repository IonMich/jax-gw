"""Demonstrate frozen unequal-arm TDI with actual JAX-GW photon paths.

Run with JAX_ENABLE_X64=1; this example does not change global JAX configuration.
Spectra here are unit/illustrative inputs, not a LISA noise or sensitivity model.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from jax_gw.detector.response import C_IN_AU_PER_S
from jax_gw.detector.static_tdi import (
    AET_MATRIX,
    LINKS,
    MICHELSON_PATHS,
    static_link_laser_matrix,
    static_tdi_matrix,
    static_tdi_noise_covariance,
    static_tdi_response,
)


def calculate():
    f = np.geomspace(1e-5, 0.1, 65)
    r = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [4.5, 9 * np.sqrt(3) / 2, 0.0]])
    positions = np.array([1.0, 0.1, -0.2]) + r * C_IN_AU_PER_S
    k = np.array([[0.3, -0.4, np.sqrt(0.75)]])
    p = np.cross([[0.0, 0.0, 1.0]], k)
    p /= np.linalg.norm(p, axis=1)[:, None]
    q = np.cross(k, p)
    xyz = np.asarray(static_tdi_response(positions, f, (k, p, q)))
    m = np.asarray(static_tdi_matrix(positions, f))
    laser = np.asarray(static_link_laser_matrix(positions, f))
    residual = m @ laser
    # Deliberately remove one outer delay factor: dominant laser cancellation fails.
    wrong = m.copy()
    wrong[:, 0, 0] = 1.0
    wrong_residual = wrong @ laser
    so = np.full_like(f, 1e-40)
    sp = np.full_like(f, 2e-40)
    covariance = np.asarray(static_tdi_noise_covariance(positions, f, so, sp))
    orthogonal = np.asarray(AET_MATRIX)
    aet_covariance = orthogonal @ covariance @ orthogonal.T
    offdiag = aet_covariance.copy()
    for i in range(3):
        offdiag[:, i, i] = 0
    ratio = np.max(np.abs(offdiag)) / np.max(np.abs(aet_covariance))
    summary = {
        "scope": "Frozen reciprocal first-generation X/Y/Z; no mission forecast",
        "readout": "Received-minus-local fractional frequency per unit TT metric amplitude",
        "response_axes": ["XYZ", "sky", "frequency", "plus_cross"],
        "noise_axes": ["frequency", "XYZ", "XYZ"],
        "noise_units": "one-sided fractional-frequency PSD, Hz^-1",
        "primitive_psds": {
            "optical": 1e-40,
            "proof_mass": 2e-40,
            "units": "Hz^-1; illustrative flat inputs",
        },
        "positions_au": positions.tolist(),
        "link_order_receiver_emitter": LINKS,
        "lookback_paths": MICHELSON_PATHS,
        "native_c_au_per_s": C_IN_AU_PER_S,
        "max_laser_transfer": float(np.max(np.abs(residual))),
        "wrong_outer_delay_max_laser_transfer": float(np.max(np.abs(wrong_residual))),
        "max_GW_X_response": float(np.max(np.abs(xyz[0]))),
        "unequal_AET_max_offdiag_over_max_covariance": float(ratio),
        "passed": bool(
            np.max(np.abs(residual)) < 1e-13
            and np.max(np.abs(wrong_residual)) > 0.1
            and np.max(np.abs(xyz[0])) > 0.1
            and ratio > 0.01
        ),
    }
    return summary, dict(
        frequency_hz=f,
        positions_au=positions,
        response_XYZ=xyz,
        noise_XYZ=covariance,
        noise_AET=aet_covariance,
        laser_transfer=residual,
        wrong_delay_laser_transfer=wrong_residual,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("static-tdi-output"))
    args = parser.parse_args()
    summary, arrays = calculate()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "static_tdi.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    np.savez(args.output_dir / "static_tdi.npz", **arrays)
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

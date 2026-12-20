"""Run independent scientific response checks against an explicit jax_gw checkout.

Usage: uv run run_reference.py --source-root /path/to/jax-gw
The source checkout is imported, never edited. Results include negative controls
that measure misleading/unsupported uses; these are not labeled passing physics.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

sys.dont_write_bytecode = True
from reference import (  # noqa: E402
    dc_path,
    michelson_dc,
    ray_integral,
    round_trip_tensor,
    sky_basis,
)


def run(source_root, result_file):
    source_paths = [
        source_root / "src/jax_gw/detector/response.py",
        source_root / "src/jax_gw/detector/orbits.py",
    ]
    initial_hashes = {
        str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_paths
    }
    initial_revision = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    initial_git_status = subprocess.check_output(
        ["git", "-C", str(source_root), "status", "--porcelain"], text=True
    ).strip()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, str(source_root / "src"))
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax_gw.detector import response as core
    from jax_gw.detector.orbits import flatten_pairs, get_arm_lengths, get_separations

    c = float(core.C_IN_AU_PER_S)
    records, diagnostics = [], []

    def compare(name, actual, expected, atol=2e-12, rtol=2e-12, units="s", detail=""):
        actual, expected = np.asarray(actual), np.asarray(expected)
        actual, expected = np.broadcast_arrays(actual, expected)
        error = np.abs(actual - expected)
        finite = np.isfinite(actual).all() and np.isfinite(expected).all()
        scale = max(float(np.max(np.abs(expected))), np.finfo(float).tiny)
        rec = dict(
            name=name,
            status="pass"
            if finite and np.all(error <= atol + rtol * np.abs(expected))
            else "fail",
            values=int(actual.size),
            max_abs_error=float(np.max(error)),
            units=units,
            max_error_over_reference_peak=float(np.max(error) / scale),
            atol=atol,
            rtol=rtol,
            detail=detail,
        )
        records.append(rec)
        print(
            f"{rec['status'].upper():4} {name}: max error {rec['max_abs_error']:.3e} {units}",
            flush=True,
        )
        return rec

    def actual_paths(nodes, chronological_paths, frequencies, basis, raw=False):
        # Only the adapter uses production geometry/indexing; oracle never does.
        orbits = jnp.asarray(np.transpose(np.asarray(nodes) * c, (1, 2, 0)))
        response, _ = core.response_pipe(
            orbits, jnp.asarray(frequencies), tuple(jnp.asarray(x) for x in basis)
        )
        arm_lengths = get_arm_lengths(flatten_pairs(get_separations(orbits)))
        paths = np.asarray(chronological_paths)
        if not raw:
            paths = paths[:, ::-1].copy()
        path_response, cumulative = core.get_path_response(
            jnp.asarray(paths), jnp.asarray(frequencies), arm_lengths, response
        )
        # Core path axes: (path, epoch, sky, frequency, polarization).
        # Oracle/report axes: (path, epoch, frequency, sky, polarization).
        return np.swapaxes(np.asarray(path_response), 2, 3), np.asarray(cumulative)

    def oracle_paths(nodes, paths, frequencies, basis, order=64):
        return np.stack(
            [
                ray_integral(nodes, list(path), frequencies, basis, order)
                for path in paths
            ]
        )

    theta = np.array([0, 0.17, 0.58, 1.03, np.pi / 2, 2.12, 2.83, np.pi])
    phi = np.array([0.13, 1.1, 2.7, 0.41, 3.24, 5.61, 1.92, 4.17])
    basis = sky_basis(theta, phi)
    frequencies = np.array(
        [-1.25, -0.23, -0.01, 0.0, 1e-10, 1e-5, 0.017, 0.15, 0.73, 1.25]
    )
    base = np.array(
        [[0.0, 0.0, 0.0], [0.8, 0.3, -0.2], [-0.4, 1.1, 0.35], [0.55, -0.7, 0.9]]
    )
    rotation = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    nodes = np.stack(
        (base + [2.4, -1.8, 0.7], 1.2 * base @ rotation.T + [-1.2, 0.8, 1.4])
    )

    # Every directed link checks receiver indexing and multiple time/sky/f axes.
    directed = [[a, b] for a in range(4) for b in range(4) if a != b]
    one_way, cumulative = actual_paths(nodes, directed, frequencies, basis)
    one_way_ref = oracle_paths(nodes, directed, frequencies, basis)
    compare("all_directed_one_way_links_vs_null_ray", one_way, one_way_ref)
    compare(
        "one_way_dc_length_weighted_tensor",
        one_way[:, :, 3],
        np.stack([dc_path(nodes, p, basis) for p in directed]),
    )
    # Direct contraction with zero input verifies a zero perturbation stays zero.
    compare(
        "zero_metric_perturbation",
        np.sum(one_way * np.zeros_like(one_way), axis=-1),
        0.0,
        atol=0.0,
        rtol=0.0,
        detail="Linearity sanity check only; no physical information beyond a finite linear response.",
    )

    paths = [[0, 1, 2, 3], [1, 3, 0, 2], [0, 1, 2, 0], [0, 2, 1, 0]]
    actual, _ = actual_paths(nodes, paths, frequencies, basis)
    reference = oracle_paths(nodes, paths, frequencies, basis)
    compare("nonpalindromic_paths_with_explicit_reversal", actual, reference)
    compare(
        "null_ray_quadrature_64_vs_128",
        reference,
        oracle_paths(nodes, paths, frequencies, basis, order=128),
    )
    raw, _ = actual_paths(nodes, paths, frequencies, basis, raw=True)
    reversed_reference = oracle_paths(
        nodes, [p[::-1] for p in paths], frequencies, basis
    )
    compare("raw_node_order_is_reception_to_emission", raw, reversed_reference)
    diagnostics.append(
        dict(
            name="raw_forward_order_counterexample",
            status="confirmed_contract_mismatch",
            max_abs_difference_s=float(np.max(np.abs(raw - reference))),
            relative_to_forward_peak=float(
                np.max(np.abs(raw - reference)) / np.max(np.abs(reference))
            ),
            paths=paths,
            detail="Passing chronological paths directly computes the physically reversed paths. Helper start/end wording is misleading; keep lookback ordering explicit.",
        )
    )

    # A straight link must equal the same physical ray split at an intermediate node.
    split_nodes = np.array([[[0.3, -0.2, 0.8], [1.9, 0.1, -0.4], [0.0, 0.0, 0.0]]])
    split_nodes[0, 2] = 0.37 * split_nodes[0, 0] + 0.63 * split_nodes[0, 1]
    direct, _ = actual_paths(split_nodes, [[0, 1]], frequencies, basis)
    split, _ = actual_paths(split_nodes, [[0, 2, 1]], frequencies, basis)
    compare("straight_link_subdivision_invariance", split, direct)

    # Spatial translation must alter only the plane-wave reference phase.
    translation = np.array([0.41, -0.27, 1.09])
    shifted, _ = actual_paths(nodes + translation, paths, frequencies, basis)
    translation_phase = np.exp(
        -2j * np.pi * frequencies[:, None] * (basis[0] @ translation)[None]
    )
    compare(
        "common_translation_phase",
        shifted,
        actual * translation_phase[None, None, :, :, None],
    )
    conjugate, _ = actual_paths(nodes, paths, -frequencies, basis)
    compare("negative_frequency_reality", conjugate, actual.conj())

    # Rotate geometry, propagation vector, and polarization tensors together.
    rotated_basis = tuple(x @ rotation.T for x in basis)
    rotated, _ = actual_paths(nodes @ rotation.T, paths, frequencies, rotated_basis)
    compare("rigid_rotation_covariance", rotated, actual)
    psi = 0.381
    k, p, q = basis
    turned_basis = (
        k,
        np.cos(psi) * p + np.sin(psi) * q,
        -np.sin(psi) * p + np.cos(psi) * q,
    )
    turned, _ = actual_paths(nodes, paths, frequencies, turned_basis)
    turn = np.array(
        [[np.cos(2 * psi), np.sin(2 * psi)], [-np.sin(2 * psi), np.cos(2 * psi)]]
    )
    compare(
        "spin_two_polarization_basis_rotation",
        turned,
        np.einsum("...p,ap->...a", actual, turn),
    )
    compare(
        "unpolarized_power_basis_invariance",
        np.sum(np.abs(turned) ** 2, axis=-1),
        np.sum(np.abs(actual) ** 2, axis=-1),
        units="s²",
    )

    # Collinear incidence makes the tensor projection zero, even though the
    # transfer function's removable singularity has a nonzero finite limit.
    align_nodes = np.array([[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]]])
    align_basis = (
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    )
    align_response, _ = actual_paths(align_nodes, [[0, 1]], frequencies, align_basis)
    compare(
        "parallel_and_antiparallel_tensor_null", align_response, 0.0, atol=0.0, rtol=0.0
    )
    eps = np.array([1e-9, 1e-7, 1e-4, 0.01])
    near_basis = (
        np.stack((np.cos(eps), np.sin(eps), np.zeros_like(eps)), axis=-1),
        np.stack((-np.sin(eps), np.cos(eps), np.zeros_like(eps)), axis=-1),
        np.tile([0.0, 0.0, 1.0], (len(eps), 1)),
    )
    near, _ = actual_paths(align_nodes, [[0, 1]], frequencies, near_basis)
    compare(
        "near_collinear_finite_response",
        near,
        oracle_paths(align_nodes, [[0, 1]], frequencies, near_basis),
        atol=2e-18,
    )

    # Full-frequency roundtrip and Michelson, independently published formula.
    mic_nodes = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    mic_paths = [[0, 1, 0], [0, 2, 0]]
    rt, rt_lengths = actual_paths(mic_nodes, mic_paths, frequencies, basis)
    rt_formula = np.stack(
        [round_trip_tensor(mic_nodes[0, end], frequencies, basis) for end in (1, 2)]
    )[:, None]
    compare("roundtrip_vs_published_eq_5_27", rt, rt_formula)
    strain = np.asarray(
        core.get_differential_strain_response(
            jnp.asarray(rt), 0, 1, jnp.asarray(rt_lengths)
        )
    )
    compare(
        "michelson_finite_frequency_standard_normalization",
        strain,
        (rt_formula[0] - rt_formula[1]) / 2,
        units="strain/strain",
    )
    compare(
        "michelson_dc_detector_tensor",
        strain[:, 3],
        michelson_dc([1, 0, 0], [0, 1, 0], basis),
        units="strain/strain",
    )
    analytic_angles = np.stack(
        (
            0.5 * (1 + np.cos(theta) ** 2) * np.cos(2 * phi),
            -np.cos(theta) * np.sin(2 * phi),
        ),
        axis=-1,
    )
    compare(
        "michelson_dc_standard_plus_cross_angles",
        strain[:, 3],
        analytic_angles,
        units="strain/strain",
    )
    pairwise = np.asarray(
        core.get_pairwise_differential_strain_response(
            jnp.asarray(rt), jnp.asarray(rt_lengths)
        )
    )
    compare(
        "pairwise_strain_matches_two_path_strain",
        pairwise[0],
        strain,
        units="strain/strain",
    )
    duplicate, duplicate_lengths = actual_paths(
        mic_nodes, [mic_paths[0], mic_paths[0]], frequencies, basis
    )
    zero = core.get_differential_strain_response(
        jnp.asarray(duplicate), 0, 1, jnp.asarray(duplicate_lengths)
    )
    compare(
        "identical_path_differential_null",
        zero,
        0.0,
        atol=0.0,
        rtol=0.0,
        units="strain/strain",
    )
    swapped = core.get_differential_strain_response(
        jnp.asarray(rt), 1, 0, jnp.asarray(rt_lengths)
    )
    compare(
        "arm_exchange_changes_sign",
        swapped,
        -strain,
        atol=0.0,
        rtol=0.0,
        units="strain/strain",
    )

    # Normal incidence: F+=exp(-2πifτ)sinc(2fτ), Fcross=0.
    normal_basis = (
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0]]),
    )
    special_f = np.array([0.0, 1e-12, 0.01, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0])
    normal, normal_lengths = actual_paths(mic_nodes, mic_paths, special_f, normal_basis)
    normal_strain = np.asarray(
        core.get_differential_strain_response(
            jnp.asarray(normal), 0, 1, jnp.asarray(normal_lengths)
        )
    )
    normal_expected = np.stack(
        (
            np.exp(-2j * np.pi * special_f) * np.sinc(2 * special_f),
            np.zeros(len(special_f)),
        ),
        axis=-1,
    )[None, :, None]
    compare(
        "normal_incidence_roundtrip_nulls_and_phase",
        normal_strain,
        normal_expected,
        units="strain/strain",
    )
    norm_link, _ = actual_paths(mic_nodes, [[0, 1]], special_f, normal_basis)
    norm_link_expected = np.stack(
        (
            0.5 * np.exp(-1j * np.pi * special_f) * np.sinc(special_f),
            np.zeros(len(special_f)),
        ),
        axis=-1,
    )[None, None, :, None]
    compare("normal_incidence_one_way_nulls_and_phase", norm_link, norm_link_expected)

    # Minimal ordering counterexample with an analytic value: a two-leg right
    # angle, one light-second per leg, normal incidence, f=1/4 Hz. The plus
    # response is -2/π s chronologically, +2/π s for the reversed physical ray.
    bend_nodes = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]])
    bend_forward, _ = actual_paths(
        bend_nodes, [[0, 1, 2]], np.array([0.25]), normal_basis
    )
    bend_raw, _ = actual_paths(
        bend_nodes, [[0, 1, 2]], np.array([0.25]), normal_basis, raw=True
    )
    compare(
        "minimal_path_order_analytic_counterexample",
        [bend_forward.flat[0], bend_raw.flat[0]],
        [-2 / np.pi, 2 / np.pi],
    )
    diagnostics.append(
        dict(
            name="minimal_forward_path_order_example",
            status="confirmed_contract_mismatch",
            nodes_light_seconds=bend_nodes[0].tolist(),
            chronological_path=[0, 1, 2],
            code_lookback_path=[2, 1, 0],
            frequency_hz=0.25,
            expected_plus_response_s=-2 / np.pi,
            raw_forward_plus_response_s=float(bend_raw.real.flat[0]),
            detail="At DC this path's plus response is zero in both orders, so a DC-only test would miss the discrepancy.",
        )
    )

    small_f = np.array([1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    small_rt, small_lengths = actual_paths(mic_nodes, mic_paths, small_f, basis)
    small_strain = np.asarray(
        core.get_differential_strain_response(
            jnp.asarray(small_rt), 0, 1, jnp.asarray(small_lengths)
        )
    )
    small_errors = np.max(
        np.abs(small_strain - michelson_dc([1, 0, 0], [0, 1, 0], basis)), axis=(0, 2, 3)
    )
    diagnostics.append(
        dict(
            name="michelson_small_frequency_convergence",
            status="measured",
            f_times_L_over_c=small_f.tolist(),
            max_abs_errors=small_errors.tolist(),
            log_log_slope=float(
                np.polyfit(np.log(small_f), np.log(small_errors), 1)[0]
            ),
            detail="Complex response approaches DC at first order; finite propagation phase is physical.",
        )
    )
    compare(
        "michelson_low_frequency_bound",
        small_strain[:, -1],
        michelson_dc([1, 0, 0], [0, 1, 0], basis),
        atol=1e-5,
        rtol=0.0,
        units="strain/strain",
    )

    # A second detector geometry: static equal-arm 60-degree triangle.
    tri_nodes = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, np.sqrt(3) / 2, 0.0]]]
    )
    tri_rt, tri_lengths = actual_paths(tri_nodes, mic_paths, frequencies, basis)
    tri_strain = np.asarray(
        core.get_differential_strain_response(
            jnp.asarray(tri_rt), 0, 1, jnp.asarray(tri_lengths)
        )
    )
    compare(
        "sixty_degree_michelson_dc",
        tri_strain[:, 3],
        michelson_dc(tri_nodes[0, 1], tri_nodes[0, 2], basis),
        units="strain/strain",
    )
    compare(
        "sixty_degree_michelson_full_band_ray_integral",
        tri_strain,
        (
            ray_integral(tri_nodes, mic_paths[0], frequencies, basis)
            - ray_integral(tri_nodes, mic_paths[1], frequencies, basis)
        )
        / 2,
        units="strain/strain",
    )
    # Standard sky/polarization mean = (2/5) sin²(opening angle).
    mu, mu_weight = np.polynomial.legendre.leggauss(12)
    azimuth = np.arange(24) * 2 * np.pi / 24
    average_basis = sky_basis(np.arccos(np.repeat(mu, 24)), np.tile(azimuth, 12))
    sky_weight = np.repeat(mu_weight, 24) / (2 * 24)
    for label, geo, expected in (
        ("right_angle", mic_nodes, 2 / 5),
        ("sixty_degree", tri_nodes, 3 / 10),
    ):
        response, lengths = actual_paths(geo, mic_paths, np.array([0.0]), average_basis)
        value = np.asarray(
            core.get_differential_strain_response(
                jnp.asarray(response), 0, 1, jnp.asarray(lengths)
            )
        )[0, 0]
        average = np.sum(sky_weight * np.sum(np.abs(value) ** 2, axis=-1))
        compare(
            f"{label}_sky_mean_unpolarized_power",
            average,
            expected,
            units="strain²/strain²",
        )

    # Frozen unequal-arm first-generation Michelson TDI path identity. These
    # are physical chronological arms AB and BA, with A=0->1->0, B=0->2->0.
    unequal = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.7, 1.1, 0.0]]])
    tdi_paths = [[0, 1, 0, 2, 0], [0, 2, 0, 1, 0]]
    tdi, tdi_lengths = actual_paths(unequal, tdi_paths, frequencies, basis)
    compare(
        "static_unequal_arm_tdi_paths_vs_ray_integral",
        tdi,
        oracle_paths(unequal, tdi_paths, frequencies, basis),
    )
    short, _ = actual_paths(unequal, mic_paths, frequencies, basis)
    tau_a, tau_b = 2 * np.linalg.norm(unequal[0, 1]), 2 * np.linalg.norm(unequal[0, 2])
    d_a, d_b = (
        np.exp(-2j * np.pi * frequencies * tau_a),
        np.exp(-2j * np.pi * frequencies * tau_b),
    )
    tdi_expected = (d_b - 1)[None, :, None, None] * short[0] - (d_a - 1)[
        None, :, None, None
    ] * short[1]
    compare(
        "static_tdi_AB_minus_BA_delay_identity",
        tdi[0] - tdi[1],
        tdi_expected,
        detail="Timing response only; no claim to full laser-noise or moving-arm TDI validation.",
    )
    equal_tdi, equal_lengths = actual_paths(tri_nodes, tdi_paths, frequencies, basis)
    equal_tdi_strain = np.asarray(
        core.get_differential_strain_response(
            jnp.asarray(equal_tdi), 0, 1, jnp.asarray(equal_lengths)
        )
    )
    compare(
        "equal_arm_tdi_strain_vs_michelson_factor",
        equal_tdi_strain,
        0.5 * (np.exp(-4j * np.pi * frequencies) - 1)[None, :, None, None] * tri_strain,
        units="strain/strain",
    )

    # Record unsupported unequal-path normalization without judging a new convention.
    unequal_short, unequal_lengths = actual_paths(
        unequal, mic_paths, frequencies, basis
    )
    out = np.asarray(
        core.get_differential_strain_response(
            jnp.asarray(unequal_short), 0, 1, jnp.asarray(unequal_lengths)
        )
    )
    diagnostics.append(
        dict(
            name="unequal_path_lengths_are_silently_averaged",
            status="missing_contract_guard",
            total_path_times_s=[tau_a, tau_b],
            finite=bool(np.isfinite(out).all()),
            detail="Docstring assumes equal cumulative lengths but implementation divides by their mean without validation. This alone is not a standard unequal-arm strain calibration.",
        )
    )
    exact_c = 299792458 / 149597870700
    diagnostics.append(
        dict(
            name="speed_of_light_constant",
            status="rounding_measured",
            code_au_per_s=c,
            exact_SI_au_per_s=exact_c,
            relative_error=(c - exact_c) / exact_c,
            detail="All propagation tests use light-second inputs converted with the code constant to isolate response equations from this unit rounding.",
        )
    )

    final_hashes = {
        str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_paths
    }
    result = dict(
        run_utc=datetime.now(timezone.utc).isoformat(),
        source_root=str(source_root),
        revision=initial_revision,
        git_status_before_run=initial_git_status,
        source_stable_during_run=initial_hashes == final_hashes,
        source_files=initial_hashes,
        python=platform.python_version(),
        platform=platform.platform(),
        versions={
            p: importlib.metadata.version(p)
            for p in ("jax", "jaxlib", "numpy", "scipy")
        },
        devices=[str(d) for d in jax.devices()],
        x64=bool(jax.config.jax_enable_x64),
        tests=records,
        diagnostics=diagnostics,
        summary=dict(
            passed=sum(r["status"] == "pass" for r in records),
            failed=sum(r["status"] == "fail" for r in records),
        ),
        scope="First-order plane-wave timing/strain response for frozen nodes; no moving endpoint solution, laser noise simulation, instrument calibration, cosmology, inference, or GPU performance claim.",
    )
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--result-file",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "work/verification/physics-results.json",
    )
    arguments = parser.parse_args()
    result = run(arguments.source_root.resolve(), arguments.result_file.resolve())
    raise SystemExit(
        bool(result["summary"]["failed"]) or not result["source_stable_during_run"]
    )

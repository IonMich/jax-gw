"""Small negative controls for unsupported path inputs; never modifies core code."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np


def run(source_root, result_file):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, str(source_root / "src"))
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax_gw.detector import response as r
    from jax_gw.detector.orbits import flatten_pairs, get_arm_lengths, get_separations

    try:
        from jax_gw.detector.validation import validate_detector_inputs
    except ImportError:
        validate_detector_inputs = None

    basis = tuple(
        jnp.array([v]) for v in ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    )
    f = jnp.array([0.0])
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    cases = []

    def probe(name, geometry, paths, pairwise=False):
        record = dict(
            name=name, nodes_light_seconds=geometry.tolist(), raw_lookback_paths=paths
        )
        if validate_detector_inputs is not None:
            try:
                validate_detector_inputs(
                    geometry[..., None] * r.C_IN_AU_PER_S,
                    np.asarray(paths),
                    require_equal_pairs=pairwise,
                )
                record["host_validation"] = dict(rejected=False)
            except Exception as exc:
                record["host_validation"] = dict(
                    rejected=True, exception=type(exc).__name__, message=str(exc)
                )
        else:
            record["host_validation"] = dict(available=False)
        try:
            orbits = jnp.asarray(geometry[..., None] * r.C_IN_AU_PER_S)
            response, _ = r.response_pipe(orbits, f, basis)
            lengths = get_arm_lengths(flatten_pairs(get_separations(orbits)))
            out, cumulative = r.get_path_response(
                jnp.asarray(paths), f, lengths, response
            )
            if pairwise:
                out = r.get_pairwise_differential_strain_response(out, cumulative)
            out = np.asarray(out)
            path_times = np.asarray(cumulative)[..., -1] / r.C_IN_AU_PER_S
            record.update(
                rejected=False,
                output_shape=list(out.shape),
                finite=bool(np.isfinite(out).all()),
                real_output=np.where(np.isfinite(out.real), out.real, None).tolist(),
                imaginary_output=np.where(
                    np.isfinite(out.imag), out.imag, None
                ).tolist(),
                inferred_path_times_s=np.where(
                    np.isfinite(path_times), path_times, None
                ).tolist(),
            )
        except Exception as exc:
            record.update(rejected=True, exception=type(exc).__name__, message=str(exc))
        cases.append(record)

    probe("self_edge_aliases_an_unrelated_directed_link", nodes, [[0, 0]])
    probe("node_label_outside_geometry", nodes, [[3, 0]])
    probe("negative_node_label", nodes, [[-1, 0]])
    degenerate = nodes.copy()
    degenerate[1] = degenerate[0]
    probe("coincident_distinct_nodes", degenerate, [[0, 1]])
    equal_arms = nodes.copy()
    equal_arms[2] = [0.0, 1.0, 0.0]
    probe(
        "odd_number_of_pairwise_paths",
        equal_arms,
        [[0, 1, 0], [0, 2, 0], [0, 1, 0]],
        pairwise=True,
    )
    probe("unequal_total_lengths", nodes, [[0, 1, 0], [0, 2, 0]], pairwise=True)
    probe(
        "valid_unequal_arm_equal_total_TDI_paths",
        nodes,
        [[0, 1, 0, 2, 0], [0, 2, 0, 1, 0]],
        pairwise=True,
    )
    result = dict(
        run_utc=datetime.now(timezone.utc).isoformat(),
        source_root=str(source_root),
        revision=subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        scope="Negative controls for contract validation, not physically admissible detector tests.",
        cases=cases,
    )
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for case in cases:
        print(
            case["name"],
            "rejected" if case["rejected"] else "accepted",
            case.get("real_output", case.get("message")),
        )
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
        / "work/verification/contract-results.json",
    )
    arguments = parser.parse_args()
    run(arguments.source_root.resolve(), arguments.result_file.resolve())

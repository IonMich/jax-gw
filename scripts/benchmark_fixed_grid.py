"""Offline acceptance-gated benchmark of fixed-grid Gaussian AGWB clustering."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_gw.signal.fixed_grid import (
    gaussian_clustering_cl,
    prepare_fixed_clustering_grid,
)
from check_fixed_grid import acceptance, fixture
from benchmark_response import timed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--nk", type=int, default=65)
    parser.add_argument("--nx", type=int, default=257)
    parser.add_argument("--nl", type=int, default=9)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.nk, args.nx) < 3 or args.nk % 2 == 0 or args.nx % 2 == 0:
        parser.error(
            "nk and nx must be odd and at least 3; endpoint policy is require_odd"
        )
    if min(args.nl, args.batch, args.repeats) < 1 or args.warmups < 0:
        parser.error("nl, batch, repeats must be positive; warmups nonnegative")
    device = jax.devices(args.platform)[0]
    with jax.default_device(device):
        checks = acceptance()
        begin = time.perf_counter()
        data = fixture(args.nk, args.nx, args.nl)
        fixture_s = time.perf_counter() - begin
        begin = time.perf_counter()
        grid = prepare_fixed_clustering_grid(**data, device=device)
        jax.block_until_ready(grid)
        preparation_s = time.perf_counter() - begin
        parameters = jnp.tile(jnp.array([1.7, 0.85, 0.32]), (args.batch, 1))
        parameters = parameters.at[:, 0].multiply(jnp.linspace(0.9, 1.1, args.batch))
        batch_model = jax.vmap(gaussian_clustering_cl, in_axes=(0, None))
        target = batch_model(parameters * jnp.array([0.9, 1.07, 1.1]), grid)

        def loss(p, g, observed):
            residual = (gaussian_clustering_cl(p, g) - observed) / observed
            return 0.5 * jnp.mean(residual**2)

        gradient_model = jax.vmap(jax.value_and_grad(loss), in_axes=(0, None, 0))
        model_args = jax.device_put((parameters, grid), device)
        gradient_args = (*model_args, jax.device_put(target, device))
        jax.block_until_ready(gradient_args)
        jax.clear_caches()
        result, model_timing = timed(
            batch_model, model_args, args.repeats, args.warmups
        )
        value_gradient, gradient_timing = timed(
            gradient_model, gradient_args, args.repeats, args.warmups
        )
        expected = batch_model(*model_args)
        np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)
        for actual, reference in zip(value_gradient, gradient_model(*gradient_args)):
            np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-11)
        for value in jax.tree.leaves((result, value_gradient)):
            assert value.devices() == {device}
            assert np.isfinite(value).all()
        root = Path(__file__).resolve().parents[1]
        tracked = [
            "src/jax_gw/signal/fixed_grid.py",
            "src/jax_gw/signal/agwb.py",
            "scripts/check_fixed_grid.py",
            "scripts/benchmark_fixed_grid.py",
            "scripts/benchmark_response.py",
            "tests/test_fixed_grid.py",
        ]
        report = {
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "revision": subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip(),
            "working_tree_dirty": bool(
                subprocess.check_output(
                    ["git", "-C", str(root), "status", "--porcelain"], text=True
                ).strip()
            ),
            "source_sha256": {
                p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in tracked
            },
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "versions": {
                    p: version(p) for p in ["jax", "jaxlib", "numpy", "scipy"]
                },
                "device": str(device),
                "backend": device.platform,
                "x64": jax.config.jax_enable_x64,
            },
            "shape": {
                "parameter_batch": args.batch,
                "k_samples": args.nk,
                "chi_samples_per_k": args.nx,
                "multipoles": args.nl,
            },
            "gaussian_parameter_order": ["amplitude", "mean_redshift", "width"],
            "dtype": str(result.dtype),
            "endpoint_policy": "require_odd",
            "synthetic_fixture_seconds": fixture_s,
            "host_preparation_and_placement_seconds": preparation_s,
            "prepared_array_bytes": sum(x.nbytes for x in grid),
            "result_bytes": result.nbytes,
            "acceptance": checks,
            "timed_shape_jit_eager_gate": "passed",
            "clustering": model_timing,
            "real_loss_value_and_gradient": gradient_timing,
            "timing_contract": "Shared timing helper from benchmark_response.py: device-resident arrays, block_until_ready on each call, transfer guards disallow implicit transfers, separate lowering/compile/first/warm; persistent compilation cache disabled. Runtime already initialized by acceptance. No process-cold or before/after speedup claim.",
            "scope": "Synthetic fixed cosmology and fixed grids; three Gaussian parameters only; explicit radial normalization. No automatic frequency weighting, calibrated cosmology, shot noise, FITS driver, full likelihood or GPU claim unless backend is gpu.",
        }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

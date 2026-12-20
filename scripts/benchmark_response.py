"""Offline correctness-gated benchmark of a differentiable Michelson workflow.

Run from the repository root using the environment in EXECUTION.md. Inputs are
placed once on the requested device. Timings synchronize outputs and separate
lowering, compilation, first execution, and warm execution. No speed claim is
made across different devices, versions, precisions or shapes.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import runpy
import statistics
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import jax_gw
from jax_gw.detector.pixel import get_directional_basis
from jax_gw.pipes.N_ell import get_michelson_triplet

# Precision is an application decision, before constructing physical arrays.
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)

L = 4.0 / 149597871.0


def model(params, times, freqs, theta, phi):
    """Five dynamic physical inputs; grid and topology sizes specialize JIT."""
    angle, log_length, shift, frequency_scale, theta_shift = params
    angles = angle + times
    a = jnp.stack([jnp.cos(angles), jnp.sin(angles), jnp.zeros_like(angles)])
    b = jnp.stack([-jnp.sin(angles), jnp.cos(angles), jnp.zeros_like(angles)])
    nodes = L * jnp.exp(log_length) * jnp.stack([jnp.zeros_like(a), a, b])
    nodes = nodes + L * shift * jnp.array([1.0, -2.0, 0.7])[None, :, None]
    basis = get_directional_basis(theta + theta_shift, phi)
    paths = jnp.array([[0, 1, 0], [0, 2, 0]], dtype=jnp.int32)
    return get_michelson_triplet(nodes, freqs * frequency_scale, basis, paths)[0]


def objective(params, times, freqs, theta, phi, target):
    residual = model(params, times, freqs, theta, phi) - target
    # A conjugated quadratic is not holomorphic; grad receives a real scalar.
    return jnp.real(jnp.vdot(residual, residual)) / residual.size


def correctness_gates():
    # Independent NumPy/SciPy ray integral and closed-form antenna reference.
    with redirect_stdout(io.StringIO()):
        reference = runpy.run_path(
            str(Path(__file__).with_name("check_cpu_reference.py"))
        )
    p = jnp.array([0.21, 0.08, 0.17, 1.03, 0.07])
    grid = (
        jnp.array([0.0, 0.27]),
        jnp.array([0.0, 100.0, 10000.0, 25000.0]),
        jnp.array([0.0, 0.4, 0.9, 1.7, 2.4, jnp.pi]),
        jnp.array([0.0, 0.3, 0.8, 2.1, 4.2, 0.0]),
    )
    eager = model(p, *grid)
    compiled = jax.jit(model)(p, *grid)
    np.testing.assert_allclose(compiled, eager, atol=1e-13, rtol=1e-13)
    batch = jnp.stack([p, p + jnp.array([0.1, -0.03, 0.2, 0.01, -0.02])])
    vectorized = jax.jit(jax.vmap(model, in_axes=(0, None, None, None, None)))(
        batch, *grid
    )
    loop = jnp.stack([model(q, *grid) for q in batch])
    np.testing.assert_allclose(vectorized, loop, atol=1e-13, rtol=1e-13)
    # Analytic zero-frequency response for the exact benchmark wrapper.
    azimuth = grid[3][None, :] - (p[0] + grid[0])[:, None]
    theta = grid[2] + p[4]
    analytic = jnp.stack(
        [
            0.5 * (1 + jnp.cos(theta)[None, :] ** 2) * jnp.cos(2 * azimuth),
            -jnp.cos(theta)[None, :] * jnp.sin(2 * azimuth),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(compiled[:, :, 0, :], analytic, atol=1e-13, rtol=1e-13)
    target = model(p + jnp.array([0.13, -0.07, 0.03, -0.05, 0.08]), *grid)

    def loss(q):
        return objective(q, *grid, target)

    gradient = jax.jit(jax.grad(loss))(p)
    forward = jax.jacfwd(loss)(p)
    h = 1e-5
    finite = jnp.stack(
        [
            (loss(p.at[i].add(h)) - loss(p.at[i].add(-h))) / (2 * h)
            for i in range(p.size)
        ]
    )
    np.testing.assert_allclose(gradient, forward, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(gradient, finite, atol=2e-9, rtol=3e-6)
    return {
        "status": "passed",
        "ray_integral": reference["report"],
        "jit_vs_eager_max_abs_error": float(jnp.max(jnp.abs(compiled - eager))),
        "vmap_vs_loop_max_abs_error": float(jnp.max(jnp.abs(vectorized - loop))),
        "analytic_antenna_max_abs_error": float(
            jnp.max(jnp.abs(compiled[:, :, 0, :] - analytic))
        ),
        "gradient_parameter_order": [
            "rotation_rad",
            "log_arm_length",
            "translation_in_L",
            "frequency_scale",
            "sky_theta_shift_rad",
        ],
        "gradient": gradient.tolist(),
        "finite_difference": finite.tolist(),
        "gradient_vs_finite_difference_max_abs_error": float(
            jnp.max(jnp.abs(gradient - finite))
        ),
        "gradient_tolerance": {
            "rtol": 3e-6,
            "atol": 2e-9,
            "central_difference_step": h,
        },
    }


def timed(function, args, repeats, warmups):
    # Arguments are device arrays already; this excludes transfers and fixture
    # generation. A fresh JIT callable separates lowering from backend compile.
    start = time.perf_counter()
    lowered = jax.jit(function).lower(*args)
    lower_s = time.perf_counter() - start
    start = time.perf_counter()
    executable = lowered.compile()
    compile_s = time.perf_counter() - start
    with jax.transfer_guard("disallow"):
        start = time.perf_counter()
        output = jax.block_until_ready(executable(*args))
        first_s = time.perf_counter() - start
        for _ in range(warmups):
            jax.block_until_ready(executable(*args))
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            output = jax.block_until_ready(executable(*args))
            samples.append(time.perf_counter() - start)
    stats = {
        "lower_seconds": lower_s,
        "compile_seconds": compile_s,
        "first_execution_seconds": first_s,
        "warmups": warmups,
        "warm_execution_seconds": {
            "median": statistics.median(samples),
            "min": min(samples),
            "max": max(samples),
            "samples": samples,
        },
    }
    return output, stats


def provenance():
    source_root = Path(jax_gw.__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(source_root), *args], text=True
        ).strip()

    try:
        revision, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    hashes = {
        str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((source_root / "src" / "jax_gw").rglob("*.py"))
    }
    return {
        "revision": revision,
        "working_tree_dirty": dirty,
        "source_sha256": hashes,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["cpu", "gpu", "tpu"], default="cpu")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--sky", type=int, default=256)
    parser.add_argument("--freqs", type=int, default=64)
    parser.add_argument("--times", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        min(args.sky, args.freqs, args.times, args.batch, args.repeats) < 1
        or args.warmups < 0
    ):
        parser.error(
            "grid sizes, batch and repeats must be positive; warmups must be nonnegative"
        )
    # Fail explicitly if the requested backend is unavailable; never fall back.
    device = jax.devices(args.platform)[args.device_index]
    with jax.default_device(device):
        gates = correctness_gates()
        grid = (
            jnp.linspace(0.0, 0.27, args.times),
            jnp.linspace(0.0, 25000.0, args.freqs),
            jnp.linspace(0.03, jnp.pi - 0.03, args.sky),
            jnp.mod(jnp.arange(args.sky) * 2.399963229728653, 2 * jnp.pi),
        )
        params = jnp.tile(jnp.array([0.21, 0.08, 0.17, 1.03, 0.07]), (args.batch, 1))
        params = params.at[:, 0].add(jnp.arange(args.batch) * 0.03)
        batch_model = jax.vmap(model, in_axes=(0, None, None, None, None))
        gradient_model = jax.vmap(
            jax.value_and_grad(objective), in_axes=(0, None, None, None, None, 0)
        )
        target = batch_model(
            params + jnp.array([0.13, -0.07, 0.03, -0.05, 0.08]), *grid
        )
        response_args = jax.device_put((params, *grid), device)
        grad_args = (*response_args, jax.device_put(target, device))
        jax.block_until_ready(grad_args)
        # The correctness gates have their own compilations. Clear JAX caches
        # so their traces are not counted as the benchmark's lowering work.
        jax.clear_caches()
        response, response_timing = timed(
            batch_model, response_args, args.repeats, args.warmups
        )
        value_gradient, gradient_timing = timed(
            gradient_model, grad_args, args.repeats, args.warmups
        )
        # Gate the exact measured dimensions as well as the independent small cases.
        expected_response = batch_model(*response_args)
        expected_value_gradient = gradient_model(*grad_args)
        np.testing.assert_allclose(response, expected_response, atol=1e-12, rtol=1e-12)
        for actual, expected in zip(value_gradient, expected_value_gradient):
            np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-10)
        for leaf in jax.tree.leaves((response, value_gradient)):
            assert leaf.devices() == {device}
            assert np.isfinite(np.asarray(leaf)).all()
        report = {
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance(),
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "versions": {
                    p: version(p) for p in ["jax", "jaxlib", "numpy", "scipy"]
                },
                "device": str(device),
                "device_kind": device.device_kind,
                "backend": device.platform,
                "x64": jax.config.jax_enable_x64,
            },
            "shape": {
                "batch": args.batch,
                "times": args.times,
                "sky": args.sky,
                "freqs": args.freqs,
                "nodes": 3,
                "paths": 2,
                "polarizations": 2,
            },
            "dtype": str(response.dtype),
            "response_output_bytes": response.nbytes,
            "correctness_gates": gates,
            "timed_shape_jit_eager_gate": "passed",
            "response": response_timing,
            "value_and_gradient": gradient_timing,
            "timing_contract": "Device-resident inputs; synchronized output; persistent compilation cache disabled; lowering and compilation separate; runtime initialized by correctness gates; warm timings exclude transfers, I/O and fixture construction. Not process-cold startup.",
            "scope": "Frozen-node synthetic equal-arm Michelson response and real quadratic loss. No GPU claim unless environment.backend is gpu; no cosmological model, moving-node delays, TDI or physical inference validation.",
        }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

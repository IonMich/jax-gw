"""Run the corrected notebook calculations on independent static references."""
import ast
import importlib.util
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jax_gw.detector.response import (
    C_IN_AU_PER_S,
    get_path_response,
    prepare_response_geometry,
    response_from_geometry,
)

ROOT = Path(__file__).parents[1]


def notebook_cell(marker):
    cells = json.loads((ROOT / "signal.ipynb").read_text())["cells"]
    return next(
        "".join(c["source"]) for c in cells if marker in "".join(c.get("source", []))
    )


def notebook_function(name, namespace=None):
    nodes = [
        node
        for node in ast.parse(notebook_cell(f"def {name}(")).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    namespace = {"jnp": jnp, **(namespace or {})}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "notebook-function", "exec"),
        namespace,
    )
    return namespace[name]


@pytest.fixture(scope="module")
def oracle():
    spec = importlib.util.spec_from_file_location(
        "notebook_ray_oracle", ROOT / "verification/reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("arm_ratio", [1.0, 1.27])
def test_notebook_timing_paths_against_independent_ray(oracle, arm_ratio):
    tau = 8.33910238
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [tau, 0.0, 0.0],
            [arm_ratio * tau / 2, arm_ratio * np.sqrt(3) * tau / 2, 0.0],
        ]
    )
    frequency = np.array([-0.03, 0.0, 1e-4, 0.007, 0.07])
    basis = oracle.sky_basis(np.array([0.3, 0.83, 2.1]), np.array([0.2, 0.71, 4.3]))
    geometry = prepare_response_geometry(jnp.asarray(nodes[:, :, None] * C_IN_AU_PER_S))
    links, _ = response_from_geometry(
        geometry, jnp.asarray(frequency), tuple(map(jnp.asarray, basis))
    )
    raw = np.array([[0, 1, 0, 2, 0], [0, 2, 0, 1, 0]])
    helper = notebook_function(
        "get_michelson_responses",
        {
            "get_path_response": get_path_response,
            "freqs": jnp.asarray(frequency),
            "arm_lengths": geometry.arm_lengths,
        },
    )
    actual = helper(jnp.asarray(raw[0]), jnp.asarray(raw[1]), links)
    paths = [
        oracle.ray_integral(nodes[None], p[::-1], frequency, basis, order=96)[0]
        for p in raw
    ]
    expected = np.swapaxes(paths[0] - paths[1], 0, 1)[None]
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-13)


@pytest.mark.parametrize("angle", [np.pi / 2, np.pi / 3])
def test_notebook_sky_power_recovers_michelson_limit(oracle, angle):
    helper = notebook_function("sky_mean_timing_power")
    errors = []
    for nt in [81, 161]:
        nphi = 48
        theta = np.linspace(1 / nt, np.pi - 1 / nt, nt)
        phi = np.arange(nphi) * 2 * np.pi / nphi
        tt, pp = np.meshgrid(theta, phi, indexing="ij")
        basis = oracle.sky_basis(tt.ravel(), pp.ravel())
        f = oracle.michelson_dc([1, 0, 0], [np.cos(angle), np.sin(angle), 0], basis)
        actual = helper(jnp.asarray(f[None, :, None, :]), jnp.asarray(theta), nphi)[
            0, 0
        ]
        expected = 0.4 * np.sin(angle) ** 2
        errors.append(abs(float(actual) - expected))
    assert errors[1] < 1.5e-5
    assert errors[1] < 0.27 * errors[0]


def test_notebook_sky_weights_cover_the_sphere():
    helper = notebook_function("sky_mean_timing_power")
    theta = jnp.array([0.1, 0.4, 0.7, 1.2, 2.0, 2.9])
    # Two polarizations of unit power; deliberately unequal epoch/frequency axes.
    actual = helper(jnp.ones((2, len(theta) * 7, 3, 2)), theta, 7)
    np.testing.assert_allclose(actual, np.full((2, 3), 2.0), rtol=1e-14)


def test_notebook_auto_power_is_real_positive_and_phase_invariant():
    source = notebook_cell("auto_arm_overlap =")
    values = jnp.array([1 + 1j, 2 - 1j])
    for phase in [1.0, np.exp(0.73j)]:
        namespace = {"jnp": jnp, "response": phase * values}
        exec(compile(source, "notebook-auto-power", "exec"), namespace)
        np.testing.assert_allclose(namespace["auto_arm_overlap"], 3.5, rtol=1e-14)

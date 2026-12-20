"""Exact legacy function bodies with native JAX, isolated from optional imports."""
import ast
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import simpson


@pytest.fixture(scope="module")
def arithmetic():
    source = Path(__file__).parents[1] / "src/jax_gw/signal/agwb.py"
    wanted = {"rho_crit", "simps_coeffs", "integrate_vec", "compute_spatial_shot_noise"}
    selected = []
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "constants" for t in node.targets
        ):
            selected.append(node)
    namespace = {"np": jnp, "trapezoid": jax.scipy.integrate.trapezoid}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return SimpleNamespace(
        **{name: namespace[name] for name in wanted}, constants=namespace["constants"]
    )


@pytest.mark.parametrize("count", range(2, 10))
def test_all_intervals_and_two_point_rule(arithmetic, count):
    x = np.r_[0.1, 0.1 + np.cumsum(np.linspace(0.13, 0.43, count - 1))]
    grids = np.stack([x, 1.4 * x + 0.2])
    degree_count = 2 if count == 2 else 3
    y = np.stack([grids**degree for degree in range(degree_count)], axis=-1)
    truth = np.stack(
        [
            (grids[:, -1] ** (degree + 1) - grids[:, 0] ** (degree + 1)) / (degree + 1)
            for degree in range(degree_count)
        ],
        axis=-1,
    )
    actual = jax.jit(arithmetic.integrate_vec)(
        jnp.asarray(y), jnp.asarray(np.diff(grids))
    )
    np.testing.assert_allclose(actual, truth, rtol=2e-13, atol=1e-13)
    np.testing.assert_allclose(
        actual, simpson(y, x=grids[..., None], axis=1), rtol=2e-13, atol=1e-13
    )


def test_endpoint_gradient_matches_independent_polynomial_moments(arithmetic):
    x = np.array([0.1, 0.3, 0.8, 1.5])

    def weights(nodes, lower, upper):
        matrix = np.stack([nodes**degree for degree in range(3)])
        moments = np.array(
            [
                (upper ** (degree + 1) - lower ** (degree + 1)) / (degree + 1)
                for degree in range(3)
            ]
        )
        return np.linalg.solve(matrix, moments)

    expected = np.zeros(4)
    expected[:3] += weights(x[:3], x[0], x[2])
    expected[-3:] += weights(x[-3:], x[-2], x[-1])

    def integrate(y):
        return arithmetic.integrate_vec(y[:, None], jnp.asarray(np.diff(x)))[0]

    actual = jax.jit(jax.grad(integrate))(jnp.asarray(x**2))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("count", [0, 1])
def test_missing_integration_domain_rejected(arithmetic, count):
    with pytest.raises(ValueError, match="at least two"):
        arithmetic.integrate_vec(jnp.zeros((count, 1)), jnp.zeros((max(0, count - 1),)))


@pytest.mark.parametrize("h", [0.5, 0.7, 0.9])
def test_density_direct_si_units_and_gradient(arithmetic, h):
    constants = arithmetic.constants

    def density(hubble):
        return arithmetic.rho_crit(SimpleNamespace(h=hubble))

    h_si = h * 100000.0 * constants["metersToMpc"]
    expected = (
        3
        * h_si**2
        * constants["speedOfLightC"] ** 2
        / (8 * np.pi * constants["gravityConstantG"])
        * 10.0
    )
    actual = jax.jit(density)(h)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(
        jax.jit(jax.grad(density))(h), 2 * expected / h, rtol=1e-14, atol=0.0
    )


def test_native_spatial_shot_normalization_and_gradient(arithmetic):
    cosmo = SimpleNamespace(h=0.7)
    chi = jnp.array([1.0, 1.2, 2.0, 3.0])
    # A=rho*c*chi makes the radial integrand constant; trapezoid is exact.
    emission = arithmetic.rho_crit(cosmo) * arithmetic.constants["cMpcInvSec"] * chi

    def shot(amplitude):
        return arithmetic.compute_spatial_shot_noise(
            cosmo, amplitude * emission, chi, 2.0
        )

    expected = 2.0 / (2.0 * (4.0 * np.pi) ** 2)
    np.testing.assert_allclose(jax.jit(shot)(1.0), expected, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(
        jax.jit(jax.grad(shot))(1.0), 2 * expected, rtol=1e-14, atol=0.0
    )
    np.testing.assert_allclose(shot(0.0), 0.0, atol=0.0)

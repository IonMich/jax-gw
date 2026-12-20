"""Physical-unit adapter contracts, isolated from the optional legacy driver."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def adapters():
    source = Path(
        os.environ.get(
            "AGWB_ADAPTER_SOURCE",
            Path(__file__).parents[1] / "src/jax_gw/signal/agwb.py",
        )
    )
    names = {"chi_from_z", "z_from_chi", "get_deltaM_array"}
    nodes = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    calls = []

    def distance(cosmo, a):
        # Exact Einstein-de Sitter distance, in library units Mpc/h.
        return 2 * 2997.92458 * (1 - jnp.sqrt(jnp.atleast_1d(a)))

    def power(branch):
        def evaluate(cosmo, k, a):
            calls.append((branch, k, a))
            # Deliberately synthetic P_h, units (Mpc/h)^3, with scale dependence.
            # Like the actual library, squeeze singleton axes before returning.
            return (a**2 * (1 + (k / 0.1) ** 2)).squeeze()

        return evaluate

    background = SimpleNamespace(radial_comoving_distance=distance)
    namespace = {
        "np": jnp,
        "jc": SimpleNamespace(background=background),
        "interp": jnp.interp,
        "linear_matter_power": power("linear"),
        "nonlinear_matter_power": power("nonlinear"),
    }
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace
    )
    return SimpleNamespace(
        **{name: namespace[name] for name in names}, background=background, calls=calls
    )


@pytest.mark.parametrize("h", [0.5, 0.7, 1.0])
@pytest.mark.parametrize(
    "nonlinear,branch", [("linear", "linear"), ("Halofit", "nonlinear")]
)
def test_redshift_wavenumber_and_volume_contract(adapters, h, nonlinear, branch):
    k = np.array([0.014, 0.07])  # physical Mpc^-1
    z = np.array([0.0, 0.5, 1.0])
    actual = adapters.get_deltaM_array(
        SimpleNamespace(h=h), jnp.array(k), jnp.array(z), nonlinear=nonlinear
    )
    expected = np.sqrt(1 + (k[:, None] / (0.1 * h)) ** 2) / ((1 + z[None, :]) * h**1.5)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)
    called_branch, library_k, library_a = adapters.calls[-1]
    assert called_branch == branch
    np.testing.assert_allclose(library_k[:, 0] * h, k, rtol=1e-14)
    np.testing.assert_allclose(library_a * (1 + z), 1.0, rtol=1e-14)


@pytest.mark.parametrize("nk,nz", [(1, 1), (1, 3), (2, 1), (2, 3)])
@pytest.mark.parametrize("branch", ["linear", "Halofit"])
def test_library_squeeze_does_not_erase_public_axes(adapters, nk, nz, branch):
    result = adapters.get_deltaM_array(
        SimpleNamespace(h=0.7),
        jnp.linspace(0.01, 0.1, nk),
        jnp.linspace(0.2, 1.0, nz),
        nonlinear=branch,
    )
    assert result.shape == (nk, nz)


@pytest.mark.parametrize("h", [0.5, 0.7, 1.0])
def test_distance_in_physical_mpc(adapters, h):
    z = jnp.array([0.0, 0.25, 1.0])
    actual = adapters.chi_from_z(SimpleNamespace(h=h), z)
    expected = 2 * 299792.458 / (100 * h) * (1 - 1 / np.sqrt(1 + np.asarray(z)))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12)


def test_distance_inverse_consumes_physical_mpc(adapters):
    # A linear distance fixture isolates units from interpolation accuracy.
    adapters.background.radial_comoving_distance = lambda cosmo, a: 2997.92458 * (
        1 / a - 1
    )
    z = jnp.array([0.1, 0.7, 2.0])
    physical_chi = 2997.92458 / 0.7 * z
    actual = adapters.z_from_chi(SimpleNamespace(h=0.7), physical_chi)
    np.testing.assert_allclose(actual, z, rtol=1e-12, atol=1e-12)


def test_adapter_mock_derivatives_and_jit(adapters):
    k = jnp.array([0.014, 0.07])

    def emission_norm(z):
        return adapters.get_deltaM_array(
            SimpleNamespace(h=0.7), k, jnp.array([z]), nonlinear="linear"
        ).sum()

    z = 0.5
    expected = np.sqrt(1 + (np.asarray(k) / 0.07) ** 2).sum() / (0.7**1.5 * (1 + z))
    np.testing.assert_allclose(jax.jit(emission_norm)(z), expected, rtol=1e-13)
    np.testing.assert_allclose(
        jax.jit(jax.grad(emission_norm))(z), -expected / (1 + z), rtol=1e-13
    )

    def distance(h):
        return adapters.chi_from_z(SimpleNamespace(h=h), jnp.array([z]))[0]

    expected_chi = 2 * 2997.92458 / 0.7 * (1 - 1 / np.sqrt(1 + z))
    np.testing.assert_allclose(
        jax.jit(jax.grad(distance))(0.7), -expected_chi / 0.7, rtol=1e-13
    )


@pytest.mark.parametrize(
    "k,z", [([], [0.0]), ([0.1], []), ([[0.1]], [0.0]), ([0.1], [[0.0]])]
)
def test_invalid_vector_shapes_rejected(adapters, k, z):
    with pytest.raises(ValueError, match="nonempty.*one-dimensional"):
        adapters.get_deltaM_array(SimpleNamespace(h=0.7), jnp.array(k), jnp.array(z))

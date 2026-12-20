"""Exact pinned library numerical bodies, compared against scalar-call oracles.

Bypass only package initialization (pkg_resources); no arithmetic substitutions.
Run with the isolated cosmo-env containing jax-cosmo==0.1.0.
"""
import ast
import functools
import importlib.metadata
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def selected(path, namespace, names=None, assignments=False):
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if (isinstance(n, ast.FunctionDef) and (names is None or n.name in names))
        or (assignments and isinstance(n, ast.Assign))
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.fixture(scope="module")
def native():
    spec = importlib.util.find_spec("jax_cosmo")
    if spec is None:
        pytest.skip("native shape acceptance requires jax-cosmo==0.1.0")
    assert importlib.metadata.version("jax-cosmo") == "0.1.0"
    path = Path(next(iter(spec.submodule_search_locations)))
    base = {
        "np": jnp,
        "jax": jax,
        "jit": jax.jit,
        "vmap": jax.vmap,
        "lax": jax.lax,
        "partial": functools.partial,
        "functools": functools,
    }
    const = selected(path / "constants.py", dict(base), assignments=True)
    ode = selected(path / "scipy/ode.py", dict(base))
    interp = selected(path / "scipy/interpolate.py", dict(base), {"interp"}).interp
    integrate = selected(path / "scipy/integrate.py", dict(base))
    background = selected(
        path / "background.py",
        dict(base, const=const, odeint=ode.odeint, interp=interp),
    )
    transfer = selected(path / "transfer.py", dict(base, const=const, bkgrd=background))
    power = selected(
        path / "power.py",
        dict(
            base,
            const=const,
            bkgrd=background,
            tklib=transfer,
            romb=integrate.romb,
            simps=integrate.simps,
            interp=interp,
        ),
    )
    source = Path(
        os.environ.get(
            "AGWB_ADAPTER_SOURCE",
            Path(__file__).parents[1] / "src/jax_gw/signal/agwb.py",
        )
    )
    adapter = selected(
        source,
        {
            "np": jnp,
            "linear_matter_power": power.linear_matter_power,
            "nonlinear_matter_power": power.nonlinear_matter_power,
        },
        {"get_deltaM_array"},
    )
    cosmo = SimpleNamespace(
        h=0.7,
        Omega_m=0.3,
        Omega_b=0.05,
        Omega_k=0.0,
        Omega_de=0.7,
        w0=-1.0,
        wa=0.0,
        sigma8=0.8,
        n_s=0.96,
        _flags={"gamma_growth": False},
        _workspace={},
    )
    return SimpleNamespace(power=power, adapter=adapter, cosmo=cosmo)


@pytest.mark.parametrize("mode", ["linear", "Halofit"])
@pytest.mark.parametrize("nk,nz", [(1, 1), (1, 3), (2, 1), (2, 3), (3, 2)])
def test_native_grid_matches_independent_scalar_calls(native, mode, nk, nz):
    k = jnp.array([0.014, 0.07, 0.14])[:nk]
    z = jnp.array([0.2, 0.5, 1.0])[:nz]
    fn = (
        native.power.linear_matter_power
        if mode == "linear"
        else native.power.nonlinear_matter_power
    )
    expected = np.array(
        [
            [
                float(
                    jnp.sqrt(
                        fn(
                            native.cosmo,
                            float(ki) / 0.7,
                            jnp.array([1 / (1 + float(zi))]),
                        )
                        / 0.7**3
                    )
                )
                for zi in z
            ]
            for ki in k
        ]
    )
    actual = native.adapter.get_deltaM_array(native.cosmo, k, z, mode)
    assert actual.shape == (nk, nz)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=1e-12)

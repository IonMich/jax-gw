"""Independent fixed-grid AGWB acceptance: legacy source, SciPy and analytic gates."""
from __future__ import annotations
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson
from scipy.special import erf, sici, spherical_jn

from jax_gw.signal.fixed_grid import (
    clustering_cl_from_emission,
    gaussian_clustering_cl,
    gaussian_emission,
    prepare_fixed_clustering_grid,
    validate_gaussian_parameters,
)

jax.config.update("jax_enable_x64", True)


def fixture(nk=17, nx=33, nl=5, masked=True):
    """Synthetic nonrectangular chi=x/k grid; units Mpc and Mpc^-1.

    The z(chi) relation and sqrt(P) are deliberately synthetic fixed functions.
    They exercise the numerical operator without pretending to be a cosmology.
    """
    k = np.geomspace(0.02, 0.2, nk)
    x = np.linspace(0.05, 5.0, nx) ** 1.02
    chi = x[None, :] / k[:, None]
    z = chi / 70.0
    mask = (z > 0.06) & (z < 2.1) if masked else np.ones_like(z, dtype=bool)
    bias = 1.5 * np.sqrt(1.0 + z)
    delta = 3.0 / ((1.0 + z) * (1.0 + k[:, None]))
    ell = np.arange(nl, dtype=np.int32)
    bessel = spherical_jn(ell[None, :], x[:, None])[None, :, :]
    return dict(
        k=k,
        chi=chi,
        redshift=np.where(mask, z, np.nan),
        bias=np.where(mask, bias, np.nan),
        matter_amplitude=np.where(mask, delta, np.nan),
        bessel=bessel,
        multipoles=ell,
        support_mask=mask,
        radial_normalization=0.17,
    )


def scipy_reference(parameters, data, endpoint_policy="require_odd"):
    """Independent uncontracted double integral using SciPy's Simpson rule."""
    a, mean, width = np.asarray(parameters)
    mask = data["support_mask"]
    z = np.where(mask, data["redshift"], 0.0)
    emission = a * np.exp(-0.5 * ((z - mean) / width) ** 2)
    integrand = (
        np.where(mask, emission * data["bias"] * data["matter_amplitude"], 0.0)[
            ..., None
        ]
        * data["bessel"]
        * data["radial_normalization"]
    )
    radial = []
    for k_index in range(data["k"].size):
        count = data["chi"].shape[1]
        if endpoint_policy == "legacy_drop_last" and count % 2 == 0:
            count -= 1
        radial.append(
            simpson(integrand[k_index, :count], x=data["chi"][k_index, :count], axis=0)
        )
    radial = np.asarray(radial)
    count = data["k"].size
    if endpoint_policy == "legacy_drop_last" and count % 2 == 0:
        count -= 1
    return (2.0 / np.pi) * simpson(
        data["k"][:count, None] ** 2 * radial[:count] ** 2, x=data["k"][:count], axis=0
    )


def legacy_functions():
    """Execute exact selected legacy definitions, bypassing unrelated imports.

    This proves parity with those function bodies, not successful import or
    operation of the monolithic cosmology/FITS driver.
    """
    import jax_gw

    path = Path(jax_gw.__file__).parent / "signal" / "agwb.py"
    source = path.read_text()
    names = {
        "Kernel_A_of_z_and_f_gauss",
        "compute_kernel_on_grid",
        "simps_coeffs",
        "integrate_vec",
        "compute_clustering_cl",
    }
    selected = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {"np": jnp, "rho_crit": lambda _: 1.0, "constants": {"cMpcInvSec": 1.0}}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace, hashlib.sha256(source.encode()).hexdigest()


def legacy_reference(parameters, data, functions, endpoint_policy="require_odd"):
    a = functions["Kernel_A_of_z_and_f_gauss"](
        jnp.asarray(data["redshift"]), 99.0, *parameters
    )
    # Fixed rho=c=1 in the extracted function; use amplitude scaling to match
    # the explicitly supplied radial normalization, preserving function bodies.
    a = a * (4.0 * np.pi * data["radial_normalization"])
    # The fixed-grid compatibility mode still deliberately drops the tail.
    # Select that same prefix explicitly so this check works both before and
    # after the separate legacy integrator endpoint repair. Do not require the
    # repaired full-domain integrator to reproduce the historical omission.
    nk, nx = data["chi"].shape
    if endpoint_policy == "legacy_drop_last":
        nk -= 1 - nk % 2
        nx -= 1 - nx % 2
    bessel = data["bessel"]
    bessel = bessel[: 1 if bessel.shape[0] == 1 else nk, :nx]
    return functions["compute_clustering_cl"](
        None,
        a[:nk, :nx],
        jnp.asarray(data["bias"][:nk, :nx]),
        jnp.asarray(data["matter_amplitude"][:nk, :nx]),
        jnp.asarray(bessel),
        jnp.asarray(data["chi"][:nk, :nx]),
        jnp.asarray(data["k"][:nk]),
    )


def acceptance():
    checks = {}
    functions, source_hash = legacy_functions()
    p = jnp.array([1.7, 0.85, 0.32])
    validate_gaussian_parameters(p)
    # Exact legacy sparse-to-dense emission gather, prepared once as z_grid.
    gathered = fixture()
    bins = np.linspace(0.0, 2.2, 8)
    z_mid = 0.5 * (bins[:-1] + bins[1:])
    mask = gathered["support_mask"]
    dense_z = gathered["chi"] / 70.0
    indices = np.digitize(dense_z, bins)
    assorted = {
        "z_mid": jnp.asarray(z_mid),
        "chi_indices": jnp.asarray(indices),
        "chi_mask": jnp.asarray(~mask),
        "chi_valid_ind": jnp.asarray(indices[mask] - 1),
    }
    old_emission, _ = functions["compute_kernel_on_grid"](
        p, 99.0, assorted, SimpleNamespace(overwriteKernel=True)
    )
    gathered["redshift"] = np.where(
        mask, z_mid[np.clip(indices - 1, 0, len(z_mid) - 1)], np.nan
    )
    prepared = prepare_fixed_clustering_grid(**gathered)
    new_emission = gaussian_emission(p, prepared.redshift)
    np.testing.assert_allclose(
        new_emission[mask], old_emission[mask], rtol=1e-14, atol=0.0
    )
    old_cl = functions["compute_clustering_cl"](
        None,
        old_emission * (4 * np.pi * gathered["radial_normalization"]),
        jnp.asarray(gathered["bias"]),
        jnp.asarray(gathered["matter_amplitude"]),
        jnp.asarray(gathered["bessel"]),
        jnp.asarray(gathered["chi"]),
        jnp.asarray(gathered["k"]),
    )
    new_cl = gaussian_clustering_cl(p, prepared)
    np.testing.assert_allclose(new_cl, old_cl, rtol=3e-13, atol=1e-12)
    checks["legacy_sparse_emission_gather_cl_max_abs_error"] = float(
        jnp.max(jnp.abs(new_cl - old_cl))
    )
    for shape, policy in [((17, 33), "require_odd"), ((18, 34), "legacy_drop_last")]:
        data = fixture(*shape)
        grid = prepare_fixed_clustering_grid(**data, endpoint_policy=policy)
        actual = gaussian_clustering_cl(p, grid)
        expected = scipy_reference(p, data, policy)
        legacy = legacy_reference(p, data, functions, policy)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=3e-13)
        np.testing.assert_allclose(actual, legacy, atol=1e-12, rtol=3e-13)
        checks[f"{policy}_scipy_max_abs_error"] = float(
            np.max(np.abs(actual - expected))
        )
        checks[f"{policy}_legacy_max_abs_error"] = float(
            np.max(np.abs(actual - legacy))
        )
    data = fixture()
    grid = prepare_fixed_clustering_grid(**data)
    eager = gaussian_clustering_cl(p, grid)
    jitted = jax.jit(gaussian_clustering_cl)(p, grid)
    np.testing.assert_allclose(jitted, eager, atol=1e-12, rtol=1e-13)
    batch = jnp.stack(
        [p, p * jnp.array([0.8, 1.1, 1.2]), p * jnp.array([1.1, 0.9, 0.85])]
    )
    vmapped = jax.jit(jax.vmap(gaussian_clustering_cl, in_axes=(0, None)))(batch, grid)
    loop = jnp.stack([gaussian_clustering_cl(q, grid) for q in batch])
    np.testing.assert_allclose(vmapped, loop, atol=1e-12, rtol=1e-13)
    checks["jit_max_abs_error"] = float(jnp.max(jnp.abs(jitted - eager)))
    checks["vmap_max_abs_error"] = float(jnp.max(jnp.abs(vmapped - loop)))
    # Compare the entire C_l Jacobian to finite differences of the independent
    # SciPy calculation, not merely a scalar reduction of the same implementation.
    jac = jax.jit(jax.jacrev(gaussian_clustering_cl, argnums=0))(p, grid)
    forward = jax.jacfwd(gaussian_clustering_cl, argnums=0)(p, grid)
    h = 1e-5
    finite = np.column_stack(
        [
            (
                scipy_reference(np.asarray(p.at[i].add(h)), data)
                - scipy_reference(np.asarray(p.at[i].add(-h)), data)
            )
            / (2 * h)
            for i in range(3)
        ]
    )
    np.testing.assert_allclose(jac, forward, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(jac, finite, atol=1e-8, rtol=2e-7)
    np.testing.assert_allclose(jac[:, 0], 2 * eager / p[0], atol=1e-11, rtol=1e-12)
    checks["jacobian_parameter_order"] = ["amplitude", "mean_redshift", "width"]
    checks["jacobian"] = np.asarray(jac).tolist()
    checks["finite_difference_scipy"] = finite.tolist()
    checks["jacobian_max_abs_error"] = float(np.max(np.abs(jac - finite)))
    checks["jacobian_max_scaled_error"] = float(
        np.max(np.abs(jac - finite) / np.maximum(np.abs(finite), 1e-12))
    )
    target = jax.lax.stop_gradient(
        gaussian_clustering_cl(p * jnp.array([0.9, 1.07, 1.1]), grid)
    )

    def loss(q):
        residual = (gaussian_clustering_cl(q, grid) - target) / target
        return 0.5 * jnp.mean(residual**2)

    gradient = jax.jit(jax.grad(loss))(p)
    fd_loss = jnp.array(
        [(loss(p.at[i].add(h)) - loss(p.at[i].add(-h))) / (2 * h) for i in range(3)]
    )
    np.testing.assert_allclose(gradient, fd_loss, atol=1e-8, rtol=2e-7)
    checks["real_loss_gradient"] = gradient.tolist()
    checks["real_loss_gradient_max_abs_error"] = float(
        jnp.max(jnp.abs(gradient - fd_loss))
    )
    # Analytic nonoscillatory separable fixture: constant b*sqrt(P)*j_l=1,
    # chi=D*z. The radial Gaussian integral is an erf difference; k integral
    # is (kmax^3-kmin^3)/3. This also catches missing (2/pi) or normalization^2.
    errors = []
    for nx in [17, 33, 65]:
        z = np.linspace(0.1, 2.0, nx)
        k = np.linspace(0.02, 0.2, 17)
        D = 70.0
        chi = np.broadcast_to(D * z, (k.size, nx)).copy()
        analytic_data = dict(
            k=k,
            chi=chi,
            redshift=chi / D,
            bias=np.ones_like(chi),
            matter_amplitude=np.ones_like(chi),
            bessel=np.ones((1, nx, 1)),
            multipoles=np.array([0]),
            radial_normalization=0.17,
        )
        prepared = prepare_fixed_clustering_grid(**analytic_data)
        answer = gaussian_clustering_cl(p, prepared)[0]
        a, mean, width = np.asarray(p)
        radial = (
            0.17
            * a
            * D
            * width
            * np.sqrt(np.pi / 2)
            * (
                erf((2.0 - mean) / (np.sqrt(2) * width))
                - erf((0.1 - mean) / (np.sqrt(2) * width))
            )
        )
        analytic = (2 / np.pi) * radial**2 * (k[-1] ** 3 - k[0] ** 3) / 3
        errors.append(abs(float(answer) - analytic) / abs(analytic))
    assert errors[2] < 1e-6 and errors[2] < errors[1] < errors[0]
    checks["analytic_gaussian_relative_errors_nx17_33_65"] = errors
    # A real oscillatory Bessel fixture from the independent theory derivation:
    # constant emission, b=sqrt(P)=1, chi=x/k, ell=0. The radial integral is
    # [Si(xmax)-Si(xmin)]/k and its C_0 has an elementary k integral.
    bessel_errors = []
    for nx in [17, 33, 65]:
        x = np.linspace(0.2, 5.0, nx)
        k = np.geomspace(0.02, 0.2, 17)
        chi = x[None, :] / k[:, None]
        prepared = prepare_fixed_clustering_grid(
            k=k,
            chi=chi,
            redshift=chi / 70.0,
            bias=np.ones_like(chi),
            matter_amplitude=np.ones_like(chi),
            bessel=spherical_jn(0, x)[None, :, None],
            multipoles=np.array([0]),
            radial_normalization=0.17,
        )
        actual = clustering_cl_from_emission(jnp.full(chi.shape, 1.7), prepared)[0]
        delta_si = sici(x[-1])[0] - sici(x[0])[0]
        expected = (2 / np.pi) * (0.17 * 1.7 * delta_si) ** 2 * (k[-1] - k[0])
        bessel_errors.append(abs(float(actual) - expected) / abs(expected))
    assert (
        bessel_errors[2] < 1e-6
        and bessel_errors[2] < bessel_errors[1] < bessel_errors[0]
    )
    checks["analytic_real_j0_relative_errors_nx17_33_65"] = bessel_errors
    # Legacy Gaussian deliberately ignores f; assert parity rather than silently
    # interpreting it as a correctly normalized frequency-dependent spectrum.
    old_a = functions["Kernel_A_of_z_and_f_gauss"](jnp.array([0.3, 0.9]), 1.0, *p)
    np.testing.assert_allclose(
        gaussian_emission(p, jnp.array([0.3, 0.9])), old_a, rtol=1e-14
    )
    return {
        "status": "passed",
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "legacy_source_sha256": source_hash,
        "devices": [str(d) for d in jax.devices()],
        "checks": checks,
        "scope": "Fixed synthetic cosmology/grids, real clustering only. Explicit normalization; no claim of calibrated astrophysical units, shot noise, cosmology gradients, FITS driver or GPU execution.",
    }


if __name__ == "__main__":
    print(json.dumps(acceptance(), indent=2))

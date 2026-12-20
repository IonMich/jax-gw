"""Fixed-grid numerical/contract tests independent of legacy driver imports."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import simpson

from jax_gw.signal.fixed_grid import (
    gaussian_clustering_cl,
    gaussian_emission,
    paired_simpson_weights,
    prepare_fixed_clustering_grid,
    validate_gaussian_parameters,
)


def fixture():
    k = np.linspace(0.02, 0.2, 5)
    chi = np.broadcast_to(np.array([1.0, 1.2, 1.9, 2.8, 4.0]), (5, 5)).copy()
    return dict(
        k=k,
        chi=chi,
        redshift=chi / 4.0,
        bias=np.ones_like(chi),
        matter_amplitude=np.ones_like(chi),
        bessel=np.ones((1, 5, 2)),
        multipoles=np.array([0, 2]),
        radial_normalization=0.7,
    )


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_irregular_simpson_polynomial_exactness(degree):
    x = np.array([[0.0, 0.1, 0.6, 1.2, 2.0], [0.3, 0.7, 1.1, 1.4, 2.7]])
    value = np.sum(paired_simpson_weights(x) * x**degree, axis=-1)
    expected = (x[:, -1] ** (degree + 1) - x[:, 0] ** (degree + 1)) / (degree + 1)
    np.testing.assert_allclose(value, expected, atol=3e-15, rtol=1e-14)


def test_even_endpoint_is_explicit_not_silently_corrected():
    x = np.arange(6, dtype=float)
    with pytest.raises(ValueError, match="even sample"):
        paired_simpson_weights(x)
    weights = paired_simpson_weights(x, endpoint_policy="legacy_drop_last")
    assert weights[-1] == 0
    np.testing.assert_allclose(weights.sum(), 4.0, atol=1e-15)


@pytest.mark.parametrize(
    "x",
    [
        [0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 2.0],
        [0.0, np.nan, 2.0],
    ],
)
def test_invalid_quadrature_inputs_rejected(x):
    with pytest.raises(ValueError):
        paired_simpson_weights(np.asarray(x))


def test_double_integral_scipy_and_exact_amplitude_normalization_scaling():
    data = fixture()
    grid = prepare_fixed_clustering_grid(**data)
    p = jnp.array([1.7, 0.6, 0.3])
    actual = jax.jit(gaussian_clustering_cl)(p, grid)
    a = p[0] * np.exp(-0.5 * ((data["redshift"] - p[1]) / p[2]) ** 2)
    radial = data["radial_normalization"] * simpson(a, x=data["chi"], axis=1)
    expected = 2 / np.pi * simpson(data["k"] ** 2 * radial**2, x=data["k"])
    np.testing.assert_allclose(actual, np.repeat(expected, 2), atol=1e-14, rtol=1e-13)
    small = jax.jit(gaussian_clustering_cl)(p.at[0].set(6e-38), grid)
    np.testing.assert_allclose(small, actual * (6e-38 / p[0]) ** 2, atol=0, rtol=1e-13)
    derivative = jax.jacrev(gaussian_clustering_cl)(p.at[0].set(6e-38), grid)[:, 0]
    np.testing.assert_allclose(derivative, 2 * small / 6e-38, atol=0, rtol=1e-13)
    twice = prepare_fixed_clustering_grid(**{**data, "radial_normalization": 1.4})
    np.testing.assert_allclose(
        gaussian_clustering_cl(p, twice), 4 * actual, atol=1e-14, rtol=1e-13
    )


def test_masked_nan_inputs_are_removed_before_autodiff():
    data = fixture()
    mask = np.ones((5, 5), dtype=bool)
    mask[:, 0] = False
    for name in ["redshift", "bias", "matter_amplitude"]:
        data[name][~mask] = np.nan
    data["support_mask"] = mask
    grid = prepare_fixed_clustering_grid(**data)
    p = jnp.array([1.7, 0.6, 0.3])
    assert all(np.isfinite(x).all() for x in grid)
    assert np.isfinite(jax.jit(jax.jacrev(gaussian_clustering_cl))(p, grid)).all()
    with pytest.raises(ValueError, match="finite on support"):
        prepare_fixed_clustering_grid(
            **{**data, "support_mask": np.ones((5, 5), dtype=bool)}
        )


def test_host_preparation_is_snapshot_and_rejects_tracers():
    data = fixture()
    grid = prepare_fixed_clustering_grid(**data)
    p = jnp.array([1.7, 0.6, 0.3])
    before = gaussian_clustering_cl(p, grid)
    data["redshift"][:] = 100.0
    np.testing.assert_array_equal(gaussian_clustering_cl(p, grid), before)
    with pytest.raises(TypeError, match="host preparation"):
        jax.jit(lambda z: prepare_fixed_clustering_grid(**{**data, "redshift": z}))(
            jnp.asarray(data["redshift"])
        )


@pytest.mark.parametrize(
    "parameters", [[1.0, 0.5, 0.0], [1.0, 0.5, -1.0], [1.0, np.nan, 1.0], [1.0, 0.5]]
)
def test_parameter_validation(parameters):
    with pytest.raises(ValueError):
        validate_gaussian_parameters(parameters)


def test_positive_width_domain_under_jit():
    np.testing.assert_allclose(
        jax.jit(gaussian_emission)(jnp.array([2.0, 0.5, 0.3]), jnp.array([0.5])), 2.0
    )
    assert np.isnan(
        jax.jit(gaussian_emission)(jnp.array([2.0, 0.5, -0.3]), jnp.array([0.5]))
    ).all()


def test_compact_and_per_wavenumber_bessel_tables():
    data = fixture()
    compact = prepare_fixed_clustering_grid(**data)
    assert compact.bessel.shape == (1, 5, 2)
    p = jnp.array([1.7, 0.6, 0.3])
    expanded = prepare_fixed_clustering_grid(
        **{**data, "bessel": np.broadcast_to(data["bessel"], (5, 5, 2)).copy()}
    )
    np.testing.assert_allclose(
        jax.jit(gaussian_clustering_cl)(p, expanded),
        gaussian_clustering_cl(p, compact),
        rtol=1e-14,
    )
    # A k-dependent supplied basis exercises the general branch independently.
    bessel = (
        np.broadcast_to(data["bessel"], (5, 5, 2)).copy() * data["k"][:, None, None]
    )
    varied = prepare_fixed_clustering_grid(**{**data, "bessel": bessel})
    gaussian = p[0] * np.exp(-0.5 * ((data["redshift"] - p[1]) / p[2]) ** 2)
    radial = (
        data["radial_normalization"]
        * simpson(gaussian, x=data["chi"], axis=1)
        * data["k"]
    )
    expected = 2 / np.pi * simpson(data["k"] ** 2 * radial**2, x=data["k"])
    np.testing.assert_allclose(
        jax.jit(gaussian_clustering_cl)(p, varied), np.repeat(expected, 2), rtol=1e-13
    )


def test_length_unit_rescaling_of_the_complete_contract():
    data = fixture()
    parameters = jnp.array([1.7, 0.6, 0.3])
    original = gaussian_clustering_cl(parameters, prepare_fixed_clustering_grid(**data))
    # For a consistent change of length unit by s: chi->s chi, k->k/s,
    # sqrt(P)->s^(3/2) sqrt(P), alpha->alpha/s, while k*chi and z stay fixed.
    s = 1000.0
    converted = {
        **data,
        "chi": data["chi"] * s,
        "k": data["k"] / s,
        "matter_amplitude": data["matter_amplitude"] * s**1.5,
        "radial_normalization": data["radial_normalization"] / s,
    }
    actual = gaussian_clustering_cl(
        parameters, prepare_fixed_clustering_grid(**converted)
    )
    np.testing.assert_allclose(actual, original, rtol=1e-13, atol=0.0)


def test_alternative_exponential_emission_and_derivative():
    from jax_gw.signal.fixed_grid import clustering_cl_from_emission

    data = fixture()
    grid = prepare_fixed_clustering_grid(**data)

    def alternative(parameters):
        amplitude, z_scale = parameters
        emission = amplitude * jnp.exp(-grid.redshift / z_scale)
        return clustering_cl_from_emission(emission, grid)

    def reference(parameters):
        amplitude, z_scale = np.asarray(parameters)
        emission = amplitude * np.exp(-data["redshift"] / z_scale)
        radial = data["radial_normalization"] * simpson(emission, x=data["chi"], axis=1)
        cl = 2 / np.pi * simpson(data["k"] ** 2 * radial**2, x=data["k"])
        return np.repeat(cl, 2)

    parameters = jnp.array([1.2, 0.8])
    np.testing.assert_allclose(
        jax.jit(alternative)(parameters), reference(parameters), rtol=1e-13, atol=0.0
    )
    h = 1e-5
    finite = np.column_stack(
        [
            (reference(parameters.at[i].add(h)) - reference(parameters.at[i].add(-h)))
            / (2 * h)
            for i in range(2)
        ]
    )
    np.testing.assert_allclose(
        jax.jit(jax.jacrev(alternative))(parameters), finite, rtol=1e-8, atol=1e-12
    )

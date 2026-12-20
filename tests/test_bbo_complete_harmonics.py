"""Regressions for complete harmonics in the original BBO noise path."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import sph_harm_y

from jax_gw.detector.pixel import get_sph_harm_values
from jax_gw.pipes.N_ell import get_N_ell_BBO

jax.config.update("jax_enable_x64", True)


def test_complete_harmonics_preserve_default_and_dipole_power():
    mu, weights = np.polynomial.legendre.leggauss(8)
    theta = np.arccos(mu)
    phi = np.arange(16) * (2 * np.pi / 16)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    tt, pp = tt.ravel(), pp.ravel()
    weights = np.repeat(weights, 16) * (2 * np.pi / 16)
    old = np.asarray(get_sph_harm_values(2, theta, phi))
    full = np.asarray(get_sph_harm_values(2, theta, phi, complete=True))
    assert old.shape == (3, 3, 128)
    assert full.shape == (3, 5, 128)
    np.testing.assert_array_equal(full[:, 2:], old)
    expected = np.array(
        [
            [
                sph_harm_y(ell, m, tt, pp) if abs(m) <= ell else np.zeros_like(tt)
                for m in range(-2, 3)
            ]
            for ell in range(3)
        ]
    )
    np.testing.assert_allclose(full, expected, atol=3e-15, rtol=3e-14)
    np.testing.assert_array_equal(
        np.count_nonzero(np.max(abs(full), axis=-1) > 1e-13, axis=1), [1, 3, 5]
    )
    x, y, z = np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)

    def power(basis, field):
        return np.sum(abs(np.einsum("ms,s,s->m", basis[1], field, weights)) ** 2)

    np.testing.assert_allclose(power(old, x), 2 * np.pi / 3, rtol=2e-14)
    np.testing.assert_allclose(power(old, z), 4 * np.pi / 3, rtol=2e-14)
    assert power(old, x + 1j * y) < 1e-25
    for field, expected_power in [
        (x, 4 * np.pi / 3),
        (z, 4 * np.pi / 3),
        (x + 1j * y, 8 * np.pi / 3),
        (x - 1j * y, 8 * np.pi / 3),
    ]:
        np.testing.assert_allclose(power(full, field), expected_power, rtol=2e-14)
    # No negative orders exist for a monopole; concatenation must remain valid.
    monopole = jax.jit(lambda t, p: get_sph_harm_values(0, t, p, complete=True))(
        theta, phi
    )
    assert monopole.shape == (1, 1, 128)
    np.testing.assert_allclose(monopole, 1 / np.sqrt(4 * np.pi), rtol=2e-14)


def test_original_bbo_wrapper_shape_jit_and_spectral_gradient():
    def wrapper(alpha):
        return get_N_ell_BBO(
            N_times=1,
            N_freqs=4,
            N_theta=5,
            N_phi=6,
            l_max=2,
            spectral_indices=jnp.array([alpha, 0.0, -3.0]),
        )

    eager = wrapper(-2.3)
    compiled = jax.jit(wrapper)(-2.3)
    assert eager.shape == (3, 3)
    np.testing.assert_allclose(eager, compiled, rtol=3e-10, atol=0)
    assert np.all(np.isfinite(eager)) and np.all(eager > 0)
    gradient = jax.jit(jax.grad(lambda a: jnp.log(wrapper(a)).sum()))(-2.3)
    assert np.isfinite(gradient)

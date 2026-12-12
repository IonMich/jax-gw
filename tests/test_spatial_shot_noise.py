import math

import jax.numpy as jnp
import jax_cosmo as jc
import numpy as np

from jax_gw.signal.agwb import compute_spatial_shot_noise, constants, rho_crit


def test_spatial_shot_noise_for_linear_kernel():
    """A kernel proportional to distance cancels the inverse-square dilution."""
    cosmo = jc.Planck15()
    chi = jnp.array([1.0, 2.5, 4.0, 7.0])
    density = 0.02
    kernel = chi * rho_crit(cosmo) * constants["cMpcInvSec"]

    actual = compute_spatial_shot_noise(cosmo, kernel, chi, density)
    # The per-steradian kernel contributes 1/(4 pi) twice to the power.
    expected = (7.0 - 1.0) / (density * (4 * math.pi) ** 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)

import jax.numpy as jnp
import numpy as np
import pytest

from jax_gw.detector.overlap import overlap_angular_noise_ell
from jax_gw.pipes.N_ell import get_N_ell_BBO


def test_constant_overlap_live_time_in_seconds():
    freqs = jnp.array([1.0, 2.0, 4.0])
    noise = overlap_angular_noise_ell(
        jnp.full((2, 3, 1, 1), 1.0 + 2.0j),
        jnp.full_like(freqs, 2.0),
        jnp.array([0]),
        freqs,
        f_ref=1.0,
        spectral_index=0.0,
        t_obs=10.0,
    )
    # Inverse noise = (10 s / 2) * (3 Hz) * |1 + 2i|^2 * (2/5 / 2)^2.
    np.testing.assert_allclose(noise, [1.0 / 3.0], rtol=1e-12, atol=0)


def test_bbo_exposure_is_independent_of_orbit_sampling():
    grid = dict(N_times=2, N_freqs=5, N_theta=7, N_phi=8, l_max=2)
    original = get_N_ell_BBO(**grid)
    four_seconds = get_N_ell_BBO(**grid, t_obs=0.25, exposure_seconds=4.0)
    seconds_per_year = 365.25 * 86400
    four_years = get_N_ell_BBO(**grid, exposure_seconds=4 * seconds_per_year)

    assert original.shape == (3, 3)
    assert np.all(np.isfinite(original)) and np.all(original > 0)
    # The first snapshot stays fixed when the orbit sampling span changes.
    np.testing.assert_allclose(four_seconds, original, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        four_years * seconds_per_year, four_seconds, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("inf"), float("nan")])
def test_bbo_rejects_nonphysical_exposure(seconds):
    with pytest.raises(ValueError, match="exposure_seconds"):
        get_N_ell_BBO(
            N_times=2, N_freqs=5, N_theta=7, N_phi=8, l_max=2, exposure_seconds=seconds
        )

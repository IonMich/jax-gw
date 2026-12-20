"""Opt-in real-parameter sensitivity of a small correlated-channel Fisher.

Run with JAX_ENABLE_X64=1. This synthetic two-channel example does not construct
detector geometry or a posterior and does not choose mission noise defaults.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

from jax_gw.pipes.stationary_angular_jax import (
    known_noise_full_channel_fisher_core,
    prepare_known_noise_full_channel_fisher,
)


def calculate():
    frequencies = np.array([0.7, 1.1, 1.8])
    derivatives = np.array(
        [
            [[0.8, 0.2 + 0.4j], [0.2 - 0.4j, -0.1]],
            [[0.3, -0.5j], [0.5j, 0.7]],
        ]
    )
    noise = np.array([[2.1, 0.3 + 0.2j], [0.3 - 0.2j, 1.4]]) * 1e-40
    inputs, diagnostics = prepare_known_noise_full_channel_fisher(
        np.broadcast_to(derivatives, (3, 2, 2, 2)),
        np.broadcast_to(noise, (3, 2, 2)),
        frequencies,
        np.ones(3),
        2.3,
    )

    def fisher(parameters):
        slope, known_noise_log_scale = parameters
        spectrum = jnp.broadcast_to(
            (inputs.frequencies_hz / 1.0)[:, None] ** slope,
            inputs.spectral_derivatives.shape,
        )
        return known_noise_full_channel_fisher_core(
            inputs.overlap_derivatives,
            inputs.noise_covariance * jnp.exp(known_noise_log_scale),
            inputs.frequencies_hz,
            spectrum,
            inputs.exposure_s,
        )

    parameters = jnp.array([-0.7, 0.17], dtype=jnp.float64)
    value = np.asarray(jax.jit(fisher)(parameters))
    derivative = np.asarray(jax.jit(jax.jacfwd(fisher))(parameters))
    np.testing.assert_allclose(derivative[:, :, 1], -2 * value, rtol=1e-12)
    return {
        "fisher": value.tolist(),
        "derivative_parameter_order": ["spectral_slope", "known_noise_log_scale"],
        "fisher_derivatives": derivative.tolist(),
        "maximum_noise_condition": float(diagnostics.condition_numbers.max()),
        "scope": "known-noise sensitivity; not noise inference or a mission forecast",
    }


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2))

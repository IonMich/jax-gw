"""Opt-in JAX contraction for the known-noise stationary full-channel Fisher.

Concrete input validation is a NumPy host boundary. The separate core supports
jit, vmap and derivatives with respect to real parameters on that valid domain.
No detector response, harmonic projection, posterior or rank cut is performed.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from jax_gw.pipes.stationary_angular import FullChannelDiagnostics


class FullChannelFisherInputs(NamedTuple):
    """Validated device-array pytree; spectral derivatives have shape (F, M).

    Matrix inputs are complex128; frequencies, spectra and exposure are float64.
    The declared channel/readout and spectral conventions belong to the caller.
    """

    overlap_derivatives: jax.Array
    noise_covariance: jax.Array
    frequencies_hz: jax.Array
    spectral_derivatives: jax.Array
    exposure_s: jax.Array


def _host_numeric(value, name, *, real=False):
    try:
        array = np.asarray(value)
    except jax.errors.TracerArrayConversionError as error:
        raise TypeError(f"{name} requires host preparation before jit/grad") from error
    if (
        not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
        or (real and np.iscomplexobj(array))
    ):
        raise ValueError(
            f"{name} must be finite numeric" + (" and real" if real else "")
        )
    return np.array(array, dtype=np.float64 if real else np.complex128, copy=True)


def _hermitian_error(matrix):
    scale = np.max(np.abs(matrix))
    if scale == 0:
        return 0.0
    return float(np.max(np.abs(matrix - matrix.conj().T)) / scale)


def prepare_known_noise_full_channel_fisher(
    overlap_derivatives,
    noise_covariance,
    frequencies_hz,
    spectral_derivatives,
    exposure_s,
    *,
    condition_limit=1.0e10,
    hermitian_relative_tolerance=1.0e-10,
    solve_residual_limit=1.0e-10,
):
    """Validate concrete inputs and return (array pytree, NumPy diagnostics).

    G has shape (frequency, mode, channel, channel), N (frequency, channel,
    channel), and E either (frequency,) or (frequency, mode). Frequencies are
    positive/increasing; exposure is positive seconds. Only N must be positive
    definite. G may be indefinite, dependent or zero. Numeric inputs are copied
    into float64/complex128; casting cannot recover precision previously lost.

    Enable JAX x64 before calling. This function does not change global JAX
    configuration and cannot be traced. Check every new concrete covariance;
    parameterized core evaluations must stay inside the validated domain.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("Set JAX_ENABLE_X64=1 before preparing Fisher inputs")
    g = _host_numeric(overlap_derivatives, "overlap_derivatives")
    n = _host_numeric(noise_covariance, "noise_covariance")
    f = _host_numeric(frequencies_hz, "frequencies_hz", real=True)
    e = _host_numeric(spectral_derivatives, "spectral_derivatives", real=True)
    exposure = _host_numeric(exposure_s, "exposure_s", real=True)
    if f.ndim != 1 or f.size < 2 or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequencies_hz must be positive and strictly increasing")
    if (
        g.ndim != 4
        or g.shape[0] != f.size
        or g.shape[1] < 1
        or g.shape[2] < 1
        or g.shape[2] != g.shape[3]
    ):
        raise ValueError(
            "overlap_derivatives must have shape (frequency, mode, channel, channel)"
        )
    if n.shape != (f.size, g.shape[2], g.shape[3]):
        raise ValueError("noise_covariance has incompatible shape")
    if e.shape == f.shape:
        e = np.broadcast_to(e[:, None], g.shape[:2]).copy()
    if e.shape != g.shape[:2]:
        raise ValueError(
            "spectral_derivatives must have shape (frequency,) or (frequency, mode)"
        )
    if exposure.ndim != 0 or exposure <= 0:
        raise ValueError("exposure_s must be a positive scalar")
    thresholds = {}
    for name, value in (
        ("condition_limit", condition_limit),
        ("hermitian_relative_tolerance", hermitian_relative_tolerance),
        ("solve_residual_limit", solve_residual_limit),
    ):
        scalar = _host_numeric(value, name, real=True)
        if scalar.ndim != 0 or scalar <= 0:
            raise ValueError(f"{name} must be a positive scalar")
        thresholds[name] = float(scalar)
    conditions, residuals = [], []
    identity = np.eye(g.shape[-1])
    for index, (derivatives, covariance) in enumerate(zip(g, n)):
        if _hermitian_error(covariance) > thresholds["hermitian_relative_tolerance"]:
            raise ValueError(f"noise_covariance is non-Hermitian at frequency {index}")
        if any(
            _hermitian_error(d) > thresholds["hermitian_relative_tolerance"]
            for d in derivatives
        ):
            raise ValueError(
                f"overlap_derivatives are non-Hermitian at frequency {index}"
            )
        covariance = (covariance + covariance.conj().T) / 2
        scale = float(np.max(np.diag(covariance).real))
        if scale <= 0:
            raise ValueError(
                f"noise_covariance has no positive scale at frequency {index}"
            )
        scaled = covariance / scale
        eigenvalues = np.linalg.eigvalsh(scaled)
        if eigenvalues[0] <= 0:
            raise ValueError(
                f"noise_covariance is not positive definite at frequency {index}"
            )
        condition = float(eigenvalues[-1] / eigenvalues[0])
        if not np.isfinite(condition) or condition > thresholds["condition_limit"]:
            raise ValueError(
                f"noise_covariance condition exceeds limit at frequency {index}"
            )
        np.linalg.cholesky(scaled)
        residual = float(
            np.max(np.abs(scaled @ np.linalg.solve(scaled, identity) - identity))
        )
        if residual > thresholds["solve_residual_limit"]:
            raise ValueError(
                f"noise_covariance solve residual exceeds limit at frequency {index}"
            )
        conditions.append(condition)
        residuals.append(residual)
    inputs = FullChannelFisherInputs(*(jnp.asarray(x) for x in (g, n, f, e, exposure)))
    diagnostics = FullChannelDiagnostics(
        condition_numbers=np.asarray(conditions),
        solve_residuals=np.asarray(residuals),
        **thresholds,
    )
    return inputs, diagnostics


def known_noise_full_channel_fisher_core(
    overlap_derivatives,
    noise_covariance,
    frequencies_hz,
    spectral_derivatives,
    exposure_s,
):
    """Pure-JAX T integral Re Tr[N^-1 D_m N^-1 D_n] df, D_m=E_m G_m.

    Inputs must have the shapes/dtypes returned by host preparation and remain
    in its finite Hermitian/positive-definite domain. The proper-complex,
    one-sided positive-frequency convention has no additional factor of 1/2.
    No value-dependent checks, regularization, rank selection or geometry
    differentiation are hidden inside this core. Invalid traced values may
    produce NaNs; a successful earlier host check does not validate every later
    parameter value. Differentiate real physical parameters, not holomorphically.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("JAX x64 is required for the full-channel Fisher core")
    for value in (overlap_derivatives, noise_covariance):
        if value.dtype not in (jnp.dtype("complex128"), jnp.dtype("float64")):
            raise TypeError("Fisher core matrices require complex128 or float64")
    for value in (frequencies_hz, spectral_derivatives, exposure_s):
        if value.dtype != jnp.dtype("float64"):
            raise TypeError(
                "Fisher core frequency, spectral and exposure inputs require float64"
            )

    def frequency_term(g, n, spectrum):
        n = (n + n.conj().T) / 2
        g = (g + g.conj().swapaxes(-1, -2)) / 2
        # Arbitrary numerical scaling cancels analytically. Stop its derivative
        # to avoid max-diagonal tie branches; physical N remains differentiable.
        scale = jax.lax.stop_gradient(jnp.max(jnp.diag(n).real))
        lower = jnp.linalg.cholesky(n / scale)

        def whiten(derivative):
            left = solve_triangular(lower, derivative / scale, lower=True)
            return solve_triangular(lower.conj(), left.T, lower=True).T

        white = jax.vmap(whiten)(g * spectrum[:, None, None])
        return jnp.einsum("mab,nab->mn", white.conj(), white).real

    terms = jax.vmap(frequency_term)(
        overlap_derivatives, noise_covariance, spectral_derivatives
    )
    widths = frequencies_hz[1:] - frequencies_hz[:-1]
    fisher = exposure_s * jnp.sum(
        (terms[:-1] + terms[1:]) * widths[:, None, None] / 2, axis=0
    )
    return (fisher + fisher.T) / 2


known_noise_full_channel_fisher_jit = jax.jit(known_noise_full_channel_fisher_core)

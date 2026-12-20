"""Experimental Fisher information for one independent detector cross pair.

The calculation uses one-sided positive-frequency spectra, exposure weights in
seconds, and overlap coefficients in a complete orthonormal real-mode basis.
It assumes weak signal and independent channel noise.  Geometry, scanning, and
intensity conventions remain caller responsibilities.
"""

from typing import NamedTuple

import jax
from jax import Array
from jax.typing import ArrayLike
import jax.numpy as jnp
import numpy as np
from jax.scipy.integrate import trapezoid


class CrossPairTraceSummary(NamedTuple):
    """Per-multipole trace compression of a full real-mode Fisher matrix."""

    ell: Array
    mode_count: Array
    fisher_trace: Array
    information_per_mode: Array
    noise_ell: Array


def cross_pair_fisher_core(
    g_modes: ArrayLike,
    psd_a: ArrayLike,
    psd_b: ArrayLike,
    freqs_hz: ArrayLike,
    exposure_weights_s: ArrayLike,
    spectral_shape: ArrayLike,
) -> Array:
    """Pure JAX kernel for a full real-mode cross-pair Fisher matrix.

    ``g_modes`` has shape ``(epoch, frequency, real_mode)``.  PSD arrays have
    shape ``(epoch, frequency)``; frequency and spectral arrays have shape
    ``(frequency,)``; exposure has shape ``(epoch,)``.  Validate concrete data
    with :func:`validate_cross_pair_inputs` before tracing this kernel.  The
    effective JAX dtype must preserve a finite positive PSD product and keep
    the resulting Fisher matrix finite.  The validated wrapper enforces these
    precision preconditions for concrete inputs; direct core callers own them.
    """
    g_modes = jnp.asarray(g_modes)
    psd_product = jnp.asarray(psd_a) * jnp.asarray(psd_b)
    weights = jnp.asarray(spectral_shape)[None, :] ** 2 / psd_product
    products = jnp.real(jnp.conj(g_modes[..., :, None]) * g_modes[..., None, :])
    by_epoch = trapezoid(
        weights[..., None, None] * products,
        jnp.asarray(freqs_hz),
        axis=1,
    )
    return 2.0 * jnp.einsum("t,tqr->qr", jnp.asarray(exposure_weights_s), by_epoch)


def _host_array(value, name):
    try:
        return np.asarray(value)
    except jax.errors.TracerArrayConversionError as error:
        raise TypeError(
            f"{name} is a host boundary; call it before jit/grad"
        ) from error


def _effective_device_array(value):
    """Represent a host array in the dtype JAX will use under current config."""
    dtype = np.dtype(jax.dtypes.canonicalize_dtype(value.dtype))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return value.astype(dtype), dtype


def _precision_error(dtype, detail):
    return ValueError(
        f"effective JAX dtype {dtype} {detail}; enable jax_enable_x64 at program "
        "entry for physical BBO units or explicitly rescale all inputs consistently"
    )


def validate_cross_pair_inputs(
    g_modes: ArrayLike,
    psd_a: ArrayLike,
    psd_b: ArrayLike,
    freqs_hz: ArrayLike,
    exposure_weights_s: ArrayLike,
    spectral_shape: ArrayLike,
) -> None:
    """Validate concrete inputs at the host boundary.

    This function deliberately converts device arrays to NumPy.  It must run
    before ``jit`` or ``grad``; dynamic parameters then remain inside
    :func:`cross_pair_fisher_core`.
    """
    g_modes = _host_array(g_modes, "validate_cross_pair_inputs")
    freqs_hz = _host_array(freqs_hz, "validate_cross_pair_inputs")
    exposure_weights_s = _host_array(exposure_weights_s, "validate_cross_pair_inputs")
    spectral_shape = _host_array(spectral_shape, "validate_cross_pair_inputs")

    if g_modes.ndim != 3 or min(g_modes.shape) < 1:
        raise ValueError(
            "g_modes must have nonempty (epoch, frequency, real_mode) axes"
        )
    if not np.issubdtype(g_modes.dtype, np.number) or not np.isfinite(g_modes).all():
        raise ValueError("g_modes must contain finite overlap coefficients")
    if (
        freqs_hz.ndim != 1
        or freqs_hz.size < 2
        or g_modes.shape[1] != freqs_hz.size
        or not np.issubdtype(freqs_hz.dtype, np.number)
        or np.iscomplexobj(freqs_hz)
        or not np.isfinite(freqs_hz).all()
        or np.any(freqs_hz <= 0)
        or np.any(np.diff(freqs_hz) <= 0)
    ):
        raise ValueError(
            "freqs_hz must be finite, positive, strictly increasing real-valued "
            "Hz and match the frequency axis"
        )
    if (
        exposure_weights_s.shape != (g_modes.shape[0],)
        or not np.issubdtype(exposure_weights_s.dtype, np.number)
        or np.iscomplexobj(exposure_weights_s)
        or not np.isfinite(exposure_weights_s).all()
        or np.any(exposure_weights_s < 0)
        or exposure_weights_s.sum() <= 0
    ):
        raise ValueError(
            "exposure_weights_s must be finite nonnegative real-valued seconds "
            "with positive total and the exact epoch axis"
        )
    if (
        spectral_shape.shape != freqs_hz.shape
        or not np.issubdtype(spectral_shape.dtype, np.number)
        or np.iscomplexobj(spectral_shape)
        or not np.isfinite(spectral_shape).all()
        or np.any(spectral_shape < 0)
    ):
        raise ValueError(
            "spectral_shape must be finite nonnegative real-valued data with the exact "
            "frequency axis"
        )
    host_psds = []
    for name, psd in (("psd_a", psd_a), ("psd_b", psd_b)):
        psd = _host_array(psd, "validate_cross_pair_inputs")
        if (
            psd.shape != g_modes.shape[:2]
            or not np.issubdtype(psd.dtype, np.number)
            or np.iscomplexobj(psd)
            or not np.isfinite(psd).all()
            or np.any(psd <= 0)
        ):
            raise ValueError(
                f"{name} must have exact (epoch, frequency) axes and finite "
                "positive real-valued data"
            )
        host_psds.append(psd)

    effective_inputs = [g_modes, freqs_hz, exposure_weights_s, spectral_shape]
    for value in effective_inputs:
        effective, dtype = _effective_device_array(value)
        if not np.isfinite(effective).all():
            raise _precision_error(dtype, "makes a concrete input nonfinite")
    effective_freqs, frequency_dtype = _effective_device_array(freqs_hz)
    if np.any(effective_freqs <= 0) or np.any(np.diff(effective_freqs) <= 0):
        raise _precision_error(
            frequency_dtype, "cannot preserve the positive increasing frequency grid"
        )
    effective_psd_a, dtype_a = _effective_device_array(host_psds[0])
    effective_psd_b, dtype_b = _effective_device_array(host_psds[1])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        psd_product = effective_psd_a * effective_psd_b
    if not np.isfinite(psd_product).all() or np.any(psd_product <= 0):
        raise _precision_error(
            np.result_type(dtype_a, dtype_b),
            "cannot preserve a finite positive psd_a * psd_b",
        )


def cross_pair_fisher(
    g_modes: ArrayLike,
    psd_a: ArrayLike,
    psd_b: ArrayLike,
    freqs_hz: ArrayLike,
    exposure_weights_s: ArrayLike,
    spectral_shape: ArrayLike,
) -> Array:
    """Validate inputs and return a finite Fisher matrix at effective dtype."""
    validate_cross_pair_inputs(
        g_modes,
        psd_a,
        psd_b,
        freqs_hz,
        exposure_weights_s,
        spectral_shape,
    )
    fisher = cross_pair_fisher_core(
        g_modes,
        psd_a,
        psd_b,
        freqs_hz,
        exposure_weights_s,
        spectral_shape,
    )
    host_fisher = _host_array(fisher, "cross_pair_fisher")
    if not np.isfinite(host_fisher).all():
        raise _precision_error(host_fisher.dtype, "produces a nonfinite Fisher matrix")
    return fisher


def prepare_full_real_mode_groups(mode_labels: ArrayLike, n_modes: int):
    """Validate ``(ell, m)`` labels and build complete per-ell group masks.

    Every represented multipole must contain each integer mode from ``-ell``
    through ``+ell`` exactly once.  Multipoles may be supplied in any order.
    This is host preparation and must run outside JAX transformations.
    """
    labels = _host_array(mode_labels, "prepare_full_real_mode_groups")
    if (
        labels.ndim != 2
        or labels.shape != (n_modes, 2)
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise ValueError("mode_labels must be an integer (n_modes, 2) array")
    if np.any(labels[:, 0] < 0):
        raise ValueError("ell labels must be nonnegative")
    if len(np.unique(labels, axis=0)) != n_modes:
        raise ValueError("mode_labels must be unique")

    ell_values = np.unique(labels[:, 0])
    groups = np.zeros((ell_values.size, n_modes), dtype=np.float64)
    for row, ell in enumerate(ell_values):
        indices = np.flatnonzero(labels[:, 0] == ell)
        expected_m = np.arange(-ell, ell + 1)
        if not np.array_equal(np.sort(labels[indices, 1]), expected_m):
            raise ValueError(
                f"ell={ell} must contain every real mode m=-ell,...,+ell exactly once"
            )
        groups[row, indices] = 1.0
    return jnp.asarray(ell_values), jnp.asarray(groups)


def cross_pair_trace_summary_core(
    fisher: ArrayLike, ell_values: ArrayLike, group_matrix: ArrayLike
) -> CrossPairTraceSummary:
    """Pure JAX trace compression for host-prepared complete mode groups."""
    fisher = jnp.asarray(fisher)
    groups = jnp.asarray(group_matrix)
    traces = groups @ jnp.diag(fisher)
    counts = jnp.sum(groups, axis=1)
    noise_ell = jnp.where(traces > 0, counts / traces, jnp.inf)
    return CrossPairTraceSummary(
        ell=jnp.asarray(ell_values),
        mode_count=counts.astype(jnp.int32),
        fisher_trace=traces,
        information_per_mode=traces / counts,
        noise_ell=noise_ell,
    )


def cross_pair_trace_summary(
    fisher: ArrayLike, mode_labels: ArrayLike
) -> CrossPairTraceSummary:
    """Return the named ``(2 ell + 1) / Tr(F_ell,ell)`` compression.

    The result is a trace summary of each complete real-mode block.  It is not
    a covariance diagonal and does not invert the full Fisher matrix.
    """
    host_fisher = _host_array(fisher, "cross_pair_trace_summary")
    if (
        host_fisher.ndim != 2
        or host_fisher.shape[0] < 1
        or host_fisher.shape[0] != host_fisher.shape[1]
        or np.iscomplexobj(host_fisher)
        or not np.issubdtype(host_fisher.dtype, np.number)
        or not np.isfinite(host_fisher).all()
    ):
        raise ValueError("fisher must be a finite real square numeric matrix")
    if not np.allclose(host_fisher, host_fisher.T, rtol=1e-10, atol=1e-12):
        raise ValueError("fisher must be symmetric")
    ell_values, groups = prepare_full_real_mode_groups(
        mode_labels, host_fisher.shape[0]
    )
    return cross_pair_trace_summary_core(fisher, ell_values, groups)

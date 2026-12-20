"""Fixed-grid clustering kernel; preparation is explicitly outside JAX traces.

This module does not import the legacy AGWB driver, cosmology, FITS, or SciPy.
It preserves that driver's Gaussian and real clustering integrals on supplied
arrays. It does not choose an astrophysical amplitude convention or shot noise.
"""
from typing import NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np


class FixedClusteringGrid(NamedTuple):
    """Immutable array pytree for fixed cosmology, support and quadrature.

    redshift: (K, X), dimensionless; sanitized outside fixed support.
    radial_weights: (K, X), includes radial quadrature, b*sqrt(P) and
      normalization, with units Mpc^(3/2) / amplitude_unit.
    bessel: (1, X, L) or (K, X, L), real dimensionless j_l values. The shared
      x=k*chi case stays compact instead of expanding an operator over K.
    k_weights: (K,), includes (2/pi)*k^2*dk, in Mpc^(-3).
    multipoles: (L,), integer labels. They do not affect the compiled integrals.
    """

    redshift: Array
    radial_weights: Array
    bessel: Array
    k_weights: Array
    multipoles: Array


def _host_array(value, name):
    try:
        return np.asarray(value)
    except jax.errors.TracerArrayConversionError as error:
        raise TypeError(
            f"{name} is host preparation; call it before jit/grad"
        ) from error


def paired_simpson_weights(nodes, *, endpoint_policy="require_odd"):
    """Host weights for paired irregular Simpson integration on the last axis.

    require_odd (default) requires >=3 odd samples, hence an even number of
    subintervals. legacy_drop_last explicitly reproduces integrate_vec's
    truncation when >=4 even samples are supplied; the final weight is zero.
    No new endpoint correction is silently substituted for the legacy rule.
    """
    if endpoint_policy not in ("require_odd", "legacy_drop_last"):
        raise ValueError("endpoint_policy must be require_odd or legacy_drop_last")
    x = _host_array(nodes, "paired_simpson_weights")
    if x.ndim < 1 or x.shape[-1] < 3 or not np.issubdtype(x.dtype, np.floating):
        raise ValueError("quadrature needs at least three real floating-point samples")
    if not np.isfinite(x).all() or np.any(np.diff(x, axis=-1) <= 0):
        raise ValueError(
            "quadrature coordinates must be finite and strictly increasing"
        )
    if x.shape[-1] % 2 == 0 and endpoint_policy == "require_odd":
        raise ValueError(
            "even sample count would drop an interval; use odd samples or explicit legacy_drop_last"
        )
    count = x.shape[-1] if x.shape[-1] % 2 else x.shape[-1] - 1
    steps = np.diff(x[..., :count].astype(np.float64), axis=-1)
    h0, h1 = steps[..., ::2], steps[..., 1::2]
    width = h0 + h1
    # Integrals of the three quadratic Lagrange basis polynomials.
    left = width / 6.0 * (2.0 - h1 / h0)
    middle = width**3 / (6.0 * h0 * h1)
    right = width / 6.0 * (2.0 - h0 / h1)
    weights = np.zeros(x.shape, dtype=np.float64)
    weights[..., : count - 2 : 2] += left
    weights[..., 1 : count - 1 : 2] += middle
    weights[..., 2:count:2] += right
    return weights


def prepare_fixed_clustering_grid(
    *,
    k,
    chi,
    redshift,
    bias,
    matter_amplitude,
    bessel,
    multipoles,
    radial_normalization,
    support_mask=None,
    endpoint_policy="require_odd",
    device=None,
):
    """Validate/freeze concrete arrays and precompute the linear radial operator.

    k: (K,) in Mpc^-1; chi: (K,X) in Mpc, both increasing along integration axes.
    redshift, bias, matter_amplitude: (K,X), dimensionless, dimensionless,
      Mpc^(3/2), respectively; matter_amplitude means sqrt(P), not P.
    bessel: (K,X,L) or (1,X,L), real dimensionless j_l(k*chi) values, possibly
      with a fixed Bessel-support truncation already represented by zeros.
    multipoles: (L,) increasing nonnegative integers.
    support_mask: optional (K,X) boolean; false entries are zeroed before tracing.
      Nonfinite values are allowed only outside this explicit fixed support.
    radial_normalization: required positive scalar with units
      (amplitude_unit * Mpc)^-1. Use 1/(4*pi*rho_c*c_Mpc) for the legacy numeric
      equation; use f/(4*pi*rho_c*c_Mpc) if amplitude is raw thesis emissivity A.
      This choice must be explicit; no frequency factor is inferred here.

    Enable JAX x64 first. This function makes host copies and device arrays;
    do not differentiate it. Changed cosmology, grids, normalization or support
    require preparation again. Only Gaussian parameters vary in the kernel.
    """
    if not jax.config.jax_enable_x64:
        raise ValueError("enable JAX x64 before preparing the scientific fixed grid")
    k, chi = _host_array(k, "k"), _host_array(chi, "chi")
    if k.ndim != 1 or chi.ndim != 2 or chi.shape[0] != k.size:
        raise ValueError("k must be (K,) and chi must be (K,X)")
    wk = paired_simpson_weights(k, endpoint_policy=endpoint_policy)
    wx = paired_simpson_weights(chi, endpoint_policy=endpoint_policy)
    if np.any(k < 0) or np.any(chi < 0):
        raise ValueError("k and chi must be nonnegative")
    ell = _host_array(multipoles, "multipoles")
    if (
        ell.ndim != 1
        or ell.size < 1
        or not np.issubdtype(ell.dtype, np.integer)
        or np.any(ell < 0)
        or np.any(np.diff(ell) <= 0)
    ):
        raise ValueError("multipoles must be increasing nonnegative integer labels")
    if support_mask is None:
        mask = np.ones(chi.shape, dtype=bool)
    else:
        mask = _host_array(support_mask, "support_mask")
        if mask.shape != chi.shape or mask.dtype != bool:
            raise ValueError("support_mask must be boolean with shape (K,X)")
    arrays = []
    for name, value in (
        ("redshift", redshift),
        ("bias", bias),
        ("matter_amplitude", matter_amplitude),
    ):
        value = _host_array(value, name)
        if (
            value.shape != chi.shape
            or not np.issubdtype(value.dtype, np.floating)
            or not np.isfinite(value[mask]).all()
        ):
            raise ValueError(f"{name} must be real (K,X), finite on support")
        arrays.append(np.where(mask, value, 0.0).astype(np.float64))
    z, b, delta = arrays
    if np.any(z[mask] < 0) or np.any(delta[mask] < 0):
        raise ValueError("redshift and sqrt(P) must be nonnegative on support")
    jl = _host_array(bessel, "bessel")
    if jl.shape not in ((1, chi.shape[1], ell.size), (*chi.shape, ell.size)):
        raise ValueError("bessel must have shape (1,X,L) or (K,X,L)")
    if not np.issubdtype(jl.dtype, np.floating):
        raise ValueError("bessel must be real floating-point values")
    if not np.isfinite(np.broadcast_to(jl, (*chi.shape, ell.size))[mask]).all():
        raise ValueError("bessel must be finite on support")
    # Preserve a shared (1,X,L) table. Radial weights already vanish off support;
    # sanitize nonfinite inactive Bessel values so 0*NaN cannot poison gradients.
    jl = np.where(np.isfinite(jl), jl, 0.0).astype(np.float64)
    normalization = _host_array(radial_normalization, "radial_normalization")
    if (
        normalization.shape != ()
        or not np.issubdtype(normalization.dtype, np.number)
        or np.iscomplexobj(normalization)
        or not np.isfinite(normalization)
        or normalization <= 0
    ):
        raise ValueError("radial_normalization must be a finite positive scalar")
    radial_weights = wx * b * delta * normalization
    weighted_k = (2.0 / np.pi) * wk * k**2
    # Device placement is explicit and outside transformed numerical kernels.
    return jax.device_put(
        FixedClusteringGrid(
            z.copy(), radial_weights.copy(), jl.copy(), weighted_k.copy(), ell.copy()
        ),
        device,
    )


def validate_gaussian_parameters(parameters):
    """Host check for (...,3) finite amplitude/mean/width with positive width.

    Amplitude and mean priors belong to the caller; no positivity prior for
    amplitude or mean is silently imposed. This check is not run inside grad.
    """
    p = _host_array(parameters, "validate_gaussian_parameters")
    if (
        p.ndim < 1
        or p.shape[-1] != 3
        or not np.issubdtype(p.dtype, np.floating)
        or not np.isfinite(p).all()
        or np.any(p[..., 2] <= 0)
    ):
        raise ValueError(
            "Gaussian parameters must be finite (...,3) with positive width"
        )


def gaussian_emission(parameters, redshift):
    """The existing Gaussian A*exp(-(z-mean)^2/(2*width^2)); no f argument.

    Width must stay positive in optimization, e.g. by parametrizing log(width).
    Invalid widths yield NaNs instead of silently accepting a negative width.
    """
    parameters = jnp.asarray(parameters)
    if parameters.shape != (3,):
        raise ValueError("parameters must have shape (3,); use vmap for batches")
    if not jnp.issubdtype(parameters.dtype, jnp.floating):
        raise ValueError("parameters must be real floating-point values")
    amplitude, mean, width = parameters
    value = amplitude * jnp.exp(-0.5 * ((redshift - mean) / width) ** 2)
    return jnp.where(width > 0, value, jnp.nan)


def clustering_cl_from_emission(emission, grid: FixedClusteringGrid):
    """Real clustering C_l from arbitrary finite emission samples (K,X).

    delta_l(k) = sum_x weights[k,x]*j_l[k,x,l]*emission[k,x]
    C_l = sum_k (2/pi)*w_k*k^2 * delta_l(k)^2.
    No state mutation, data-dependent indexing, cosmology, I/O or host copies.

    Alternative differentiable emission models can be evaluated on grid.redshift
    inside the caller's transformed function. Their amplitude convention must
    match the explicit preparation normalization. Samples must be finite real
    values everywhere, including sanitized off-support redshifts. Complex
    transfer models and changes in matter/bias/support require a new contract.
    """
    emission = jnp.asarray(emission)
    if emission.shape != grid.redshift.shape or not jnp.issubdtype(
        emission.dtype, jnp.floating
    ):
        raise ValueError(
            "emission must be real floating-point samples with shape (K,X)"
        )
    weighted_emission = emission * grid.radial_weights
    if grid.bessel.shape[0] == 1:
        radial = weighted_emission @ grid.bessel[0]
    else:
        radial = jnp.einsum("kx,kxl->kl", weighted_emission, grid.bessel)
    return jnp.einsum("k,kl->l", grid.k_weights, radial**2)


def gaussian_clustering_cl(parameters, grid: FixedClusteringGrid):
    """Existing Gaussian model as one optional emission family for the kernel."""
    return clustering_cl_from_emission(
        gaussian_emission(parameters, grid.redshift), grid
    )

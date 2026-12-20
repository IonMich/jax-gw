"""Known-noise stationary angular Fisher and a declared common-power model.

The full-channel Fisher includes auto- and cross-channel covariance derivatives.
All public functions are host-side NumPy boundaries. Geometry, detector response,
spectral conventions, sky quadrature, and physical noise remain caller inputs.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


class FullChannelDiagnostics(NamedTuple):
    """Numerical checks retained for every channel-covariance solve."""

    condition_numbers: np.ndarray
    solve_residuals: np.ndarray
    condition_limit: float
    hermitian_relative_tolerance: float
    solve_residual_limit: float


class RetainedCommonPowerModel(NamedTuple):
    """Fixed Fisher projection and common non-monopole variance model."""

    map_scale: float
    retained_basis: np.ndarray
    retained_eigenvalues: np.ndarray
    map_factor: np.ndarray
    signal_covariance: np.ndarray
    signal_eigenvalues: np.ndarray
    prior_bounds: tuple[float, float]
    relative_eigencut: float


class UniformPowerPosterior(NamedTuple):
    """Normalized grid posterior for one nonnegative common variance."""

    q: np.ndarray
    density: np.ndarray
    cdf: np.ndarray
    quantiles_05_50_95: np.ndarray
    mean: float


def _finite_real(value: ArrayLike, name: str) -> np.ndarray:
    value = np.asarray(value)
    if (
        not np.issubdtype(value.dtype, np.number)
        or np.iscomplexobj(value)
        or not np.all(np.isfinite(value))
    ):
        raise ValueError(f"{name} must be finite and real-valued")
    return value.astype(np.float64, copy=False)


def _relative_hermitian_error(matrix: np.ndarray) -> float:
    scale = np.max(np.abs(matrix))
    if scale == 0:
        return 0.0
    return float(np.max(np.abs(matrix - matrix.conj().swapaxes(-1, -2))) / scale)


def known_noise_full_channel_fisher(
    overlap_derivatives: ArrayLike,
    noise_covariance: ArrayLike,
    frequencies_hz: ArrayLike,
    spectral_derivatives: ArrayLike,
    exposure_s: float,
    *,
    condition_limit: float = 1.0e10,
    hermitian_relative_tolerance: float = 1.0e-10,
    solve_residual_limit: float = 1.0e-10,
) -> tuple[np.ndarray, FullChannelDiagnostics]:
    """Return the weak-signal proper-complex Fisher using every channel entry.

    ``overlap_derivatives`` is ``(frequency, parameter, channel, channel)`` and
    ``noise_covariance`` is ``(frequency, channel, channel)``. The derivative of
    the channel covariance is ``spectral_derivatives[f,m] * G[f,m]``; a single
    ``(frequency,)`` spectral shape may be supplied and is shared by all modes.
    Inputs use positive-frequency, one-sided conventions, so the result is

    ``T integral df Re Tr[N^-1 C_,m N^-1 C_,n]``.

    There is no extra one-half for proper-complex Fourier coefficients. Unlike a
    cross-pair-only statistic, diagonal derivatives and all correlated channel
    noise are retained. Every concrete covariance is scaled before validation,
    factorized without a pseudoinverse, and rejected if ill-conditioned.
    """
    g = np.asarray(overlap_derivatives)
    n = np.asarray(noise_covariance)
    f = _finite_real(frequencies_hz, "frequencies_hz")
    if f.ndim != 1 or f.size < 2 or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequencies_hz must be positive and strictly increasing")
    if (
        g.ndim != 4
        or g.shape[0] != f.size
        or g.shape[1] < 1
        or g.shape[2] < 1
        or g.shape[2] != g.shape[3]
        or not np.issubdtype(g.dtype, np.number)
        or not np.all(np.isfinite(g))
    ):
        raise ValueError(
            "overlap_derivatives must be finite numeric (frequency, parameter, channel, channel)"
        )
    if (
        n.shape != (f.size, g.shape[2], g.shape[2])
        or not np.issubdtype(n.dtype, np.number)
        or not np.all(np.isfinite(n))
    ):
        raise ValueError(
            "noise_covariance must be finite numeric (frequency, channel, channel)"
        )
    spectral = _finite_real(spectral_derivatives, "spectral_derivatives")
    if spectral.shape == f.shape:
        spectral = np.broadcast_to(spectral[:, None], g.shape[:2])
    if spectral.shape != g.shape[:2]:
        raise ValueError(
            "spectral_derivatives must have shape (frequency,) or (frequency, parameter)"
        )
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("exposure_s must be finite positive seconds")
    for name, value in (
        ("condition_limit", condition_limit),
        ("hermitian_relative_tolerance", hermitian_relative_tolerance),
        ("solve_residual_limit", solve_residual_limit),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    terms = []
    conditions = []
    residuals = []
    identity = np.eye(g.shape[2])
    for index, (derivatives, covariance) in enumerate(zip(g, n)):
        if _relative_hermitian_error(covariance) > hermitian_relative_tolerance:
            raise ValueError(
                f"noise_covariance is non-Hermitian at frequency index {index}"
            )
        derivative_errors = [
            _relative_hermitian_error(derivative) for derivative in derivatives
        ]
        if max(derivative_errors) > hermitian_relative_tolerance:
            raise ValueError(
                f"overlap_derivatives are non-Hermitian at frequency index {index}"
            )
        covariance = (covariance + covariance.conj().T) / 2
        derivatives = (derivatives + derivatives.conj().swapaxes(-1, -2)) / 2
        scale = float(np.max(np.real(np.diag(covariance))))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"noise_covariance has no positive scale at index {index}")
        scaled_covariance = covariance / scale
        eigenvalues = np.linalg.eigvalsh(scaled_covariance)
        if eigenvalues[0] <= 0:
            raise ValueError(
                f"noise_covariance is not positive definite at index {index}"
            )
        condition = float(eigenvalues[-1] / eigenvalues[0])
        if not np.isfinite(condition) or condition > condition_limit:
            raise ValueError(
                f"noise_covariance condition {condition:.6g} exceeds {condition_limit:.6g} at index {index}"
            )
        try:
            np.linalg.cholesky(scaled_covariance)
            solved_identity = np.linalg.solve(scaled_covariance, identity)
            solved = np.linalg.solve(scaled_covariance, derivatives / scale)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"noise_covariance factorization/solve failed at index {index}"
            ) from error
        residual = float(np.max(np.abs(scaled_covariance @ solved_identity - identity)))
        if residual > solve_residual_limit:
            raise ValueError(
                f"noise_covariance solve residual {residual:.6g} exceeds {solve_residual_limit:.6g} at index {index}"
            )
        trace = np.einsum("mab,nba->mn", solved, solved, optimize=True).real
        terms.append(trace * spectral[index, :, None] * spectral[index, None, :])
        conditions.append(condition)
        residuals.append(residual)

    fisher = float(exposure_s) * np.trapezoid(np.asarray(terms), f, axis=0)
    fisher = (fisher + fisher.T) / 2
    if not np.all(np.isfinite(fisher)):
        raise ValueError("full-channel Fisher result is nonfinite")
    return fisher, FullChannelDiagnostics(
        condition_numbers=np.asarray(conditions),
        solve_residuals=np.asarray(residuals),
        condition_limit=float(condition_limit),
        hermitian_relative_tolerance=float(hermitian_relative_tolerance),
        solve_residual_limit=float(solve_residual_limit),
    )


def prepare_retained_common_power_model(
    fisher: ArrayLike,
    mode_labels: ArrayLike,
    *,
    relative_eigencut: float = 1.0e-10,
    prior_bounds: tuple[float, float] = (0.0, 4.0),
) -> RetainedCommonPowerModel:
    """Fix a Fisher projection and one common variance for non-monopole modes.

    The physical map Fisher is written ``F = a U Lambda U.T`` on eigenmodes
    above the declared relative cutoff, where ``a=Tr(F)/n_mode``. The whitened
    retained observation has noise identity and signal covariance
    ``S = sqrt(Lambda) U.T Pi U sqrt(Lambda)``. ``Pi`` fixes/removes every
    ``ell=0`` label. The parameter is dimensionless ``q=a*C`` with the supplied
    uniform prior. This function neither observes omitted map directions nor
    assigns them zero variance.
    """
    matrix = _finite_real(fisher, "fisher")
    labels = np.asarray(mode_labels)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("fisher must be a nonempty square matrix")
    scale_matrix = float(np.max(np.abs(matrix)))
    if scale_matrix > 0 and np.max(np.abs(matrix - matrix.T)) > 1.0e-10 * scale_matrix:
        raise ValueError("fisher must be symmetric")
    if (
        labels.shape != (matrix.shape[0], 2)
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any(labels[:, 0] < 0)
        or np.any(np.abs(labels[:, 1]) > labels[:, 0])
        or len(np.unique(labels, axis=0)) != len(labels)
    ):
        raise ValueError(
            "mode_labels must be unique integer (ell,m) rows with ell>=0 and abs(m)<=ell"
        )
    if not np.isfinite(relative_eigencut) or not 0 < relative_eigencut < 1:
        raise ValueError("relative_eigencut must lie strictly between zero and one")
    lower, upper = map(float, prior_bounds)
    if not np.isfinite([lower, upper]).all() or lower < 0 or upper <= lower:
        raise ValueError("prior_bounds must be finite with 0 <= lower < upper")
    map_scale = float(np.trace(matrix) / len(matrix))
    if not np.isfinite(map_scale) or map_scale <= 0:
        raise ValueError("fisher must have a finite positive trace")
    eigenvalues, basis = np.linalg.eigh((matrix + matrix.T) / (2 * map_scale))
    tolerance = relative_eigencut * eigenvalues[-1]
    psd_tolerance = 1.0e-12 * max(float(eigenvalues[-1]), 1.0)
    if eigenvalues[0] < -psd_tolerance:
        raise ValueError("fisher has a materially negative eigenvalue")
    keep = eigenvalues > tolerance
    if not np.any(keep):
        raise ValueError("relative_eigencut retains no map directions")
    retained_eigenvalues = eigenvalues[keep]
    retained_basis = basis[:, keep]
    map_factor = np.sqrt(retained_eigenvalues)[:, None] * retained_basis.T
    non_monopole = (labels[:, 0] != 0).astype(np.float64)
    signal_covariance = (map_factor * non_monopole) @ map_factor.T
    signal_covariance = (signal_covariance + signal_covariance.T) / 2
    signal_eigenvalues = np.linalg.eigvalsh(signal_covariance)
    signal_scale = max(float(signal_eigenvalues[-1]), 0.0)
    if signal_eigenvalues[0] < -1.0e-12 * signal_scale:
        raise ValueError("projected signal covariance is not positive semidefinite")
    signal_eigenvalues = np.maximum(signal_eigenvalues, 0)
    return RetainedCommonPowerModel(
        map_scale=map_scale,
        retained_basis=retained_basis,
        retained_eigenvalues=retained_eigenvalues,
        map_factor=map_factor,
        signal_covariance=signal_covariance,
        signal_eigenvalues=signal_eigenvalues,
        prior_bounds=(lower, upper),
        relative_eigencut=float(relative_eigencut),
    )


def uniform_common_power_posterior(
    whitened_observation: ArrayLike,
    signal_covariance: ArrayLike,
    q_grid: ArrayLike,
    prior_bounds: tuple[float, float],
) -> UniformPowerPosterior:
    """Evaluate the exact grid posterior for ``z ~ N(0, I + q S)``.

    This is deliberately specific: ``S`` is a fixed real positive-semidefinite
    covariance, ``q`` is one common nonnegative variance, and its prior is
    uniform on the exact supplied bounds. Projection and whitening must be fixed
    before the observation is inspected.
    """
    z = _finite_real(whitened_observation, "whitened_observation")
    signal = _finite_real(signal_covariance, "signal_covariance")
    q = _finite_real(q_grid, "q_grid")
    lower, upper = map(float, prior_bounds)
    if z.ndim != 1 or z.size < 1:
        raise ValueError("whitened_observation must be a nonempty vector")
    if signal.shape != (z.size, z.size):
        raise ValueError("signal_covariance must match the observation dimension")
    signal_scale = float(np.max(np.abs(signal)))
    if signal_scale > 0 and np.max(np.abs(signal - signal.T)) > 1.0e-10 * signal_scale:
        raise ValueError("signal_covariance must be symmetric")
    if (
        q.ndim != 1
        or q.size < 2
        or np.any(np.diff(q) <= 0)
        or not np.isfinite([lower, upper]).all()
        or lower < 0
        or upper <= lower
        or q[0] != lower
        or q[-1] != upper
    ):
        raise ValueError(
            "q_grid must increase across the exact nonnegative prior_bounds"
        )
    eigenvalues, rotation = np.linalg.eigh(signal)
    covariance_scale = float(np.max(np.abs(signal)))
    tolerance = 1.0e-12 * covariance_scale
    if eigenvalues[0] < -tolerance:
        raise ValueError("signal_covariance must be positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0)
    rotated = rotation.T @ z
    variance = 1.0 + q[:, None] * eigenvalues[None, :]
    log_density = -0.5 * np.sum(
        np.log(variance) + rotated[None, :] ** 2 / variance, axis=1
    )
    density = np.exp(log_density - np.max(log_density))
    increments = np.diff(q) * (density[:-1] + density[1:]) / 2
    normalization = float(np.sum(increments))
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("posterior normalization is not finite and positive")
    density /= normalization
    cdf = np.concatenate(([0.0], np.cumsum(increments) / normalization))
    cdf[-1] = 1.0
    quantiles = np.interp([0.05, 0.5, 0.95], cdf, q)
    mean = float(np.trapezoid(q * density, q))
    return UniformPowerPosterior(q, density, cdf, quantiles, mean)

"""Host-side rank and sensitivity diagnostics for correlated channel networks.

The routines in this module deliberately use NumPy ``complex128`` linear
algebra.  Numerical rank selection is a diagnostic operation and is not a JAX
differentiation boundary.  Link values are ordered physical measurements,
while channel names (if any) are irrelevant to every calculation here.

For channel coefficients ``G[f, channel, link]`` and positive-definite link
noise ``N[f, link, link]``, let ``N = L L^dagger`` be a Cholesky factorization.
The SVD is applied to ``G L``, rather than to ``G N G^dagger``.  This avoids
squaring its condition number and keeps response and noise rank selection
together.  The returned projector acts on Cholesky-whitened link data.
"""

from typing import NamedTuple, Optional

import numpy as np


class NetworkAnalysis(NamedTuple):
    """Full correlated-channel sensitivity and rank diagnostics.

    ``selected_basis[f, :rank[f]]`` maps the original channel vector to
    independent unit-noise channels.  Remaining padded rows are zero.
    ``projector`` is the basis-invariant row-space projector of ``G L`` in
    whitened link coordinates.  ``channel_response`` and ``selected_response``
    are ``None`` when the analysis starts from an already averaged link signal
    Gram matrix.
    """

    channel_covariance: np.ndarray
    channel_noise_eigenvalues: np.ndarray
    channel_response: Optional[np.ndarray]
    channel_signal_gram: np.ndarray
    rank: np.ndarray
    singular_values: np.ndarray
    cutoff: np.ndarray
    selected_basis: np.ndarray
    selected_response: Optional[np.ndarray]
    projector: np.ndarray
    information: np.ndarray
    strain_asd: np.ndarray
    link_noise_factor: np.ndarray
    rtol: float


class NuisanceNullSpace(NamedTuple):
    """Noise-whitened left-null space of a primitive nuisance transfer."""

    basis: np.ndarray
    projector: np.ndarray
    nuisance_rank: np.ndarray
    retained_rank: np.ndarray
    singular_values: np.ndarray
    cutoff: np.ndarray
    residual: np.ndarray
    link_noise_factor: np.ndarray
    rtol: float


def _complex_array(value, name):
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must be numeric")
    result = np.asarray(array, dtype=np.complex128)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _relative_tolerance(rtol, rows, columns):
    if rtol is None:
        return float(max(rows, columns) * np.finfo(np.float64).eps)
    value = float(rtol)
    if not np.isfinite(value) or value < 0.0 or value >= 1.0:
        raise ValueError("rtol must be finite and satisfy 0 <= rtol < 1")
    return value


def _link_covariance(value, n_frequency, n_link):
    if value is None:
        covariance = np.broadcast_to(
            np.eye(n_link, dtype=np.complex128),
            (n_frequency, n_link, n_link),
        ).copy()
    else:
        array = _complex_array(value, "link_covariance")
        if array.ndim == 0:
            covariance = np.broadcast_to(
                array * np.eye(n_link, dtype=np.complex128),
                (n_frequency, n_link, n_link),
            ).copy()
        elif array.shape == (n_link, n_link):
            covariance = np.broadcast_to(array, (n_frequency, n_link, n_link)).copy()
        elif array.shape == (n_frequency, n_link, n_link):
            covariance = array.copy()
        else:
            raise ValueError("link_covariance must be a scalar, (L,L), or (F,L,L)")

    factors = np.empty_like(covariance)
    for frequency in range(n_frequency):
        matrix = covariance[frequency]
        scale = float(np.max(np.abs(matrix)))
        if scale == 0.0:
            raise ValueError("link_covariance must be positive definite")
        hermitian_error = float(np.max(np.abs(matrix - matrix.conj().T)))
        if hermitian_error > 1e-12 * scale:
            raise ValueError("link_covariance must be Hermitian")
        # Scaling makes the Cholesky check reliable for physical PSDs around
        # 1e-40 just as it is for dimensionless unit covariance.
        hermitian = 0.5 * (matrix + matrix.conj().T)
        try:
            factors[frequency] = np.linalg.cholesky(hermitian / scale) * np.sqrt(scale)
        except np.linalg.LinAlgError as error:
            raise ValueError("link_covariance must be positive definite") from error
        covariance[frequency] = hermitian
    return covariance, factors


def _channel_subspace(coefficients, link_covariance, rtol):
    coefficients = _complex_array(coefficients, "coefficients")
    if coefficients.ndim != 3:
        raise ValueError("coefficients must have shape (F,C,L)")
    n_frequency, n_channel, n_link = coefficients.shape
    if n_frequency == 0 or n_channel == 0 or n_link == 0:
        raise ValueError("coefficients axes must be nonempty")
    covariance, factors = _link_covariance(link_covariance, n_frequency, n_link)
    tolerance = _relative_tolerance(rtol, n_channel, n_link)
    n_singular = min(n_channel, n_link)

    channel_covariance = np.empty(
        (n_frequency, n_channel, n_channel), dtype=np.complex128
    )
    eigenvalues = np.empty((n_frequency, n_channel), dtype=np.float64)
    ranks = np.empty(n_frequency, dtype=np.int64)
    singular_values = np.empty((n_frequency, n_singular), dtype=np.float64)
    cutoffs = np.empty(n_frequency, dtype=np.float64)
    selected_basis = np.zeros((n_frequency, n_singular, n_channel), dtype=np.complex128)
    projectors = np.zeros((n_frequency, n_link, n_link), dtype=np.complex128)

    for frequency in range(n_frequency):
        generator = coefficients[frequency] @ factors[frequency]
        left, spectrum, right_h = np.linalg.svd(generator, full_matrices=False)
        cutoff = tolerance * (spectrum[0] if spectrum.size else 0.0)
        rank = int(np.count_nonzero(spectrum > cutoff))
        channel_covariance[frequency] = generator @ generator.conj().T
        eigenvalues[frequency] = np.linalg.eigvalsh(channel_covariance[frequency])
        ranks[frequency] = rank
        singular_values[frequency] = spectrum
        cutoffs[frequency] = cutoff
        if rank:
            selected_basis[frequency, :rank] = (
                left[:, :rank].conj().T / spectrum[:rank, None]
            )
            rows = right_h[:rank]
            projectors[frequency] = rows.conj().T @ rows

    return (
        coefficients,
        covariance,
        factors,
        tolerance,
        channel_covariance,
        eigenvalues,
        ranks,
        singular_values,
        cutoffs,
        selected_basis,
        projectors,
    )


def _finish_analysis(
    subspace,
    channel_response,
    channel_signal_gram,
    selected_response,
    sky_weights=None,
    polarization_average=None,
):
    (
        _coefficients,
        _covariance,
        factors,
        tolerance,
        channel_covariance,
        eigenvalues,
        ranks,
        singular_values,
        cutoffs,
        selected_basis,
        projectors,
    ) = subspace
    n_frequency = channel_covariance.shape[0]
    information = np.zeros(n_frequency, dtype=np.float64)
    for frequency, rank in enumerate(ranks):
        if rank and selected_response is not None:
            # Square only after both the physical channel combination and the
            # covariance whitening.  This order is essential for DFI signals
            # whose O(f) link responses cancel to an O(f^3) channel response.
            amplitudes = selected_response[frequency, :rank]
            information[frequency] = float(
                polarization_average
                * np.einsum(
                    "s,rsp,rsp->",
                    sky_weights,
                    amplitudes,
                    amplitudes.conj(),
                    optimize=True,
                ).real
            )
        elif rank:
            transform = selected_basis[frequency, :rank]
            whitened_signal = (
                transform @ channel_signal_gram[frequency] @ transform.conj().T
            )
            value = float(np.trace(whitened_signal).real)
            scale = float(np.max(np.abs(whitened_signal)))
            if value < 0.0 and abs(value) <= 1e-12 * scale:
                value = 0.0
            if value < 0.0:
                raise ValueError(
                    "link signal Gram matrix must be positive semidefinite"
                )
            information[frequency] = value
    strain_asd = np.full(n_frequency, np.inf, dtype=np.float64)
    positive = information > 0.0
    strain_asd[positive] = 1.0 / np.sqrt(information[positive])
    return NetworkAnalysis(
        channel_covariance=channel_covariance,
        channel_noise_eigenvalues=eigenvalues,
        channel_response=channel_response,
        channel_signal_gram=channel_signal_gram,
        rank=ranks,
        singular_values=singular_values,
        cutoff=cutoffs,
        selected_basis=selected_basis,
        selected_response=selected_response,
        projector=projectors,
        information=information,
        strain_asd=strain_asd,
        link_noise_factor=factors,
        rtol=tolerance,
    )


def analyze_network(
    coefficients,
    link_response,
    sky_weights,
    link_covariance=None,
    *,
    polarization_average=0.5,
    rtol=None,
):
    """Analyze deterministic response sensitivity of correlated channels.

    Parameters
    ----------
    coefficients
        Channel generator ``G`` with axes ``[frequency, channel, link]``.
    link_response
        Link response with axes ``[link, sky, frequency, polarization]``.
        Exactly two linear polarizations are required.
    sky_weights
        Nonnegative quadrature weights with sum one.
    link_covariance
        Positive-definite link-noise PSD ``N[f,link,link]``.  ``None`` means
        independent unit-PSD link noise; a positive scalar and an unbatched
        matrix are accepted conveniences.
    polarization_average
        Explicit multiplier on the polarization sum.  The default ``0.5`` is
        the average over polarization angle for unit linear polarization.
    rtol
        Relative SVD cutoff.  A singular value is retained exactly when it is
        greater than ``rtol * largest_singular_value`` at that frequency.

    Returns
    -------
    NetworkAnalysis
        ``information[f] = sum_s w_s * 0.5 * sum_pol r^dagger N^+ r``
        for the default polarization convention, and ``strain_asd`` is its
        reciprocal square root for a unit strain PSD.
    """

    subspace = _channel_subspace(coefficients, link_covariance, rtol)
    coefficients_array = subspace[0]
    n_frequency, n_channel, n_link = coefficients_array.shape
    response = _complex_array(link_response, "link_response")
    if (
        response.ndim != 4
        or response.shape[0] != n_link
        or response.shape[2] != n_frequency
        or response.shape[1] == 0
        or response.shape[3] != 2
    ):
        raise ValueError("link_response must have shape (L,S,F,2)")
    weights = np.asarray(sky_weights, dtype=np.float64)
    if (
        weights.shape != (response.shape[1],)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
        or not np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("sky_weights must be nonnegative, finite, and sum to one")
    average = float(polarization_average)
    if not np.isfinite(average) or average <= 0.0:
        raise ValueError("polarization_average must be finite and positive")

    channel_response = np.einsum(
        "fcl,lsfp->csfp", coefficients_array, response, optimize=True
    )
    # Form the channel response before its Gram matrix.  Contracting a link
    # Gram through G would square first and can lose the small residual of a
    # cancellation-dominated observable.
    channel_signal_gram = np.einsum(
        "s,csfp,dsfp->fcd",
        average * weights,
        channel_response,
        channel_response.conj(),
        optimize=True,
    )
    n_singular = min(n_channel, n_link)
    selected_response = np.zeros(
        (n_frequency, n_singular, response.shape[1], 2), dtype=np.complex128
    )
    for frequency, rank in enumerate(subspace[6]):
        if rank:
            selected_response[frequency, :rank] = (
                subspace[9][frequency, :rank]
                @ channel_response[:, :, frequency, :].reshape(n_channel, -1)
            ).reshape(rank, response.shape[1], 2)
    return _finish_analysis(
        subspace,
        channel_response,
        channel_signal_gram,
        selected_response,
        weights,
        average,
    )


def analyze_network_gram(
    coefficients,
    link_signal_gram,
    link_covariance=None,
    *,
    rtol=None,
):
    """Analyze a network from a pre-averaged link response Gram matrix.

    ``link_signal_gram[f,l,m]`` must already include sky weights and the desired
    polarization factor, for example
    ``0.5 * sum_s w_s sum_pol R[l,s,f,pol] R[m,s,f,pol].conj()``.
    This entry point avoids retaining a large sky-response array.  For a
    cancellation-dominated observable, prefer :func:`analyze_network`: a Gram
    matrix formed from large link responses can lose the small channel signal
    when it is contracted after squaring.
    """

    subspace = _channel_subspace(coefficients, link_covariance, rtol)
    coefficients_array = subspace[0]
    n_frequency, _n_channel, n_link = coefficients_array.shape
    gram = _complex_array(link_signal_gram, "link_signal_gram")
    if gram.shape != (n_frequency, n_link, n_link):
        raise ValueError("link_signal_gram must have shape (F,L,L)")
    for frequency in range(n_frequency):
        scale = float(np.max(np.abs(gram[frequency])))
        error = float(np.max(np.abs(gram[frequency] - gram[frequency].conj().T)))
        if error > 1e-12 * scale:
            raise ValueError("link_signal_gram must be Hermitian")
        if scale and np.min(np.linalg.eigvalsh(gram[frequency] / scale)) < -1e-12:
            raise ValueError("link_signal_gram must be positive semidefinite")
    gram = 0.5 * (gram + np.swapaxes(gram.conj(), -1, -2))
    channel_signal_gram = np.einsum(
        "fcl,flm,fdm->fcd",
        coefficients_array,
        gram,
        coefficients_array.conj(),
        optimize=True,
    )
    return _finish_analysis(subspace, None, channel_signal_gram, None)


def noise_whitened_left_nullspace(
    nuisance_transfer,
    link_covariance=None,
    *,
    rtol=None,
):
    """Return all noise-whitened link combinations that cancel nuisances.

    ``nuisance_transfer`` has axes ``[frequency, link, primitive]``.  If
    ``N=L L^dagger``, the SVD is taken of ``L^-1 B``.  The first
    ``retained_rank[f]`` rows of ``basis[f]`` obey ``basis @ B = 0`` and have
    identity noise covariance.  Padded rows are zero.  ``projector`` acts on
    Cholesky-whitened link data, in the same coordinates as the projector from
    :func:`analyze_network`, so the two can be compared for completeness.
    """

    transfer = _complex_array(nuisance_transfer, "nuisance_transfer")
    if transfer.ndim != 3:
        raise ValueError("nuisance_transfer must have shape (F,L,P)")
    n_frequency, n_link, n_primitive = transfer.shape
    if n_frequency == 0 or n_link == 0 or n_primitive == 0:
        raise ValueError("nuisance_transfer axes must be nonempty")
    _covariance, factors = _link_covariance(link_covariance, n_frequency, n_link)
    tolerance = _relative_tolerance(rtol, n_link, n_primitive)
    n_singular = min(n_link, n_primitive)
    basis = np.zeros((n_frequency, n_link, n_link), dtype=np.complex128)
    projector = np.zeros_like(basis)
    nuisance_rank = np.empty(n_frequency, dtype=np.int64)
    retained_rank = np.empty(n_frequency, dtype=np.int64)
    singular_values = np.empty((n_frequency, n_singular), dtype=np.float64)
    cutoff = np.empty(n_frequency, dtype=np.float64)
    residual = np.zeros((n_frequency, n_link, n_primitive), dtype=np.complex128)

    for frequency in range(n_frequency):
        whitened = np.linalg.solve(factors[frequency], transfer[frequency])
        left, spectrum, _right_h = np.linalg.svd(whitened, full_matrices=True)
        threshold = tolerance * (spectrum[0] if spectrum.size else 0.0)
        rank = int(np.count_nonzero(spectrum > threshold))
        count = n_link - rank
        null_vectors = left[:, rank:]
        physical_basis = np.linalg.solve(factors[frequency].T, null_vectors.conj()).T
        basis[frequency, :count] = physical_basis
        projector[frequency] = null_vectors @ null_vectors.conj().T
        nuisance_rank[frequency] = rank
        retained_rank[frequency] = count
        singular_values[frequency] = spectrum
        cutoff[frequency] = threshold
        residual[frequency, :count] = physical_basis @ transfer[frequency]

    return NuisanceNullSpace(
        basis=basis,
        projector=projector,
        nuisance_rank=nuisance_rank,
        retained_rank=retained_rank,
        singular_values=singular_values,
        cutoff=cutoff,
        residual=residual,
        link_noise_factor=factors,
        rtol=tolerance,
    )

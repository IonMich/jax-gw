"""Host-side validation of externally supplied detector geometry and topology.

Call this boundary before device placement/JIT, and again when external inputs
change. It deliberately synchronizes device arrays if supplied. Numerical
kernels do not call it: dynamic physical parameters must retain their tracers.
"""
import jax
import numpy as np


def validate_detector_inputs(orbits, paths, *, require_equal_pairs=False, rtol=1e-7):
    """Raise ValueError for inputs outside the frozen-node response contract.

    Positions are finite real arrays (N_nodes, 3, N_times), in AU. All nodes
    must be distinct at each sample because the response evaluates every link.
    Paths are integer arrays (N_paths, N_depth >= 2) in reception-to-emission
    order. Adjacent nodes must differ; all labels must be in range.

    If require_equal_pairs is true, adjacent path pairs must have equal total
    lengths at every sample, with a relative tolerance and zero absolute
    tolerance. The default permits rounding in AU-scale float64 positions.
    Equality here does not establish that paths share a physical receiver.

    This function is not differentiable or JIT-able. Validate concrete input
    data, then keep dynamic geometry within a valid domain in your model.
    """
    try:
        positions, nodes = np.asarray(orbits), np.asarray(paths)
    except jax.errors.TracerArrayConversionError as error:
        raise TypeError(
            "validate_detector_inputs is a host boundary; call it before jit/grad"
        ) from error
    if (
        positions.ndim != 3
        or positions.shape[0] < 2
        or positions.shape[1] != 3
        or positions.shape[2] < 1
    ):
        raise ValueError("orbits must have shape (N_nodes >= 2, 3, N_times >= 1)")
    if (
        not np.issubdtype(positions.dtype, np.floating)
        or not np.isfinite(positions).all()
    ):
        raise ValueError("orbits must contain finite real floating-point positions")
    if nodes.ndim != 2 or nodes.shape[0] < 1 or nodes.shape[1] < 2:
        raise ValueError("paths must have shape (N_paths >= 1, N_depth >= 2)")
    if not np.issubdtype(nodes.dtype, np.integer):
        raise ValueError("path node labels must be integers")
    if np.any(nodes < 0) or np.any(nodes >= positions.shape[0]):
        raise ValueError("path node labels are out of range")
    if np.any(nodes[:, 1:] == nodes[:, :-1]):
        raise ValueError("paths cannot contain self edges")
    for i in range(positions.shape[0]):
        for j in range(i + 1, positions.shape[0]):
            if np.any(np.linalg.norm(positions[i] - positions[j], axis=0) == 0):
                raise ValueError(
                    "distinct nodes must have nonzero separation at every sample"
                )
    if require_equal_pairs:
        if nodes.shape[0] % 2:
            raise ValueError("differential response requires an even number of paths")
        segments = positions[nodes[:, :-1]] - positions[nodes[:, 1:]]
        totals = np.linalg.norm(segments, axis=2).sum(axis=1)
        if not np.allclose(totals[::2], totals[1::2], rtol=rtol, atol=0):
            raise ValueError(
                "differential strain requires equal total lengths in each path pair"
            )

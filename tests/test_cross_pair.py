from pathlib import Path
import os
import subprocess
import sys

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jax_gw.pipes.cross_pair import (  # noqa: E402
    cross_pair_fisher,
    cross_pair_fisher_core,
    cross_pair_trace_summary,
    cross_pair_trace_summary_core,
    prepare_full_real_mode_groups,
    validate_cross_pair_inputs,
)


FIXTURE = Path(__file__).parent / "fixtures" / "bbo_cross_pair_reference.npz"
EXPOSURE_S = 4.0 * 365.25 * 86400.0


def _small_valid_inputs():
    freqs = jnp.geomspace(0.2, 1.7, 17)
    phase = 0.3 * freqs
    g_modes = jnp.stack(
        [
            (1.0 + 0.2 * freqs) * jnp.exp(1j * phase),
            (0.4 - 0.1 * freqs) * jnp.exp(-0.7j * phase),
        ],
        axis=-1,
    )[None, ...]
    psd_a = (1.3 + 0.2 * freqs)[None, :]
    psd_b = (0.8 + 0.1 * freqs**2)[None, :]
    exposure = jnp.array([12.5])
    shape = (freqs / 0.5) ** -0.4
    return g_modes, psd_a, psd_b, freqs, exposure, shape


def test_independent_static_bbo_reference_matrix():
    with np.load(FIXTURE) as reference:
        freqs = reference["f"]
        psd = reference["P"][None, :]
        g_modes = reference["G"][0, 1][None, ...]
        expected = reference["Fcross"]
        spectral_shape = (freqs / 0.1) ** -2.3

    actual = np.asarray(
        cross_pair_fisher(
            g_modes,
            psd,
            psd,
            freqs,
            np.array([EXPOSURE_S]),
            spectral_shape,
        )
    )
    scale = np.max(np.abs(expected))
    assert np.max(np.abs(actual - expected)) / scale < 5e-12


def test_flat_band_normalization_detects_factor_of_two():
    freqs = np.array([0.2, 0.9, 1.6])
    actual = cross_pair_fisher(
        np.ones((1, 3, 1), dtype=np.complex128),
        np.ones((1, 3)),
        np.ones((1, 3)),
        freqs,
        np.array([4.0 / 3.0]),
        np.ones(3),
    )
    assert np.asarray(actual)[0, 0] == pytest.approx(56.0 / 15.0)


def test_jit_matches_validated_wrapper():
    args = _small_valid_inputs()
    eager = cross_pair_fisher(*args)
    compiled = jax.jit(cross_pair_fisher_core)(*args)
    np.testing.assert_allclose(compiled, eager, rtol=2e-13, atol=2e-13)


def test_spectral_index_autodiff_matches_centered_finite_difference():
    g_modes, psd_a, psd_b, freqs, exposure, _ = _small_valid_inputs()

    def objective(alpha):
        fisher = cross_pair_fisher_core(
            g_modes,
            psd_a,
            psd_b,
            freqs,
            exposure,
            (freqs / 0.5) ** alpha,
        )
        return jnp.log(jnp.trace(fisher))

    alpha = -0.37
    autodiff = float(jax.jit(jax.grad(objective))(alpha))
    step = 2e-5
    finite_difference = float(
        (objective(alpha + step) - objective(alpha - step)) / (2.0 * step)
    )
    assert autodiff == pytest.approx(finite_difference, rel=3e-8, abs=3e-8)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda x: x.at[3].set(x[2]), "strictly increasing"),
        (lambda x: x.at[0].set(0.0), "positive"),
    ],
)
def test_rejects_invalid_frequency_axis(change, message):
    args = list(_small_valid_inputs())
    args[3] = change(args[3])
    with pytest.raises(ValueError, match=message):
        validate_cross_pair_inputs(*args)


def test_rejects_invalid_psd_exposure_overlap_and_spectral_axes():
    base = list(_small_valid_inputs())
    cases = []
    bad = base.copy()
    bad[1] = bad[1].at[0, 2].set(0.0)
    cases.append(bad)
    bad = base.copy()
    bad[1] = bad[1][:, :-1]
    cases.append(bad)
    bad = base.copy()
    bad[4] = jnp.array([-1.0])
    cases.append(bad)
    bad = base.copy()
    bad[0] = bad[0].at[0, 1, 0].set(jnp.nan)
    cases.append(bad)
    bad = base.copy()
    bad[5] = bad[5][:-1]
    cases.append(bad)
    for args in cases:
        with pytest.raises(ValueError):
            validate_cross_pair_inputs(*args)


def test_validated_wrapper_rejects_jax_tracer():
    args = _small_valid_inputs()
    with pytest.raises(TypeError, match="host boundary"):
        jax.jit(lambda g: cross_pair_fisher(g, *args[1:]))(args[0])


def test_disabled_x64_rejects_physical_psd_and_nonfinite_output():
    script = r"""
import numpy as np
import jax
from jax_gw.pipes.cross_pair import cross_pair_fisher

assert not jax.config.read("jax_enable_x64")
f = np.geomspace(0.01, 10.0, 8)
g = np.ones((1, len(f), 1), dtype=np.complex128)
physical_psd = 4.0 / (5.0e7)**2 * (
    2.0e-34 + 9.0e-34 / (2.0 * np.pi * f)**4
)
try:
    cross_pair_fisher(g, physical_psd[None], physical_psd[None], f,
                      np.array([1.0]), np.ones_like(f))
except ValueError as error:
    assert "finite positive psd_a * psd_b" in str(error)
    assert "jax_enable_x64" in str(error)
else:
    raise AssertionError("float32 physical-PSD loss was not rejected")

moderate_psd = np.full((1, len(f)), 1.0e-10)
try:
    cross_pair_fisher(g, moderate_psd, moderate_psd, f,
                      np.array([1.0e20]), np.ones_like(f))
except ValueError as error:
    assert "nonfinite Fisher matrix" in str(error)
    assert "jax_enable_x64" in str(error)
else:
    raise AssertionError("float32 Fisher overflow was not rejected")
"""
    environment = os.environ.copy()
    environment["JAX_ENABLE_X64"] = "false"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_complete_real_mode_trace_summary_and_jit_core():
    labels = np.array(
        [[2, 1], [0, 0], [1, -1], [2, -2], [1, 1], [2, 0], [1, 0], [2, 2], [2, -1]]
    )
    diagonal = jnp.arange(1.0, 10.0)
    fisher = jnp.diag(diagonal)
    summary = cross_pair_trace_summary(fisher, labels)
    ell, groups = prepare_full_real_mode_groups(labels, len(labels))
    compiled = jax.jit(cross_pair_trace_summary_core)(fisher, ell, groups)
    np.testing.assert_array_equal(summary.ell, [0, 1, 2])
    np.testing.assert_array_equal(summary.mode_count, [1, 3, 5])
    np.testing.assert_allclose(
        summary.fisher_trace, [2.0, 3.0 + 5.0 + 7.0, 1.0 + 4.0 + 6.0 + 8.0 + 9.0]
    )
    np.testing.assert_allclose(compiled.noise_ell, summary.noise_ell)


@pytest.mark.parametrize(
    "labels",
    [
        [[0, 0], [1, -1], [1, 0]],
        [[0, 0], [1, -1], [1, -1]],
        [[0, 0], [1, -1.0], [1, 1.0]],
    ],
)
def test_trace_summary_rejects_incomplete_duplicate_or_noninteger_modes(labels):
    with pytest.raises(ValueError):
        cross_pair_trace_summary(np.eye(3), labels)


def test_trace_summary_rejects_nonsymmetric_matrix():
    fisher = np.eye(4)
    fisher[0, 1] = 0.1
    labels = [[0, 0], [1, -1], [1, 0], [1, 1]]
    with pytest.raises(ValueError, match="symmetric"):
        cross_pair_trace_summary(fisher, labels)

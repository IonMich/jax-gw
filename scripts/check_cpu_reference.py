"""Bounded CPU response check using independent numerical ray integration.

This is a synthetic reference check, not a replay of the thesis results.
Tested with Python 3.12.9, JAX/JAXlib 0.11.1, NumPy 2.5.3, SciPy 1.18.1.
From the repository root, prepare an isolated environment with:

    uv init --bare --no-workspace --python 3.12 ../jax-gw-cpu-env
    uv add --project ../jax-gw-cpu-env 'jax==0.11.1' 'jaxlib==0.11.1' \
        'numpy==2.5.3' 'scipy==1.18.1'
    JAX_PLATFORMS=cpu PYTHONPATH=src uv run --project ../jax-gw-cpu-env \
        scripts/check_cpu_reference.py

The script prints JSON and exits nonzero if a reference tolerance fails.
"""
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import jax
import jax.numpy as jnp
import numpy as np
import jax_gw
from scipy.integrate import simpson
from scipy.special import sph_harm_y

from jax_gw.detector.orbits import flatten_pairs, get_arm_lengths, get_separations
from jax_gw.detector.overlap import unpolarized_cross_overlap
from jax_gw.detector.pixel import get_directional_basis, get_sph_harm_values
from jax_gw.detector.response import (
    response_pipe,
    get_path_response,
    get_differential_strain_response,
)

jax.config.update("jax_enable_x64", True)
# The repository uses a rounded speed of light in AU/s, so the reference
# uses its documented physical unit convention rather than testing that rounding.
C = 0.0020039888
L = 4.0 / 149597871.0
freqs = np.array([0.0, 10.0, 100.0, 500.0, 25000.0])
theta, phi = np.meshgrid(
    np.linspace(0.07, np.pi - 0.07, 9),
    np.linspace(0, 2 * np.pi, 12, endpoint=False),
    indexing="ij",
)
theta, phi = theta.ravel(), phi.ravel()
k = -np.array(
    [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
).T
u = np.array(
    [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)]
).T
v = np.array([-np.sin(phi), np.cos(phi), np.zeros_like(phi)]).T
polarization = np.stack(
    [
        np.einsum("si,sj->sij", u, u) - np.einsum("si,sj->sij", v, v),
        np.einsum("si,sj->sij", u, v) + np.einsum("si,sj->sij", v, u),
    ],
    axis=-1,
)
sky_basis = get_directional_basis(jnp.asarray(theta), jnp.asarray(phi))


def response(orbits):
    arms = flatten_pairs(get_separations(jnp.asarray(orbits)))
    arm_lengths = get_arm_lengths(arms)
    response, _ = response_pipe(jnp.asarray(orbits), jnp.asarray(freqs), sky_basis)
    path_response, distances = get_path_response(
        jnp.array([[0, 1, 0], [0, 2, 0]]), jnp.asarray(freqs), arm_lengths, response
    )
    return np.asarray(get_differential_strain_response(path_response, 0, 1, distances))


def quadrature(orbits):
    """Integrate h along incoming/outgoing rays arriving at beam splitter t=0.

    Integral variable is lookback distance s, in AU, from arrival at t=0.
    Incoming: 0<=s<=L, position r0+s*a.
    Outgoing: L<=s<=2L, position r0+(2L-s)*a.
    Polarization contraction is n_i n_j e_ij. Divide summed timing delay
    by 2L/c to get strain, with the 1/2 metric-perturbation prefactor.
    """
    result = np.zeros((orbits.shape[-1], len(theta), len(freqs), 2), complex)
    samples = 257
    for t in range(orbits.shape[-1]):
        base = orbits[0, :, t]
        for arm, sign in [(1, 1), (2, -1)]:
            delta = orbits[arm, :, t] - base
            length = np.linalg.norm(delta)
            a = delta / length
            contraction = np.einsum("i,j,sijp->sp", a, a, polarization)
            s = np.linspace(0, length, samples)
            inbound_position = base + s[:, None] * a
            outbound_position = base + (length - s[:, None]) * a
            inbound_phase = (s[None, :] + k @ inbound_position.T) / C
            outbound_phase = (length + s[None, :] + k @ outbound_position.T) / C
            for f_idx, f in enumerate(freqs):
                integral = simpson(
                    np.exp(-2j * np.pi * f * inbound_phase), x=s, axis=-1
                ) + simpson(np.exp(-2j * np.pi * f * outbound_phase), x=s, axis=-1)
                result[t, :, f_idx, :] += (
                    sign * contraction * integral[:, None] / (4 * length)
                )
    return result


orbits = []
for base, angle in [(np.zeros(3), 0.0), (np.array([1e-5, 7e-6, 4e-6]), 0.43)]:
    positions = []
    for shift in [0.0, 0.27]:
        az = angle + shift
        a = np.array([np.cos(az), np.sin(az), 0.0])
        b = np.array([-np.sin(az), np.cos(az), 0.0])
        positions.append(np.stack([base, base + L * a, base + L * b]))
    orbits.append(np.stack(positions, axis=-1))
actual = [response(o) for o in orbits]
reference = [quadrature(o) for o in orbits]
response_error = max(float(np.max(np.abs(a - b))) for a, b in zip(actual, reference))
np.testing.assert_allclose(actual, reference, atol=2e-10, rtol=2e-10)
actual_overlap = np.asarray(unpolarized_cross_overlap(*actual))
reference_overlap = 0.5 * np.einsum("...p,...p->...", reference[0], reference[1].conj())
overlap_error = float(np.max(np.abs(actual_overlap - reference_overlap)))
np.testing.assert_allclose(actual_overlap, reference_overlap, atol=2e-10, rtol=2e-10)

harmonic_theta = np.linspace(0, np.pi, 9)
harmonic_phi = np.linspace(0, 2 * np.pi, 12, endpoint=False)
actual_harmonics = np.asarray(
    get_sph_harm_values(4, jnp.asarray(harmonic_theta), jnp.asarray(harmonic_phi))
)
expected_harmonics = np.stack(
    [
        np.stack(
            [
                sph_harm_y(
                    ell, m, harmonic_theta[:, None], harmonic_phi[None, :]
                ).ravel()
                for m in range(5)
            ]
        )
        for ell in range(5)
    ]
)
harmonic_error = float(np.max(np.abs(actual_harmonics - expected_harmonics)))
np.testing.assert_allclose(actual_harmonics, expected_harmonics, atol=1e-14, rtol=1e-14)

# Independent analytic long-wavelength right-angle antenna functions at t=0.
expected_plus = 0.5 * (1 + np.cos(theta) ** 2) * np.cos(2 * phi)
expected_cross = -np.cos(theta) * np.sin(2 * phi)
antenna_expected = np.stack([expected_plus, expected_cross], axis=-1)
antenna_error = float(np.max(np.abs(actual[0][0, :, 0, :] - antenna_expected)))
np.testing.assert_allclose(
    actual[0][0, :, 0, :], antenna_expected, atol=1e-14, rtol=1e-14
)

report = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "base_revision": "b6b570bffa1d4cc61a00cb2344ddabd96cb360ab",
    "package_location": jax_gw.__file__,
    "platform": platform.platform(),
    "python": platform.python_version(),
    "versions": {p: version(p) for p in ["jax", "jaxlib", "numpy", "scipy"]},
    "devices": [str(d) for d in jax.devices()],
    "x64": jax.config.jax_enable_x64,
    "sky_directions": len(theta),
    "detectors": 2,
    "orientations_per_detector": 2,
    "frequencies_hz": freqs.tolist(),
    "quadrature_samples_per_one_way_path": 257,
    "response_complex_values": sum(a.size for a in actual),
    "overlap_complex_values": actual_overlap.size,
    "response_vs_ray_integral_max_abs_error": response_error,
    "overlap_vs_ray_integral_max_abs_error": overlap_error,
    "zero_frequency_antenna_max_abs_error": antenna_error,
    "spherical_harmonics_lmax": 4,
    "spherical_harmonics_sky_points": 108,
    "spherical_harmonics_vs_scipy_max_abs_error": harmonic_error,
    "scope": "Synthetic equal-arm right-angle detectors; no Hanford-Livingston thesis replay, inference, GPU benchmark, noise or cosmological data validation.",
}
print(json.dumps(report, indent=2))

# Bounded cosmology adapter repair

This separate candidate starts from frozen legacy arithmetic repair `b6407ed`.
It establishes one unit boundary for the legacy AGWB adapters: physical Mpc,
Mpc^-1 and Mpc^3 outside jax-cosmo; the library's native h-scaled units inside.
This implements the existing `chi_from_z` Mpc promise and the units used by the
clustering speed-of-light normalization and accepted fixed-grid contract.
It selects no new cosmology, source model, frequency weighting or observable.

## Library contract and conversion

The repository pins `jax-cosmo==0.1.0` in `requirements.txt`; `setup.cfg` permits
later versions. This audit targets the pinned numerical source, also checked
against the primary documentation and the v0.1.0 source tag.

| Quantity | jax-cosmo contract | Adapter's physical-unit contract |
|---|---|---|
| Epoch | Scale factor a | Redshift z; pass a=1/(1+z) |
| Wavenumber | k_h in h/Mpc | k in Mpc^-1; pass k_h=k/h |
| Distance | chi_h in Mpc/h | chi=chi_h/h in Mpc |
| Matter power | P_h in (Mpc/h)^3 | P=P_h/h^3 in Mpc^3 |
| Matter amplitude | sqrt(P_h) | sqrt(P) in Mpc^(3/2) |
| Hubble rate | H_lib in km/s/(Mpc/h) | H=h*H_lib in km/s/Mpc |

The epoch and wavenumber conventions are explicit in the
[power API](https://jax-cosmo.readthedocs.io/en/latest/api/jax_cosmo.power.html).
The power-volume conversion follows from dimensionless k^3 P and the source's
sigma8 normalization, whose radius is in Mpc/h. Both the linear and Halofit paths
use that convention. See the pinned
[power source](https://github.com/DifferentiableUniverseInitiative/jax_cosmo/blob/v0.1.0/jax_cosmo/power.py).
Distance and Hubble units are explicit in the
[background API](https://jax-cosmo.readthedocs.io/en/latest/api/jax_cosmo.background.html)
and pinned [constants](https://github.com/DifferentiableUniverseInitiative/jax_cosmo/blob/v0.1.0/jax_cosmo/constants.py).

## Three demonstrated mismatches

1. **Redshift passed as scale factor.** `get_cosmo_eff` obtains `z_mid` by inverse
   distance interpolation and passes it to `get_deltaM_array`. That function
   previously forwarded z unchanged as the third power argument in both branches.
   The candidate converts to a. In the analytic Einstein-de Sitter growth fixture,
   with h=1 to isolate epoch handling, sqrt(P) is proportional to a. At z=0.25,
   0.5 and 1, old/corrected sqrt(P) is 0.3125, 0.75 and 2; the corresponding power
   ratios are 0.09765625, 0.5625 and 4. These are toy growth ratios, not universal
   corrections to a clustering spectrum. For z>1, the old call also supplies a>1
   outside the library's tabulated past expansion history.

2. **Mpc/h distance returned under an Mpc label.** `chi_from_z` already converted
   z to a correctly, but returned chi_h unchanged. Its callers compare that output
   with `chi_grid=x/k`, construct radial masks and bins, interpolate redshift and
   evaluate shot noise. For h=0.7 the mislabeled distance is 0.7 times physical
   distance. In an Einstein-de Sitter toy with z_max=1, grid points at 1,800 and
   2,200 physical Mpc are wrongly masked out; converting the distance retains
   them. `z_from_chi` automatically uses the corrected physical distance table;
   its interpolation grid is unchanged.

3. **Missing k and power-volume conversions.** For a physical k vector, the old
   power call sampled h*k rather than k physically, then treated the returned
   h-scaled power as physical power. The candidate passes k/h and divides P by
   h^3 before taking its square root. To isolate units from growth, use the
   synthetic time-independent spectrum P_h=1+(k_h/0.1)^2 in (Mpc/h)^3. At h=0.7
   and k=0.07 Mpc^-1, the old numeric P is 1.49 and corrected P is
   5.830903790087465 Mpc^3, giving old/corrected=0.255535. The ratio depends on
   the spectrum; it is not a universal h^3 correction when the k argument also
   changes. The volume conversion alone contributes h^3 to old/corrected P.

The native power functions squeeze singleton axes. The adapter now restores its
documented (K,Z) shape for K=1 or Z=1 and rejects empty or multidimensional input
vectors. This is part of retaining the adapter's array contract while correcting
its coordinates. Scalars become one-element vectors. Numerical domain conditions
such as positive h and model-valid k remain caller responsibilities.

Independent review found that frozen revision `14916f9` did not satisfy the Z=1
Halofit case: the library squeezes its intermediate linear power to (K,), which
broadcasts with column-shaped k into (K,K) before the final reshape. The follow-up
repair passes one-dimensional k for a single epoch and retains column-shaped k
for multiple epochs. Tests now exercise exact pinned library numerical bodies
for both branches and K/Z shapes (1,1), (1,3), (2,1), (2,3), and (3,2), comparing
every cell against an independent scalar library call. The previous mock only
represented the final squeeze and therefore missed this intermediate broadcast.

## Important counterexamples and limits

Consistently using k_h=k/h, chi_h=h*chi and P_h=h^3*P preserves both k*chi and
k^3*P. Thus h-scaled units are not inherently wrong; mixing them across an
explicit physical-unit boundary is the defect. At h=1 unit-conversion tests
alone cannot reveal it. A test where z=(sqrt(5)-1)/2 also hides the epoch error,
because z=1/(1+z) at that point.

The library's Hubble function returns 100 at a=1 in its native units, or
70 km/s/Mpc for h=0.7 after conversion. No active call to that function appears
in this legacy AGWB path. The old CLASS Hubble helper is commented out. The
already accepted `rho_crit` SI repair is unchanged; this audit does not invent
another active Hubble arithmetic bug.

The existing nonlinear default remains `Halofit`; the linear fallback and all
numeric CLI defaults are unchanged. The CLI's k help text now states Mpc^-1.
Callers that previously supplied native h-scaled arrays must convert them before
using this explicitly physical interface. No historical input convention or
executed figure is inferred here.

The library caches background tables on its cosmology object. The adapter tests
with mock functions establish JIT and local derivative behavior only. They do
not establish arbitrary cosmology gradients through cache mutation. Finite
distance/interpolation tables, sparse support, full-driver arguments and state,
emission units and frequency weighting, calibration and physical grid convergence
remain separate limitations. No GPU or full-inference result is claimed.

## Reproduction

Run the new adapter tests and existing suite in the previous isolated environment:

```sh
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../execution-env pytest -q --override-ini addopts=''
```

The separate evidence packet in `outputs/agwb-cosmology` includes baseline
failures, repaired results, a numerical audit runner, exact source hashes and
environment files. The runner uses exact selected jax-cosmo 0.1.0 numerical
definitions with their original JAX integration and interpolation functions.
It bypasses package initializers because the isolated environment lacks the
legacy `pkg_resources` import. It does not substitute arithmetic or run the
full legacy driver. Analytic/mock checks are labeled separately from those
pinned-library numerical checks in the results.

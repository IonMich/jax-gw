# Fixed-grid Gaussian clustering candidate

The fixed-grid candidate was frozen at `d3e31b3` on top of detector repair
`588713a`, with the original `signal/agwb.py`, detector kernels and detector
benchmark unchanged at that revision. A subsequent, separate legacy arithmetic
repair is documented in [LEGACY_ARITHMETIC.md](LEGACY_ARITHMETIC.md); it leaves
the fixed-grid kernel unchanged. The
new module `jax_gw.signal.fixed_grid` separates host preparation from a pure JAX
clustering calculation, differentiable in the existing Gaussian amplitude,
mean redshift and width. It does not import `jax_cosmo`, FITS, SciPy, argparse,
or the monolithic AGWB driver.

The Gaussian is a bounded derivative-test case, not a selected research goal.
`clustering_cl_from_emission(samples, grid)` accepts any finite real `(K,X)`
emission array. A different JAX emission function can be evaluated on
`grid.redshift` inside a transformed prediction and passed to that contraction;
the Gaussian wrapper is only one such function. Tests also exercise an
exponential emission model with its own derivative. No old figure, reference
frequency or Gaussian population fit is chosen as the project destination.
The separate photon-path/LISA work does not depend on adopting this AGWB model.

## Mathematical contract: explicit weighted emission

For parameters `p = (A0, mean_z, width)`, the emission function is exactly

\[
A_p(z)=A_0\exp\left[-\frac{(z-\mu)^2}{2\sigma^2}\right],\qquad \sigma>0.
\]

With fixed, caller-supplied radial normalization `alpha`, the candidate computes

\[
D_\ell(k)=\alpha\int d\chi\;A_p(z(k,\chi))\,b(k,\chi)\sqrt{P(k,\chi)}j_\ell(k\chi),
\qquad
C_\ell=\frac{2}{\pi}\int dk\; k^2 D_\ell(k)^2.
\]

All arrays are real. This is the dominant clustering term represented by the
legacy code, with fixed cosmology, grids, support, normalization and Bessel
samples. It omits kinematic terms, shot noise and a calibrated likelihood.
The Gaussian parameters may vary; host preparation must be repeated when its
fixed inputs change. There is no mutation of an argument namespace during a
prediction or derivative calculation.

**No frequency convention is silently chosen.** `radial_normalization` is a
required input with no default, and the compiled kernel has no ignored frequency
argument. Its unambiguous input is the weighted radial emission
`W(z) = alpha * A_p(z)`, with units Mpc^-1. Two possible upstream conventions are:

| Meaning of Gaussian amplitude | Normalization needed for a narrowband thesis expression |
|---|---|
| Raw emissivity `A(f,z)`, energy density | `f / (4*pi*rho_c*c_Mpc)` |
| Frequency-weighted emissivity `Q(f,z) = f*A(f,z)`, energy density per second | `1 / (4*pi*rho_c*c_Mpc)` |

The legacy numeric clustering function uses the second normalization, while its
Gaussian docstring and ignored `f` argument do not establish which amplitude
convention was intended. The candidate can reproduce that equation numerically
without claiming the old amplitude is physically calibrated. A band-integrated
observable requires an explicitly defined weighted emission kernel and frequency
correlations; this candidate does not silently integrate narrowband spectra.
The user is reviewing that observable choice separately.

This factorization also fixes the matter/bias response and its real separable
unequal-time prescription: expanding the squared radial integral pairs the
provided `sqrt(P(k,chi))` factors at two distances. A nonseparable unequal-time
covariance, complex transfer model, changing cosmology, moving support or
additional kinematic terms needs an extended numerical contract. Exchanging a
Gaussian for another emission family alone does not implement those changes.

## Units and shapes at preparation

| Input | Shape | Contract |
|---|---|---|
| `k` | `(K,)` | Mpc^-1, finite, nonnegative, strictly increasing |
| `chi` | `(K,X)` | Mpc, finite, nonnegative, strictly increasing along X |
| `redshift` | `(K,X)` | Dimensionless, finite and nonnegative on fixed support |
| `bias` | `(K,X)` | Dimensionless, finite real values on support |
| `matter_amplitude` | `(K,X)` | **sqrt(P)** in Mpc^(3/2), finite and nonnegative on support |
| `bessel` | `(1,X,L)` or `(K,X,L)` | Dimensionless real j_l samples, finite on support |
| `multipoles` | `(L,)` | Increasing nonnegative integer labels |
| `support_mask` | `(K,X)` | Optional fixed boolean support; false samples contribute zero |
| `radial_normalization` | scalar | Positive finite value, units `(amplitude_unit * Mpc)^-1` |
| Gaussian parameters | `(3,)` | Amplitude, dimensionless mean z, dimensionless positive width |
| Result | `(L,)` | Dimensionless clustering C_l, conditional on the unit contract |

Use `vmap` for parameter batches. The API does not convert Mpc/h to Mpc, matter
power to its square root, redshift to scale factor, or astrophysical units. Those
are explicit upstream responsibilities. `validate_gaussian_parameters` is a
host check; a positive-width parametrization must retain that domain while
optimizing. Amplitude/mean priors are not silently imposed.

Prepared data is an immutable named tuple of array leaves. It contains sanitized
redshifts, `(K,X)` radial weights, the original compact/shared Bessel table,
weighted k quadrature and multipole labels. In the nonrectangular `chi=x/k`
layout, the Bessel table depends only on x and is retained as `(1,X,L)`. The
compiled radial integral is then a matrix multiplication of weighted Gaussian
samples by the Bessel table. A `(K,X,L)` input uses the corresponding contraction.
This avoids persistently expanding the shared table into a full K-by-X-by-L
operator. It changes factorization, not the integral or its weights.

Host preparation validates support and removes inactive NaNs **before** any
Gaussian or derivative is evaluated. This matters: multiplying a NaN-valued
Gaussian by a zero weight can otherwise poison derivatives. On supported cells,
nonfinite data is rejected rather than silently interpreted as zero. Host NumPy
inputs are copied; mutating them later does not mutate the prepared model.

## Quadrature and legacy compatibility

`paired_simpson_weights` integrates quadratic Lagrange interpolants over pairs
of adjacent intervals on each row. The default `require_odd` requires at least
three **odd** samples in both chi and k, covering every interval.

At the frozen candidate revision, legacy `integrate_vec` drops the final interval
for even sample counts. Reproduce that historical behavior explicitly with
`endpoint_policy="legacy_drop_last"`; the final sample weight is zero on each
even axis. Inputs with only two samples are rejected. Choose odd counts for
full-support paired Simpson integration. Highly uneven sampling can yield
negative quadrature weights; grid convergence remains part of physical accuracy.

The subsequent legacy repair covers all intervals and supports two samples;
it does not change these fixed-grid policies. The compatibility reference in
`scripts/check_fixed_grid.py` explicitly selects the truncated odd prefix before
calling legacy functions, keeping the historical-policy comparison meaningful
with either legacy implementation.

When reproducing the existing sparse grid, construct the fixed dense redshift
array by gathering `z_mid[chi_indices - 1]` on the valid support. The Gaussian
of that gathered redshift is exactly the same as gathering the Gaussian of
`z_mid`. The acceptance script checks this against the actual legacy
`compute_kernel_on_grid` body, then checks the resulting clustering spectrum.
No Boolean filtering, `nonzero()`, digitization or SciPy evaluation occurs inside
the new traced prediction.

## Acceptance evidence and commands

The checks use synthetic fixed functions for redshift and matter response. They
are numerical reference fixtures, not a validated cosmology or population.

- Independent SciPy double integrals with spherical Bessel samples.
- Exact selected legacy function bodies loaded through AST, avoiding unrelated
  import failures. This tests those bodies, not the full original driver.
- Explicit odd-grid and legacy-even-endpoint parity, plus sparse emission gather.
- A separable nonoscillatory Gaussian fixture with an independent erf integral;
  radial refinement demonstrates Simpson convergence.
- A constant-emission, real spherical-Bessel j0 fixture on `chi=x/k`, checked
  against its sine-integral closed form under radial refinement.
- Full C_l Jacobians against central differences of the **independent SciPy
  reference**, forward/reverse-mode agreement, and analytic amplitude derivative
  `dC_l/dA0 = 2*C_l/A0`.
- Real residual-loss gradients, JIT/eager and vmap/loop equality, and host boundary
  tests including tiny amplitude `6e-38` with relative tolerances and zero atol.

Reuse the isolated pinned environment from `EXECUTION.md`; no project dependency
changes are required. From the candidate repository root:

```sh
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../execution-env pytest -q --override-ini addopts=''
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../execution-env scripts/check_fixed_grid.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../execution-env scripts/benchmark_fixed_grid.py \
  --platform cpu --batch 32 --nk 65 --nx 257 --nl 9 --repeats 9 \
  --output fixed-grid-benchmark.json
```

The benchmark runs the acceptance gates before timing, checks the exact measured
shape against eager values/gradients, and records source hashes, revision,
versions, device, prepared-array bytes and raw timing samples. It uses the
existing synchronized timing helper: separate lowering, compilation, first
execution and warm execution; persistent compilation cache disabled; implicit
transfers disallowed in timed calls. Host preparation/placement and synthetic
fixture construction are reported separately. The runtime is already initialized
by the gates; no process-cold or before/after speedup is claimed.

To verify a separately provisioned GPU, run the same commands on a supported JAX
GPU environment, use its backend (e.g. `JAX_PLATFORMS=cuda` for NVIDIA), and set
`--platform gpu`. The benchmark fails if that backend is absent. Require all
reference/Jacobian/transform gates, float64 inputs, GPU result residency, and
synchronized timing, recording driver/plugin versions. This task neither
provisions a GPU nor establishes GPU availability.

## Upstream issues deliberately outside this candidate

The independent theory audit identified a pi^4 discrepancy in the active spatial
shot-noise prefactor and an approximately 10^-6 critical-density conversion error.
Those repairs are separate from the user's undecided physical observable. This
candidate accepts an explicit normalization and does not compute rho_c or shot
noise, so neither unvalidated conversion is hidden in its prepared arrays.
They are now addressed separately in [LEGACY_ARITHMETIC.md](LEGACY_ARITHMETIC.md).

The audit also found that the legacy cosmology adapter passed redshift where
the power API expects scale factor and labeled Mpc/h distance as Mpc.
The subsequent separate repair in
[AGWB_COSMOLOGY_ADAPTERS.md](AGWB_COSMOLOGY_ADAPTERS.md) implements the physical
Mpc, Mpc^-1 and Mpc^3 boundary and checks the pinned library's numerical bodies.
That adapter conformance does not establish calibrated cosmology inputs or
cosmology gradients through cached background tables and host preparation.
The original `compute_cl` driver still mutates argparse state and passes an
extra frequency positional argument to `compute_clustering_cl`; it is not
rewired by this candidate.

The remaining scientific choices are the emission/observable convention and
its frequency weighting, the calibrated fixed cosmology inputs and their unit
conversion, and the desired support/grid convergence over the parameter domain.
They do not block the explicit weighted-kernel numerical checks. They do block
an end-to-end calibrated astrophysical inference claim.

Source basis: the repository's `signal/agwb.py` Gaussian, grid and clustering
routines; thesis Chapter 3 equations for delta_Omega_l and C_l; and the official
[jax-cosmo power API](https://jax-cosmo.readthedocs.io/en/latest/api/jax_cosmo.power.html)
and [distance API](https://jax-cosmo.readthedocs.io/en/latest/api/jax_cosmo.background.html).
The independent normalization audit remains a separate source of evidence.

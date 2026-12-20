# Opt-in JAX stationary full-channel Fisher

`jax_gw.pipes.stationary_angular_jax` adds a separately imported JAX contraction.
The existing NumPy reference in `stationary_angular.py`, its posterior/rank
selection helpers and all existing examples keep their existing behavior.

For known correlated channel noise `N(f)` and Hermitian covariance derivatives
`D_m(f)=E_m(f)G_m(f)`, the proper-complex positive-frequency convention is

```math
F_{mn}=T\int df\,\operatorname{Re}\operatorname{Tr}
\left[N^{-1}D_mN^{-1}D_n\right].
```

There is no additional factor `1/2`. All diagonal and off-diagonal derivatives
are included. Derivatives may be indefinite, zero or linearly dependent; only
the noise covariance must be positive definite.

## Prepare concrete inputs before tracing

Set `JAX_ENABLE_X64=1` at process entry. The module never changes JAX global
precision. Call:

```python
from jax_gw.pipes.stationary_angular_jax import (
    prepare_known_noise_full_channel_fisher,
    known_noise_full_channel_fisher_jit,
)

inputs, diagnostics = prepare_known_noise_full_channel_fisher(G, N, f, E, T)
fisher = known_noise_full_channel_fisher_jit(*inputs)
fisher.block_until_ready()
```

Shapes are `G[F,M,C,C]`, `N[F,C,C]`, `f[F]`, and either `E[F]` or `E[F,M]`.
Frequencies are positive/increasing Hz; `T` is positive exposure seconds. The
preparation function copies numeric inputs into complex128/float64 and expands
a shared spectrum to `[F,M]`. Casting cannot recover precision already lost in
low-precision input arrays. The returned `FullChannelFisherInputs` is a JAX
pytree with named fields; diagnostics contain NumPy condition/residual arrays.

The host boundary checks finiteness, shapes, Hermiticity, positive-definiteness,
conditioning, Cholesky and inverse-solve residuals. Its default condition limit
is `1e10`, with relative Hermiticity/solve-residual limits `1e-10`. Tolerances may
be tightened explicitly. It does not jitter, clip, project or pseudoinvert.
Preparation inside `jit`/`grad` is an error.

## Differentiate the core on the valid domain

Use `known_noise_full_channel_fisher_core` inside a real-parameter function,
then apply `jax.jit`, `jax.jacfwd`/`jax.grad`, or `jax.vmap`. Spectra passed to the
core are `[F,M]`; physical scalar/frequency/spectral inputs must be float64.
The core does not repeat host value checks. Every covariance visited must stay
Hermitian, positive definite and inside the chosen numerical domain. Invalid
traced values may produce NaNs; one successful host check does not validate a
whole parameter range. No holomorphic differentiation shortcut is appropriate.

For example, vary spectral slope `E=(f/f0)**alpha` and assumed known-noise
amplitude `N(theta)=exp(theta)*N0`. The exact check is

```math
F(\theta)=e^{-2\theta}F(0),\qquad
\partial_\theta F=-2F.
```

`examples/stationary_angular_jax.py` demonstrates both full-matrix derivatives:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu \
  uv run python examples/stationary_angular_jax.py
```

The example's two-channel matrices and physical scales are synthetic supplied
inputs, not mission defaults. Known-noise sensitivity is not noise-parameter
inference.

## Why the contraction is stable

For a positive numerical scale `s`, factor `N/s=L L†`, then whiten

```math
W_m=L^{-1}(D_m/s)L^{-\dagger},\qquad
K_{mn}=\operatorname{Re}\sum_{ab}\overline{W_{m,ab}}W_{n,ab}.
```

Two triangular solves avoid products of tiny physical noise PSDs. The second
uses ordinary transpose and conjugated `L`. A Frobenius contraction of
`N^-1 D_m` itself is generally wrong because that matrix need not be Hermitian.
The arbitrary scale cancels identically; its gradient is stopped to avoid
max-diagonal tie branches while the physical covariance/Cholesky remain
differentiable. Nonuniform trapezoidal frequency weights reproduce the NumPy
reference. Frequencies and mode whitening are internally vectorized.

Tests compare the installed NumPy reference, analytic diagonal/off-diagonal
factor-two cases, complex nonunitary channel changes, simultaneous physical
rescalings, mode-specific spectra and independent real-parameter finite
differences. Geometry, native TDI response, harmonics, sky quadrature, moving
detectors, mission choices, retained-mode cuts and posterior construction stay
outside this kernel. Precomputed host response arrays do not establish geometry
autodiff. Compilation and host preparation have separate costs; benchmark warm
calls only after synchronization, and do not interpret small CPU timings as GPU
or end-to-end performance evidence.

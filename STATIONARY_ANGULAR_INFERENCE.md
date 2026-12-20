# Stationary full-channel angular inference

This experimental helper connects caller-supplied stationary channel response
derivatives and known correlated noise to a full angular Fisher matrix. The
example uses the package's native first-generation static TDI response and its
shared primitive-noise covariance. It is a fixed-geometry calculation, not a
moving-detector compiler or mission forecast.

## Full known-noise Fisher

For positive-frequency proper-complex channel data with known instrumental
covariance `N(f)` and covariance derivatives

```math
\mathcal C_{,\mu}(f)=E_\mu(f)G_\mu(f),
```

the weak-signal Fisher matrix is

```math
F_{\mu\nu}=T\int_{f>0}df\,
\operatorname{Re}\operatorname{Tr}
\left[N^{-1}\mathcal C_{,\mu}N^{-1}\mathcal C_{,\nu}\right].
```

There is no extra `1/2`: positive-frequency proper-complex coefficients have
`T df` independent samples. If a two-channel derivative has only off-diagonal
entries `g_mu` and the noise is `diag(P1,P2)`, the trace becomes
`2 Re(g_mu* g_nu)/(P1 P2)`. This recovers the familiar cross-pair factor two.
The full-channel helper differs from the experimental BBO cross-pair API because
it also uses known-noise auto derivatives and every channel correlation.

`known_noise_full_channel_fisher` accepts `G[f,mode,channel,channel]`,
`N[f,channel,channel]`, positive increasing frequencies, spectral derivatives
with shape `(frequency,)` or `(frequency,mode)`, and positive exposure seconds.
It checks every derivative and covariance for Hermiticity. Each covariance is
scaled by its own positive diagonal scale before eigenvalue, condition-number,
Cholesky, and inverse-residual checks. It never projects or pseudoinverts a
channel. The default condition ceiling is `1e10` and the solve-residual ceiling
is `1e-10`; callers should tighten them when their numerical budget requires it.

This is a host-validated CPU reference boundary, not a JAX/autodiff kernel. Its
host-side NumPy implementation avoids underflow from directly multiplying
physical `~1e-40 Hz^-1` PSDs. The result still requires float64-capable inputs
for meaningful physical scaling. The library does not change JAX global
configuration; set `JAX_ENABLE_X64=1` before running the physical example.

## Fixed retained-map model and posterior

The example uses all orthonormal real harmonics through `ell=4`. It fixes an
angular projection before generating an observation. Write

```math
a=\operatorname{Tr}(F)/n_{\rm mode},\qquad
F_{\rm ret}=aU\Lambda U^T,
```

retaining eigenvalues above `1e-10` of the maximum. With a known, subtracted
monopole and `Pi` selecting `ell>0`, define

```math
b=\sqrt a\,(p-\bar p),\qquad
z=(a\Lambda)^{-1/2}U^T(X-F\bar p)
=\Lambda^{1/2}U^Tb+\epsilon,\quad \epsilon\sim N(0,I),
```

```math
S=\Lambda^{1/2}U^T\Pi U\Lambda^{1/2},\qquad
z\mid q\sim N(0,I+qS),\qquad q=aC.
```

`prepare_retained_common_power_model` stores `a`, the retained basis and
eigenvalues, the map factor, and `S`. Omitted directions are unobserved; they are
not assigned zero uncertainty. `uniform_common_power_posterior` implements only
the displayed real Gaussian likelihood and a uniform prior over exact supplied
nonnegative bounds:

```math
p(q\mid z)\propto \mathbf 1_{[q_{\min},q_{\max}]}
\exp\left[-\frac12\left\{\log\det(I+qS)
+z^T(I+qS)^{-1}z\right\}\right].
```

The `1/2` belongs here because these are independent real retained-map modes.
The common-power assumption ties every non-monopole multipole together. The
helper does not implement separate `C_ell` recovery, uncertain noise, raw
Fourier-data simulation, positivity of a finite Gaussian sky realization, or
selection of the projection after looking at an observation.

## Portable reproduction

The saved checkout still declares `python_requires ==3.9.*`, while this example
is verified with Python 3.12 and uses `scipy.special.sph_harm_y`. Do not install
the legacy package to run this example, and do not infer Python 3.9 support from
this candidate. Instead, create a separate pinned reference project, then expose
the checkout's source tree with `PYTHONPATH`. From the repository root:

```sh
uv init --bare --python 3.12 /tmp/jaxgw-angular-reference
uv add --project /tmp/jaxgw-angular-reference \
  jax==0.11.1 jaxlib==0.11.1 numpy==2.5.3 scipy==1.18.1

UV_CACHE_DIR=/tmp/jaxgw-angular-uv \
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD/src" \
uv run --project /tmp/jaxgw-angular-reference --frozen --no-sync \
  python examples/lisa_angular_power.py \
  --output-dir /tmp/lisa-angular-power
```

The explicit project separates the tested scientific runtime from unchanged
legacy packaging metadata. `uv add` reuses available uv cache entries and may
fetch missing public packages. The verified preparation used these exact pins;
its local cache lacked JAX metadata, so uv retrieved the missing packages from
the public index. No paid resource or JAX-GW package installation was used.

The example declares unequal reciprocal arm lengths `8`, `9`, and `sqrt(73)`
seconds, 3–40 mHz, 31,557,600 seconds exposure, representative primitive PSDs,
and `E(f)=(f/0.01 Hz)^-2.3`. These are transparent calculation settings rather
than package defaults. `summary.json` records conditioning, map scale, retained
dimension, posterior quantiles, conventions and units. `arrays.npz` preserves
the actual overlap derivatives, full XYZ covariance, Fisher matrix, projection,
simulated map/noise, and posterior grid.

The example posterior is one reproducible illustrative draw. It supplies no
coverage or calibration result; the separate evidence study's 1024-case check
is not bundled into, inferred from, or required by this portable example. The
noise is drawn in fixed full harmonic coordinates and projected with `U.T`, so
the observation does not depend on arbitrary signs or rotations of retained
eigenvectors. This declared convention differs from the evidence study's four
stored observations and is not intended to reproduce their bytes.

Focused checks cover the off-diagonal factor two, invariance under a general
invertible complex channel change, an independently integrated scalar Gaussian
posterior, physical map-scale retention, and invalid input rejection. No GPU,
autodiff, moving TDI, mission-noise, or astrophysical inference claim is made.

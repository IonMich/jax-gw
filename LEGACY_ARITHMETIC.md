# Legacy AGWB arithmetic repair

This separate candidate starts at the accepted fixed-grid revision `d3e31b3`.
It repairs three demonstrated arithmetic defects in `signal/agwb.py`:
discarded integration endpoints, the spatial shot-noise prefactor, and the
critical energy-density unit conversion. The detector and fixed-grid kernels
are unchanged. No frequency, emission family, cosmology default, or physical
observable is selected by this patch.

## Full integration domain

`integrate_vec` accepts `(..., samples, channels)` and adjacent spacings whose
batch axes broadcast to the existing integrand batch axes. Spacings must be
finite and positive. Static shape checks reject incompatible arrays and fewer
than two samples; numerical domain checks remain the caller's responsibility.

Odd sample counts retain the existing paired irregular Simpson rule. Two samples
use the trapezoid. For even sample counts of at least four, paired Simpson panels
cover the prefix and the interpolating quadratic through the final three nodes
is integrated over the final interval only. For penultimate spacing `h0` and
final spacing `h1`, the additional weights on those three samples are:

```text
w_left   = -h1^3 / (6*h0*(h0+h1))
w_middle =  h1*(h1+3*h0) / (6*h0)
w_right  =  h1*(2*h1+3*h0) / (6*(h0+h1))
```

Every interval contributes, including under JIT and differentiation. The two-point
rule is exact for linear functions; the irregular Simpson construction is exact
for quadratics. This does not guarantee positivity of all weights or accuracy
on unresolved oscillations. Integration changes on even axes depend on the
sampled integrand and cannot be summarized by a universal multiplicative factor.

The separate fixed-grid API still defaults to odd sample counts and retains its
explicit `legacy_drop_last` compatibility policy. Its acceptance script now
selects the matching truncated prefix when comparing that policy with the
repaired legacy function. This is a reference-fixture adjustment; the fixed-grid
implementation itself is unchanged.

## Critical energy density in erg/cm^3

The calculation now uses SI consistently before converting the resulting energy
density:

```text
H0[s^-1] = 100000 * h * metersToMpc
rho[J/m^3] = 3 * H0^2 * c_SI^2 / (8*pi*G_SI)
rho[erg/cm^3] = 10 * rho[J/m^3]
```

The previous expression missed the kilometre-to-metre conversion in H0 and
mixed the separately rounded Mpc speed of light with the SI speed of light.
Simply multiplying the old H0 by 1000 would leave about a 0.089% discrepancy.
Existing constants remain unchanged. At `h=0.7`, they give:

| Quantity | Value |
|---|---:|
| Old rho_c, erg/cm^3 | 8.266383562013847e-15 |
| Corrected rho_c, erg/cm^3 | 8.273746615054464e-9 |
| Corrected / old rho_c | 1000890.7224042268 |
| C_l normalization, corrected / old, holding numeric emission and integration fixed | 9.982209325271464e-13 |

The derivative with respect to h remains in JAX and satisfies
`d rho_c / dh = 2*rho_c/h`.

## Spatial shot-noise coefficient

The spatial term now multiplies its radial integral by `1/(4*pi)^2`. The previous
Python expression `(1/4*pi)^2` instead evaluated to `pi^2/16`, too large by
`pi^4`. `jnp.trapezoid` also replaces the removed `jnp.trapz` name so the function
runs natively in the pinned JAX environment, including JIT and amplitude
gradients. No compatibility alias is inserted by the tests.

The function retains its existing real, caller-weighted emission equation. It
expects positive chi in Mpc and comoving number density in Mpc^-3. It does not
infer frequency weighting or introduce a lower-distance cutoff.

| Change with otherwise fixed numeric inputs | Corrected / old spatial power |
|---|---:|
| Prefactor only | 0.010265982254684338 |
| Prefactor and rho_c conversion together | 1.0247718379578136e-14 |

These ratios describe the displayed source equations with identical inputs.
They are not claims about historical thesis figures, runs, fitted amplitudes or
inference results, whose executed code and conventions have not been established.

## Validation and limits

Run in the existing isolated pinned environment, with float64 enabled:

```sh
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../execution-env pytest -q --override-ini addopts=''
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../execution-env scripts/check_fixed_grid.py
```

The 15 added tests load the exact selected source functions and constants through
AST into native JAX. They check irregular batched polynomial integrals for counts
2 through 9, SciPy parity, endpoint gradients against independently solved
polynomial moments, insufficient-sample rejection, direct SI values and h
derivatives, and shot-noise values and amplitude derivatives. This isolates the
arithmetic from unrelated optional imports; it does not test importing or
running the full legacy driver. The full local suite has 80 passing tests.

An independent theory task provides a separate repaired-reference runner with
45 checks, including the nine previously failing regression cases. The handoff
report records its final replay revision and results. No benchmark speedup or GPU
result is claimed for this arithmetic repair.

At the frozen arithmetic revision, outstanding work included legacy cosmology
adapters (redshift versus scale factor and Mpc/h versus Mpc). Their subsequent
separate repair is documented in
[AGWB_COSMOLOGY_ADAPTERS.md](AGWB_COSMOLOGY_ADAPTERS.md). Driver argument/state
handling, emission/observable and frequency conventions, and physical grid
convergence remain separate issues. Neither patch establishes a calibrated
end-to-end astrophysical inference pipeline.

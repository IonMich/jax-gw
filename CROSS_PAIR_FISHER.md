# Experimental independent-cross-pair Fisher calculation

`jax_gw.pipes.cross_pair` adds an explicit full-real-mode information matrix for
one detector cross pair. For epoch `s`, positive one-sided frequency `f`, real
mode coefficients `G[s,f,mu]`, independent channel PSDs `P_a` and `P_b`,
spectral shape `E`, and exposure seconds `dt`, it evaluates

```text
F[mu,nu] = 2 sum_s dt[s] integral df E[f]^2
           real(conj(G[s,f,mu]) * G[s,f,nu]) / (P_a[s,f] * P_b[s,f])
```

The public wrapper validates concrete arrays on the host, including their
representation at the effective JAX device dtype. It rejects a PSD product that
underflows or becomes nonfinite and rejects a nonfinite output. The `_core`
function contains only JAX array operations and is intended for `jit` and
autodiff after validation; direct callers must preserve those dtype preconditions.
The trace helper requires every represented `ell` group to contain
all `2*ell+1` real modes exactly once and returns a named summary including
`noise_ell=(2*ell+1)/Tr(F_ell,ell)`. That scalar is a trace compression, not a
diagonal of the inverse Fisher matrix.

The calculation assumes weak signal, independent cross-pair channel noise, and
a summed per-solid-angle intensity convention. It does not select a scan,
combine correlated channels, define a stochastic-background amplitude, or
replace the legacy `get_N_ell_BBO` semantics.

Physical BBO PSDs in the units below require 64-bit JAX arithmetic. Configure it
at program entry, before creating arrays or compiling functions:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

The library does not change global JAX configuration and does not silently
rescale amplitudes. A consistently rescaled representation is also valid when
the caller documents and applies its units end to end.

Run the example after installation from the repository root:

```bash
uv run examples/static_bbo_cross_pair.py --output-dir /tmp/bbo-cross-pair
```

The example evaluates the existing JAX-GW Michelson response for two static
interlaced triangles and writes JSON plus NPZ. Both outputs contain the full
matrix or its reference, mode labels, frequency/noise arrays, exposure seconds,
and unit/convention settings. The defaults are deliberately a modest numerical
demonstration and are not a forecast product.

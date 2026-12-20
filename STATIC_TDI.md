# Frozen unequal-arm Michelson TDI

`jax_gw.detector.static_tdi` adds a host-validated example boundary around the existing photon-path functions. It produces static, reciprocal, first-generation X/Y/Z from arbitrary three distinct Cartesian spacecraft positions. It does not implement spacecraft motion, noncommuting/second-generation delays, laser/optical-bench reduction, clock correction or a LISA sensitivity forecast. No existing response function or mission curve is changed.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu uv run examples/static_tdi_michelson.py \
  --output-dir /tmp/static-tdi-output
```

Use an environment containing the installed JAX-GW package, NumPy and JAX. The example writes a JSON scope/check summary and NPZ arrays with complex response and full covariance. Its flat primitive PSDs are illustrative inputs, not instrument requirements. It deliberately corrupts one outer delay to show laser noise returning, and measures the off-diagonal unequal-arm A/E/T covariance.

## Geometry and units

- `positions_au`: float64 array `(3,3)`, three distinct static Cartesian positions in AU. Coordinate axes may be rotated or translated. The existing response module's `C_IN_AU_PER_S` defines light times; its current value `0.0020039888` differs from exact SI/IAU conversion by −2.046 × 10⁻⁹ relative. It is neither patched nor hidden here.
- `frequencies_hz`: nonempty, finite, nonnegative float64 vector. Enable JAX x64 **before constructing arrays**. The module never changes global configuration and refuses silently rounded float32 geometry.
- `sky_basis=(k,p,q)`: three float64 `(sky,3)` arrays; unit propagation direction `k`, orthonormal transverse axes, `p cross q = k`. The TT tensors are `pp-qq` and `pq+qp`.
- `static_tdi_response` returns `(XYZ, sky, frequency, polarization)`. The default readout is received-minus-local fractional frequency per unit TT metric amplitude. Optional `timing` returns seconds; `phase` returns radians and requires the carrier frequency in Hz.

These wrappers validate on the host. They are not advertised as JIT/gradient entry points; the underlying existing response APIs retain their own transformation behavior.

## Why the extra delayed links cancel laser noise

Indices are receiver first: `eta_ij = D_ij C_j - C_i + y_ij_GW + n_ij`. One effective laser per spacecraft is assumed, as after suitable intra-spacecraft preprocessing. Delays are static and reciprocal. For vertex `i`, put `a=(i+1)%3`, `b=(i+2)%3`, and define round trips

```text
round_a = eta_ia + D_a eta_ai
round_b = eta_ib + D_b eta_bi
X_i = (1-D_b²) round_a - (1-D_a²) round_b.
```

The laser coefficient is the zero commutator `D_a² D_b² - D_b² D_a²`. Each X uses two actual four-segment paths. At vertex 0 their chronological forms are `0→2→0→1→0` and `0→1→0→2→0`; each contains both round trips, but in a different order. The existing `get_path_response` API expects **lookback order**, supplied by the public `MICHELSON_PATHS` constant. The code differences those actual path outputs, then applies the requested readout conversion. It does not replace the GW paths with a fitted curve.

`static_tdi_matrix` exposes the same eight-term coefficients with shape `(frequency, XYZ, link)`. `LINKS` specifies receiver/emitter ordering. `static_link_laser_matrix` returns `(frequency, link, laser)`, so multiplying the two matrices verifies all three independent laser cancellations.

## Readout conversion and one-sided spectra

The Fourier convention is `exp(+2πift)`. A positive additional travel time gives received-minus-local GW phase `phi=-2π nu0 delta_tau`, and fractional frequency `y=-d(delta_tau)/dt`. Therefore timing response multiplies by `-2πif` for frequency or `-2πnu0` for phase. Noise covariance uses the absolute square of the same transformation.

`static_tdi_noise_covariance` accepts six independent optical primitive noises and six independent proof-mass primitive noises, all represented initially as **one-sided fractional-frequency PSDs in Hz⁻¹**. Each PSD input can be a scalar, a frequency vector `(F,)` shared by all six sources, or `(F,6)` in `LINKS` order. Distinct spectra preserve source identities. The reduction is

```text
n_ij = o_ij + p_ij + D_ij p_ji
C_XYZ = M diag(S_o) M† + (M B_p) diag(S_p) (M B_p)†.
```

Opposite links share proof masses and are correlated. A displacement PSD `P_o` in m²/Hz converts to `S_o=(2πf/c)²P_o`; acceleration PSD `P_a` in m²s⁻⁴/Hz converts to `S_p=P_a/(2πfc)²`. Those physical inputs belong to the caller. No extra factor of two is introduced when propagating the one-sided spectra. Timing/phase noise conversion from these frequency PSDs requires strictly positive frequencies.

`AET_MATRIX` is orthonormal: `A=(Z-X)/sqrt(2)`, `E=(X-2Y+Z)/sqrt(6)`, `T=(X+Y+Z)/sqrt(3)`. Transform both response and covariance with that matrix. It diagonalizes equal-arm noise with identical primitive spectra. It generally does **not** diagonalize unequal-arm noise; retain the full matrix.

## Independent regression evidence and source boundary

`tests/test_static_tdi.py` evaluates the one-way endpoint Doppler expression independently, then expands the eight TDI terms without calling the module's matrix. It checks unequal, equal and translated geometries, parallel TT waves, low frequency/DC, three independently injected laser streams and a missing-delay negative control. It also checks individual primitive-source injections, the equal-arm primary X/XY/A/E/T formulas, consistent signal/noise readout conversion, dtype/shape/unit boundaries, and that import does not enable x64. Expected values are evaluated from source-derived equations; there is no consumer-generated fixture or fixture-regeneration command.

Primary references:

1. [Tinto & Dhurandhar (2014), Eqs. 54–56](https://link.springer.com/article/10.12942/lrr-2014-6): commuting static delay algebra and unequal-arm Michelson combination.
2. [Cornish & Rubbo, arXiv gr-qc/0209011v4](https://arxiv.org/abs/gr-qc/0209011v4), Eqs. 12–21 and 37: null-path integral, endpoint conversion and static round-trip tensor. Source direction is opposite to this module's propagation direction; source link indices and emission-time reference are mapped explicitly in the review.
3. [LDC 1.2.0 noise source](https://lisa.pages.in2p3.fr/LDC/_modules/ldc/lisa/noise/noise.html): equal-arm one-sided X/XY/A/E/T noise transfer formulas. Tests compare these independently transcribed formulas; they do not run the LDC package.

The source's printed Eq. 35 remains an **unresolved readout mapping**. Under the explicitly tested emission-time and phase mapping, Eq. 34 gives `2(1-exp(-2ix))` times the Eq. 37 tensor response, while Eq. 35 prints `sin²x`. No agreement with Eq. 35, published-error claim or author-approved correction is asserted. The runnable module uses the verified null paths and static delay algebra; it contains no fitted normalization to reconcile this relation.

The complete local [scientific review](http://127.0.0.1:8769/lisa-static-tdi/) preserves exact source snapshots, page images, derivation, measured arrays and the original 40-check receipt. This localhost link is local evidence, not a public package asset or a claim of publication.

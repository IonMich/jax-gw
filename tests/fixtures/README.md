# Independent static-BBO reference fixture

`bbo_cross_pair_reference.npz` was generated on 2026-09-12 before the package
consumer was written. The generator in this directory uses NumPy/SciPy only:
it constructs the static interlaced triangles, evaluates the link and round-trip
responses directly, integrates full real spherical harmonics, and applies the
one-sided cross-pair equation with SciPy's trapezoid rule. It imports no JAX-GW
code.

The fixture contains frequencies `f`, equal channel noise `P`, all pair overlap
coefficients `G`, the independent-pair matrix `Fcross`, the two-channel reference
`Ffull`, integer `(ell,m)` labels, and the trace compression `N`. Its SHA-256 is
`b9185988408315e4fe46c6c325e9c9609563946d157e5ae22820c85fdc2ffbe3`.

Reference settings: 384 logarithmic frequency samples from 0.01 to 10 Hz,
40-by-80 Gauss-Legendre/azimuth sky nodes, `l_max=6`, 50,000 km arms,
four Julian years (`126230400` seconds), spectral index `-2.3` at 0.1 Hz,
position noise `2e-34 m^2/Hz`, and acceleration noise `9e-34 m^2 s^-4/Hz`.

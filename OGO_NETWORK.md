# OGO channel family and correlated sensitivity

The published frozen, equal-arm OGO family is evaluated with its full cross-channel
noise covariance. S1–S7 span **four** independent measurement directions in the
checked model. The sky/polarization-averaged strain ASD is **1.265–1.994 times**
the recomputed `S5/sqrt(12)` approximation across the retained 97-frequency sweep.
Larger ASD means weaker sensitivity. This is a result for the stated model and
sampled band, not a claim of a new general method or completed mission analysis.

## Run and reuse

With JAX-GW and its dependencies installed, from the repository root:

```sh
JAX_ENABLE_X64=1 PYTHONPATH=src uv run examples/ogo_network.py --output-dir ogo-network-output
uv run examples/plot_ogo_network.py ogo-network-output
JAX_ENABLE_X64=1 PYTHONPATH=src uv run -- python -m pytest -o addopts='' tests/test_network.py tests/test_ogo_network_reference.py verification/ogo_network/check_published_polynomials.py
```

Plotting requires matplotlib and does not rerun the physics. Numerical output is
`summary.json` and `arrays.npz`; failed checks make the example exit nonzero.
See the retained [report](docs/evidence/2026-09-22/ogo-network/REPORT.md).

```python
from jax_gw.detector import link_model, network, ogo, ogo_channels
model = ogo.ogo_model(arm_length_au)
g = ogo_channels.s_coefficients(model, frequencies_hz)
links = link_model.link_response(model, frequencies_hz, sky_basis)
result = network.analyze_network(
    g, links, normalized_sky_weights, link_covariance=None,
    polarization_average=0.5, rtol=1e-10,
)
```

`ogo_channels` supplies S1–S7 and Y1–Y3 in published order. `network` accepts
arbitrary supplied channel matrices and positive-definite link-noise covariance;
`None` means independent unit-PSD link noise. Its NumPy rank selection is not a
JAX differentiation boundary. Photon responses and polynomial evaluation use JAX.

## Observable and normalization

The source is [Wang et al., arXiv:1306.3865v2](https://arxiv.org/pdf/1306.3865v2).
Eq. 1 defines shared disturbances; Eqs. 6/8 give channels; Eq. 14 fixes GW response;
Eqs. 9/11/19 and Section IV B fix the adopted shot-noise and comparison conventions.
Integer-polynomial checks prove cancellation and the seven shot identities exactly.
No channel-polynomial corrections were needed.

For channel coefficients `G`, link-noise PSD `N`, response `r=G R` and channel
covariance `C=G N G†`, the averaged information is

```math
J(f)=\frac12\sum_{p=+,\times}\int\frac{d\Omega}{4\pi}
r_p^\dagger C^+r_p,\qquad h_n(f)=J(f)^{-1/2}.
```

We average inverse-noise information over sky and unit linear-polarization angle,
then convert to ASD. This is not an average of directional ASDs, an SGWB Fisher
matrix, or a sky-map uncertainty. Every displayed curve uses this same convention.

The example adopts 1414 km edges, 532 nm light and 10 W laser power, with equal
independent directed-link shot noise. The source conversion is
`S_sn=hbar*c*lambda/(pi*P*L²)` and `S_y=(2*pi*f*L/c)²*S_sn`. This independently
reproduces all Eq. 9 factors; equivalently, timing noise is white. The native
light-speed constant is recorded. Optical and dark-fringe assumptions are
adopted, rather than independently engineering-validated here.

Response is anchored to Eq. 14. The printed normalized-sinc wording in Eq. 17/18
is inconsistent with that endpoint equation; its printed argument would change
the transfer function. We use the independently validated endpoint convention.
The comparator is Section IV B's S5/sqrt(12) approximation recomputed with the
same response and averaging, not a digitization or literal Figure 2 replay.
The later GWO Designer's Y1-based scaling is a distinct approximation.

## Independence and stability

Factor `N=L L†` and take the SVD of `G L`. Singular values above `rtol*s_max`
define the retained space. The selected transform acts on response and noise
together and gives unit-noise channels. Redundant rows, nonunitary channel
changes and the checked four-row subset preserve information. Projectors and
singular spectra expose the rank choice.

The primitive nuisance matrix has rank 20 generically, leaving four directions
out of 24 links. S1–S7 span that space; Y1–Y3 span three. At exactly half-integer
`f*tau`, nuisance rank falls to 17, but the polynomial family remains rank four.
The three extra isolated-bin null directions are excluded from the continuous
family sensitivity curve.

Raw analysis combines channel amplitudes before squaring or averaging. A
pre-averaged link Gram can lose digits when cancellation leaves a much smaller
signal; the separate Gram API documents that limitation. The solver acts on
residual shot noise after verified nuisance cancellation, rather than subtracting
huge laser-noise powers.

Plotted information modes are eigenvalues of the noise-whitened sky-response
Gram, ordered at each frequency. They are basis-invariant strengths, not fixed
photon paths. Three dominate at low frequency; the fourth contributes farther
into the band. Unequal contributions explain why row counts cannot replace the
correlated calculation.

## Limits

No formation feasibility, unequal/flexing-arm DFI, finite-noise optimality beyond
strict cancellation, SGWB inference, or novelty is established here. The ratio
range and minimum are sampled values; no continuous-frequency extrema search
was performed. Retained independent checks and provenance delimit the result.

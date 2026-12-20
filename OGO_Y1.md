# Frozen OGO Y1: published-observable reproduction

This example constructs the regular, stationary, equal-arm octahedron and the
published Y1 displacement-noise-free combination. It connects the existing JAX
finite-arm GW response to explicit shared endpoint noise sources. It is a
single-channel calculation; it does not establish the rank, optimal sensitivity,
or angular information of the complete OGO network.

## Run

From a checkout with JAX-GW and its test dependencies installed:

```sh
JAX_ENABLE_X64=1 PYTHONPATH=src uv run examples/ogo_y1.py --output-dir ogo-y1-output
JAX_ENABLE_X64=1 PYTHONPATH=src uv run -- python -m pytest -o addopts='' tests/test_ogo.py tests/test_link_model.py tests/test_static_tdi.py
```

The example exits nonzero if its numerical checks fail, and writes `summary.json`
and `arrays.npz`. `uv run examples/plot_ogo_y1.py ogo-y1-output` renders the saved
arrays when matplotlib is installed. Plotting is optional and has no role in the
numerical calculation. The retained execution report and locked validation
environment are under `docs/evidence/2026-09-22/ogo-y1/`.

## Measurement and conventions

The reference is [Wang et al., arXiv:1306.3865v2](https://arxiv.org/pdf/1306.3865),
especially Eqs. 1, 5a and 14. The implementation uses receiver-first link indices;
the paper writes emitter first. Fourier components multiply `exp(+2*pi*i*f*t)`,
so a light-time delay is `D=exp(-2*pi*i*f*tau)`.

The model has six endpoint laser identities, eighteen Cartesian endpoint motion
components, and twenty-four directed optical readouts. Each endpoint source is
shared by all links that use it. Opposite vertices are not connected. Y1 uses
sixteen of the twenty-four measured links.

`link_model.py` accepts an explicit graph and linear channel coefficients. Its
endpoint-motion transfer acts on a declared dimensionless velocity primitive
`v/c`, with link contribution `n dot (D*v_emitter/c-v_receiver/c)`, where `n`
points from emitter to receiver. A displacement in metres requires the Fourier
derivative and the corresponding light-speed conversion; an acceleration PSD
cannot be supplied as a velocity PSD. The paper suppresses these conversions in
its cancellation equations. Cancellation is tested independently for every
Cartesian primitive, without assigning independent motion to each link.

The native timing response has units of seconds per unit TT metric amplitude.
Multiplication by `-2*pi*i*f` gives received-minus-local fractional frequency.
Positions use AU and the existing library light-speed constant. Signal and noise
must use the same readout. All noise PSDs are one-sided; channel covariances retain
off-diagonal terms and shared primitive identities.

## What the example measures

The example records the exact geometry, link ordering, frequencies, polarization
basis, response, and cancellation residuals. It also removes a required delay as
a negative control: that modified combination must leak endpoint noise.

For independent directed-link shot noise with equal fractional-frequency PSD
`S_y(f)`, the Y1 PSD is `16*S_y(f)`. A white timing PSD `S_t` instead gives
`S_y(f)=(2*pi*f)^2*S_t`. The example uses an explicitly illustrative white timing
PSD, converted before constructing the fractional-frequency covariance. It does
not calibrate telescope, laser power, or the paper's mission sensitivity curve.

For a generic direction and polarization with a nonzero leading coefficient,
the Y1 fractional-frequency amplitude scales as `f^3` at low frequency, whereas
the timing response scales as `f^2`. Consequently, a white timing/phase noise
model gives response-normalized strain noise proportional to `f^-2`. Confusing
the two readouts would produce an erroneous low-frequency comparison.

## Validation boundary

Independent tests inject individual endpoint sources, expand the published
combination directly, and evaluate the GW endpoint formula independently of
the production response. Separate tests transport the existing XYZ response and
shared optical/proof-mass covariance through the same generic combination
machinery. The OGO Cartesian endpoint-motion model and the existing LISA
directed proof-mass model remain distinct physical inputs.

The implementation is frozen and reciprocal. It makes no claim about moving
endpoints, flexing unequal-arm DFI, formation stability, automatic finite-delay
channel discovery, full-network sensitivity, or scientific novelty. Generality
here means explicit graphs and shared linear noise maps, with OGO and the
existing triangle as checked cases. Host validation is separate from JAX array
contractions; a complete differentiable instrument-design pipeline is not
certified by this milestone.

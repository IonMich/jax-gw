# Static detector-response calculations in signal.ipynb

The LISA section evaluates published light-path equations on frozen constellation
snapshots. The implementation contribution is vectorized JAX evaluation. These
calculations do not establish instrument calibration, a matched sensitivity
curve, endpoint motion during light propagation, or laser-noise cancellation.

The numerical repairs are confined to the notebook: its local extra delays
previously used AU as seconds; its uniform-colatitude grid received equal pixel
weights; and its local auto-overlap omitted complex conjugation. The shared
response kernel already passes the bounded static references and is unchanged.

## Units, directions and named static paths

Use `h = sum_A H_A e_A exp[i omega (t - k.r/c)]`, where `k` is the propagation
direction and the source is in direction `-k`. Theta is source colatitude and phi
is longitude. The polarization basis is `p=e_theta`, `q=e_phi`, with
`e_plus=pp-qq` and `e_cross=pq+qp`. Coordinates enter the kernel in AU, frequencies
in Hz, and timing responses are seconds per unit GW amplitude. Enable JAX x64
before constructing AU-scale coordinates containing small arm separations.

`get_path_response` accepts **receiver-first** paths and aligns their endpoints
at a common reception time. Let chronological round trips be `A=010`, `B=020`,
with times `tau_A`, `tau_B` and delays `D_A=exp(-i omega tau_A)`, `D_B` likewise.
Define `X_path=R_AB-R_BA=(D_B-1)R_A-(D_A-1)R_B`. Then:

| Explicit observable | Static reciprocal timing mapping |
|---|---|
| Notebook raw `01020 - 02010` | `R_BA-R_AB = -X_path` |
| Tinto–Dhurandhar (2023), Eq. 2.9 X | `-X_path` |
| Tinto–Dhurandhar Eq. 2.11 X2, static limit | `(D_A D_B-1)X_path = R_ABBA-R_BAAB` |
| LDC `tdi2=False`, labeled TDI 1.5 | `X_path` |
| LDC `tdi2=True`, static reciprocal limit | `(1-D_A D_B)X_path` |

The mapping uses paper spacecraft 1,2,3 as code nodes 0,1,2. Conventional incoming
links `(y1,y2,y3,y1',y2',y3')` correspond to code links
`(1→0,2→1,0→2,2→0,0→1,1→2)`, with one consistent GW readout conversion.
These are sign and path identities, not execution of the LDC runtime or a new
generation-specific implementation. Sources: [Tinto & Dhurandhar, Eqs. 2.8–2.11](https://arxiv.org/pdf/2307.07585)
and the [official LDC transfer-matrix source](https://lisa.pages.in2p3.fr/LDC/_modules/ldc/common/series/tdi.html).

For equal one-way time `tau`, the ordinary Michelson strain response is
`F_M=(R_A-R_B)/(2 tau)`. Total-path normalized `X_path/(4 tau)` equals
`(exp(-2i omega tau)-1)F_M/2`. The notebook retains **raw timing** normalization;
an extra delay transfer cannot be discarded to make its curve look Michelson-like.

## Sky averaging and noise

`sky_mean_timing_power` computes the full-sky mean of summed-polarization power.
Its input axes are `(epochs,sky,frequency,polarization)`, on a theta-major grid
of increasing colatitudes and uniform periodic longitude. Colatitude cell edges
are adjacent-center midpoints, completed at both poles; weights are each cell's
solid angle divided by `4 pi`. This is finite-resolution quadrature.

For the corresponding dimensionless Michelson response, define
`Q=(1/4 pi) integral dOmega sum_A |F_A|^2`. The DC limits are `Q=0.4` for 90°
and `Q=0.3` for 60°. The existing unpolarized overlap includes an additional
factor `1/2`; its sky mean is `Q/2`. This distinction is retained. See
[Romano & Cornish (2017), Eqs. 5.24–5.32 and 5.40–5.42](https://link.springer.com/article/10.1007/s41114-017-0004-1).

The historical noise constants have not been validated against a named model.
Their plots are labeled as noise PSD or ASD. The former executable sensitivity
expression mixed that noise with raw timing-X power in seconds squared and has
been replaced with explanatory text. This is a source and dimensional finding;
no historical sensitivity curve was reproduced or calibrated.

An equivalent sensitivity requires a matched channel/readout: multiplying the
response by `a(f)` also multiplies output-noise PSD by `|a(f)|^2`. For example,
Romano–Cornish Doppler uses `+i omega` times timing, and phase uses `2 pi nu_0`
times timing. A/E/T additionally requires the corresponding noise covariance.
The [Robson–Cornish–Liu sensitivity model](https://arxiv.org/pdf/1803.01944)
has explicit channel and polarization bookkeeping; its `3/10` is not a license
to rescale the notebook's raw timing power.

## Bounded validation

`tests/test_detector_notebook.py` extracts the actual numerical helper bodies
from this notebook. It compares equal/unequal static timing paths with the
independent null-ray quadrature in `verification/reference.py`, tests the 90°
and 60° DC sky means under angular refinement, checks total sky area and axes,
and checks auto-power phase invariance. These selected-cell tests do not execute
the whole exploratory notebook or validate its later angular forecasts.

Deep cyclic-Sagnac cancellation, the saved A-channel stub, moving-arm TDI,
detector-specific optical calibration and matched noise/sensitivity remain
separate work. No cancellation prototype is included in this patch.

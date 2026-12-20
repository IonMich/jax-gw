# Independent verification of frozen-node light-path response

Ioannis Michaloliakos / jax-gw research work, 7–8 September 2026. This note supplies an independent derivation and records the numerical conventions; it is not a new research result. The production checkout was not edited.

The original derivation was checked against commit `4fdb866f6c29b4e8167451b0385b722d37fb6ac7`, whose numerical response comes from public commit `b6b570bffa1d4cc61a00cb2344ddabd96cb360ab`; the later commit adds packaging and a separate CPU reference script. The same independent suite was subsequently checked against execution repair `588713a969cc619d7c0e4020b8b9a7afe7b2f58c`. Each fresh run records its actual source revision and SHA-256 hashes of the imported response and orbit files. Consult that run's JSON for its observed results; the derivation below specifies the mathematical contract.

## 1. Mathematical contract

At each evaluation epoch, the node positions are fixed Euclidean vectors. Work to first order in a weak, transverse-traceless plane-wave metric perturbation, with the flat-space light ray used inside the perturbation integral. Propagation between vertices is straight, and a reflection immediately redirects the ray along the next segment. No cavity storage, optical gain, moving endpoint light-cone solve, or laser noise process is included.

Use the complex wave convention

\[
h_{ab}(t,\mathbf x)=\sum_A H_A e^A_{ab}\exp\{i\omega[t-\hat{\mathbf k}\cdot\mathbf x/c]\},\qquad \omega=2\pi f.
\tag{1}
\]

The physical perturbation is the real part, or equivalently an integral over both frequency signs with conjugate symmetry. Here \(\hat{\mathbf k}\) points along wave propagation. The source direction is \(\hat{\mathbf n}=-\hat{\mathbf k}\). For orthonormal transverse vectors \(\mathbf p,\mathbf q\), use \(e^+=\mathbf p\mathbf p-\mathbf q\mathbf q\) and \(e^\times=\mathbf p\mathbf q+\mathbf q\mathbf p\), so \(e^A:e^{A'}=2\delta_{AA'}\).

The production `get_directional_basis(theta,phi)` constructs the source spherical basis: \(\mathbf p=\hat\theta\), \(\mathbf q=\hat\phi\), \(\mathbf k=-\hat r\). Its `theta` argument is **colatitude**, despite the docstring calling it latitude. The basis \((\mathbf k,\mathbf p,\mathbf q)\) is left handed; this is not an error when the polarization definition is kept explicit.

Coordinates and lengths passed to the production response use AU; frequency uses Hz. `response_pipe` and `get_path_response` return seconds per unit metric amplitude. Cumulative path separations are returned in AU. Differential strain divides a timing difference by a reference travel time. Orbital constructors may use years for their sampling coordinates, but the response kernel only sees an array of position snapshots, not those times or node velocities.

## 2. One link, derived from its ray

Let emission occur at \(\mathbf r_e\), reception at \(\mathbf r_r=\mathbf r_e+L\mathbf u\), and final reception time be \(t\). Along the unperturbed ray,

\[
\mathbf x(s)=\mathbf r_e+s\mathbf u,\qquad t(s)=t-(L-s)/c,\qquad 0\le s\le L.
\tag{2}
\]

The first-order light-time change follows directly from the null condition:

\[
\delta T(t)=\frac{1}{2c}\int_0^L u^a u^b h_{ab}[t(s),\mathbf x(s)]\,ds.
\tag{3}
\]

Writing \(\mu=\mathbf k\cdot\mathbf u\), the field phase on this ray is

\[
t(s)-\mathbf k\cdot\mathbf x(s)/c
=t-\mathbf k\cdot\mathbf r_r/c-(L-s)(1-\mu)/c.
\tag{4}
\]

Thus the coefficient of \(H_Ae^{i\omega t}\), which is independent of the rapidly varying measurement time, is

\[
R^A_{e\to r}(f)=\frac{L}{2c}(\mathbf u\mathbf u:e^A)
\operatorname{sinc}_0\!\left[\frac{\omega L}{2c}(1-\mu)\right]
\exp\!\left[-i\frac{\omega L}{2c}(1-\mu)-i\omega\mathbf k\cdot\mathbf r_r/c\right],
\tag{5}
\]

where \(\operatorname{sinc}_0 x=\sin x/x\). JAX and NumPy define `sinc(x)=sin(pi*x)/(pi*x)`, so the production `sinc(delta_phi/pi)` is the correct conversion. Equation (5) is regular at zero frequency and at \(\mu=1\). The transfer part tends to \(L/c\), while transversality makes the tensor response vanish for exact parallel or antiparallel propagation.

This derivation corresponds to Romano & Cornish (2017), Eqs. 5.14–5.19, after substituting their source direction \(\mathbf n=-\mathbf k\). Their round-trip and Michelson checks are Eqs. 5.24–5.32. These specific formulas were checked in the [published article](https://link.springer.com/article/10.1007/s41114-017-0004-1). The earlier origin cited by the thesis is Estabrook & Wahlquist (1975), [DOI 10.1007/BF00762449](https://doi.org/10.1007/BF00762449); its bibliographic entry was verified in the supplied thesis, but its full text was not independently inspected here.

## 3. Multiple segments and the code's reversed node order

For a **chronological** physical path \(p_0\to p_1\to\cdots\to p_M\), let segment \(j\) run from \(p_{j-1}\) to \(p_j\), with length \(L_j\). Define the remaining distance **after** that segment by

\[
B_j=\sum_{m=j+1}^{M}L_m,\qquad B_M=0.
\tag{6}
\]

If final detection occurs at \(t\), segment \(j\) finishes at \(t-B_j/c\). Linearity gives

\[
\delta T_P(t)=\sum_{j=1}^{M}\delta T_j(t-B_j/c),\qquad
R_P^A(f)=\sum_{j=1}^{M}e^{-i\omega B_j/c}R_j^A(f).
\tag{7}
\]

The production pair \((i,j)\) means **receiver \(i\), emitter \(j\)**: `get_separations` forms \(\mathbf r_i-\mathbf r_j\), and `get_receiver_positions` supplies \(\mathbf r_i\). `get_path_response` uses adjacent listed pairs and prefix cumulative delays. Therefore raw node lists must be in **reception-to-emission / lookback order**:

```text
physical chronological path:  [p0, p1, ..., pM]
production raw path:          [pM, ..., p1, p0]
```

With that interpretation, the first listed pair is the last physical segment and receives no extra delay; every later listed pair receives the correct remaining-time delay. The numerical suite proves this for open four-node paths and closed non-palindromic triangles. Palindromic paths `[0,1,0]` and `[0,2,0]` cannot distinguish the conventions.

A minimal counterexample uses light-second coordinates \(r_0=(0,0,0)\), \(r_1=(1,0,0)\), \(r_2=(1,1,0)\), wave propagation \(\mathbf k=\hat z\), and \(e^+=\hat x\hat x-\hat y\hat y\). For chronological \(0\to1\to2\),

\[
R_P^+(f)=\tfrac12 e^{-i\pi f}\operatorname{sinc}(f)(e^{-i2\pi f}-1).
\tag{8}
\]

At \(f=1/4\) Hz this is \(-2/\pi\) seconds. Feeding raw `[0,1,2]` computes the reversed physical ray and returns \(+2/\pi\). At DC both are zero, illustrating why a finite-frequency phase test is necessary. This is a contract/documentation defect; silently reversing the existing production kernel would change established channel signs.

## 4. Standard detector limits

For a DC perturbation, (3) reduces to \(R_P^A(0)=\frac{1}{2c}\sum_j L_j(\mathbf u_j\mathbf u_j:e^A)\). For a single round trip of length \(2L\), this is \((L/c)\mathbf u\mathbf u:e^A\). Differencing two equal-length round trips and dividing by \(2L/c\) yields the standard Michelson tensor

\[
D^{ab}=\tfrac12(u^a u^b-v^a v^b).
\tag{9}
\]

For arms along \(x,y\) and the source spherical polarization basis,

\[
F_+=\tfrac12(1+\cos^2\theta)\cos 2\phi,\qquad
F_\times=-\cos\theta\sin 2\phi.
\tag{10}
\]

For a normally incident wave and one-way travel time \(\tau=L/c\), the full Michelson plus response is \(e^{-i2\pi f\tau}\operatorname{sinc}(2f\tau)\). Its nulls occur at nonzero integer multiples of \(1/(2\tau)\); the cross response vanishes for the chosen axes. Both the complex phase and these nulls are tested, along with the full arbitrary-angle round-trip formula, not merely absolute antenna plots.

Rotating the transverse axes by \(\psi\), using \(p'=p\cos\psi+q\sin\psi\), \(q'=-p\sin\psi+q\cos\psi\), rotates the two response components by \(2\psi\). Their summed squared magnitudes stay invariant. Translating every node by \(a\) multiplies every timing response by \(e^{-i\omega k\cdot a/c}\); negative frequency conjugates the response. Subdividing a straight physical ray cannot change its integral. Each property has a fresh executable check.

In the DC/small-antenna limit, for an opening angle \(\zeta\), integration of the TT tensor projector over a uniform sky gives \(\langle|F_+|^2+|F_\times|^2\rangle=\frac{4}{5}D:D=\frac25\sin^2\zeta\). The independent angular quadrature obtains 0.4 for a right angle and 0.3 for a 60-degree triangle. These are sums over both polarizations, with a \(1/(4\pi)\) sky mean; they are not the normalized ORF convention \(\gamma(0)=1\).

## 5. Static unequal-arm TDI identity and scope

Let \(A=(0\to1\to0)\), \(B=(0\to2\to0)\), with round-trip times \(\tau_A,\tau_B\). Write \(D_A=e^{-i\omega\tau_A}\), \(D_B=e^{-i\omega\tau_B}\). Chronological concatenation gives

\[
R_{AB}=D_B R_A+R_B,\quad R_{BA}=D_A R_B+R_A,
\quad X_{\rm timing}=R_{AB}-R_{BA}=(D_B-1)R_A-(D_A-1)R_B.
\tag{11}
\]

The suite checks (11) for unequal static arms against independent ray integrals. Both complete paths have equal total length. For equal arms, the library's total-path strain normalization gives \(X_{\rm strain}=\frac12(D-1)R_{\rm Michelson,strain}\). This factor, including its phase, is tested. Reversing the two raw thesis-style path arrays interchanges \(AB\) and \(BA\) and reverses this definition of \(X\)'s sign; its power is unchanged.

The thesis attributes these first-generation paths to Armstrong, Estabrook & Tinto (1999), [DOI 10.1086/308110](https://doi.org/10.1086/308110). The identity above is our explicit frozen-delay algebra, not a claim to reproduce a particular full instrument convention or prove laser-noise cancellation in jax-gw. Rotation and time-dependent arm delays require additional treatment; see the primary [Tinto, Dhurandhar & Malakar (2023) paper](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.107.082001). No full second-generation TDI, A/E/T, fractional-frequency channel, or noise calibration has been validated here.

Even the zeroth-order light time differs when endpoints move during a ray. For reception at time zero, let a receiver be fixed at \(x=L\) and an emitter move as \(x_e(t)=vt\). Its emission-to-reception interval solves \(c\tau=L+v\tau\), hence \(\tau=L/(c-v)\). A frozen snapshot gives \(L/c\). For \(L/c=1\) second and \(v/c=10^{-4}\), the discrepancy is \(1.00010001\times10^{-4}\) seconds. This analytic example establishes the approximation's boundary; it is not an error estimate for a particular LISA orbit or a moving-node GW response validation.

## 6. Thesis source audit and corrections

The supplied dissertation is **Contributions to Future Detections of a Gravitational-Wave Background**, Ioannis Michaloliakos, University of Florida, 2024 (`exampleMasterFile.tex`, lines 62–68). The relevant original material is in `chapter2.tex` and `chapter3.tex`, with references in `referenceFile.bib`. No thesis file was changed.

| Location in supplied thesis source | Observation | Correction / interpretation |
|---|---|---|
| `chapter2.tex:79–90`, `eq:plane-wave` | Uses \(e^{-i\omega(t-n\cdot x/c)}\) and explicitly calls \(n\) propagation direction. | This differs from the response chapter's Fourier and sky-direction convention. With the same tensors, use \(R_{\rm chapter2}(f,n)=R_{\rm code}(-f,k=n)\). |
| `chapter3.tex:418–432`, `strainFromResponseF` and one-way expression | Uses positive-time Fourier synthesis and \(t+n\cdot r/c\), as in the standard source-direction convention. | Set \(n=-k\), as in (1)–(5). State the convention change rather than citing Chapter 2 as identical. |
| `chapter3.tex:423–424`, `responseDef` | In its convolution, \(\tau\) is a time, but the exponent divides both \(\tau\) and a spatial dot product by \(c\). | The dimensionally consistent exponent is \(-i\omega[\tau+n\cdot y/c]\). |
| `chapter3.tex:434–450`, cumulative lookback definitions and `deltaTgeneral` | The prose defines remaining length from node \(k\), while formulas use a one-index-shifted quantity. | Use \(B_j\) in (6)–(7). Alternatively redefine \(\tilde L_k=\sum_{m=k}^M L_m\), with \(\tilde L_{M+1}=0\), and use \(\tilde L_2\), not \(\tilde L_1\), for the first segment's delay at line 440. |
| `chapter3.tex:450`, `eq:jaxgw_pairwiseResponse` | Retains \(e^{i\omega t}\) in a frequency response although `strainFromResponseF` already factors it out. | Remove that carrier factor from \(R(f,n)\). A separate slow epoch parameter may remain for a snapshot geometry. |
| `chapter3.tex:523–528`, two TDI-X paths | Chronological arrows reverse the raw code traversal interpretation. | Explicitly distinguish physical arrow order from lookback arrays and document the channel sign. |

These source issues do not imply that the implemented sinc or delay factors are wrong: the fresh physical checks pass when the code's actual conventions are respected. The thesis's antenna and TDI magnitude figures are historical qualitative evidence, not new tests of generic path order, phase, moving nodes, or derivative correctness.

## 7. Independent reference design and numerical meaning

`verification/reference.py` imports only NumPy. It constructs TT tensors and evaluates the complex field directly at 64-point Gauss–Legendre nodes on each physical segment, setting final reception to zero. It never calls a production antenna, transfer, pair-indexing, or delay function to build the expected response. A separate 128-point evaluation checks quadrature convergence. The adapter alone reverses physical paths and converts light-second coordinates to AU, then calls the production pipeline. Actual and expected arrays have deliberately unequal numbers of epochs, sky directions, and frequencies to expose axis mistakes.

The algebraic comparators test additional facts: the DC detector tensor, source-angle plus/cross formulas, the published finite-frequency round trip, polarization and Euclidean symmetries, and static TDI delay composition. A zero-input check is identified as a linearity sanity check, not independent evidence of physical accuracy. The low-frequency test uses a finite error bound and reports a convergence slope; it is not lumped into machine-precision comparisons.

Float64 is explicitly enabled before constructing JAX arrays. All geometric tests use light-second coordinates converted with the code's `C_IN_AU_PER_S=0.0020039888`. The constant differs from exact SI c divided by the exact SI AU by approximately \(-2.046\times10^{-9}\) fractionally. This separates a small unit rounding issue from response-equation validation. No GPU or expensive stochastic computation is required.

Read the [runnable suite instructions](README.md) to repeat the calculation and generate the revision-specific physics and execution-contract JSON reports.

# What Can One LISA Cartwheel Actually See? Multipoles, Parity, Frequency, and the $\ell = 13$ Null

**Provenance check up front:** Every equation, rank certificate, singular value, and SNR figure below comes directly from [README.md](../experiments/lisa-cartwheel-revised-20261212/README.md), [PROOF.md](../experiments/lisa-cartwheel-revised-20261212/PROOF.md), [model.py](../experiments/lisa-cartwheel-revised-20261212/model.py), [forecast.json](../experiments/lisa-cartwheel-revised-20261212/results/forecast.json), [precision.csv](../experiments/lisa-cartwheel-revised-20261212/results/precision.csv), and [witness.json](../experiments/lisa-cartwheel-revised-20261212/results/witness.json), cross-checked against independent raw-TDI `audit_lisa.py` verification. Direct Python runs through $\ell = 13$ used `model.py` (`nt = 59`, constant stationary noise $h = 0$).

Crucially, **your low-frequency intuition (that LISA practically sees only $\ell = 2, 4$) and the $\ell \le 12$ / $\ell = 13$ theorem are both exact.** There is no contradiction: **noiseless algebraic rank** and **finite-SNR astrophysical sensitivity** live at opposite ends of LISA's frequency band.

---

## Page 1 — The Big Picture: Why $\ell = 2, 4$ Intuition and the $\ell = 13$ Theorem Both Hold

In the **long-wavelength limit** ($x = 2\pi f\tau \ll 1$, where $\tau = L/c \approx 8.34\,\mathrm{s}$ and transfer frequency $f_* = c/(2\pi L) \approx 19\,\mathrm{mHz}$ for $L = 2.5\,\mathrm{Gm}$), each LISA TDI channel acts as a co-located planar quadrupole detector. Its sky response is strictly **parity-even** and terminates at $\ell \in \{0, 2, 4\}$: every odd $\ell$ and every $\ell > 4$ vanishes identically.

Two physical ingredients unlock odd $\ell$ and $\ell > 4$ when the long-wavelength approximation is dropped:

1. **Finite-arm light-travel phase unlocks $\ell > 4$:** Once $x = 2\pi f\tau$ is non-negligible ($f \sim 10\text{–}85\,\mathrm{mHz}$), the propagation factor $e^{i\mathbf{k}\cdot\mathbf{r}}$ along each $2.5\,\mathrm{Gm}$ link introduces arbitrarily high powers of $\hat{\mathbf{k}}$, removing the $\ell = 4$ ceiling.
2. **Imaginary cross-covariance unlocks odd $\ell$:** Separate vertices have a nonzero baseline $\mathbf{b}_{ij}$, so cross-correlations $\langle X_i X_j^*\rangle$ carry $e^{i 2\pi f\,\hat{\mathbf{k}}\cdot\mathbf{b}_{ij}/c}$. Under sky inversion $\hat{\mathbf{k}} \mapsto -\hat{\mathbf{k}}$, $\cos$ is **even** ($\to \mathrm{Re}\,XY$ sees even $\ell$) while $i\sin$ is **odd** ($\to \mathrm{Im}\,XY$ sees odd $\ell$).

| Regime (constant noise $h = 0$, monopole removed) | Bandlimit $L$ | Non-monopole rank | What Survives Algebraically | Practical Finite-SNR Reality |
| :--- | :---: | :---: | :--- | :--- |
| **Long-wavelength ($f = 0$)** | $4$ | **`13 / 24`** | Only $\ell = 2$ ($m \ne 0$) and $\ell = 4$ | Exact match to $\ell = 2, 4$ intuition |
| **Real covariance only ($f = 10\,\mathrm{mHz}$)** | $4$ | **`14 / 24`** | All even modes ($\ell = 2, 4$ incl. $(2,0)$) | Every odd $\ell$ identically zero |
| **Full complex $XYZ$ (1 freq, $L \le 12$)** | $12$ | **`168 / 168`** | All even and odd modes through $\ell = 12$ | Invertible noiselessly; cond $\ge 2.27\times 10^7$ |
| **Full complex $XYZ$ (1 freq, $L = 13$)** | $13$ | **`194 / 195`** | 1D exact null mixing 7 odd zonals + $(7,6)$ | Exact zero even with infinite SNR |
| **Full complex $XYZ$ (2 freqs, $L = 13$)** | $13$ | **`195 / 195`** | Full rank for common spectral shape | SNR distance still $\sim 5.93\times 10^{-6}$ |

**One-sentence takeaway:** Keeping finite-arm phases and $\mathrm{Im}\,XY$ makes the noiseless map-making matrix algebraically full-rank through $\ell = 12$ (breaking sharply at $\ell = 13$), yet for a binary-like $f^{-7/3}$ spectrum at realistic SNR, LISA still practically only sees $\ell = 2$ and $\ell = 4$.

---

## Page 2 — Exact Mathematical Setup & The Dictionary Back to LIGO Notation

### 1. Definitions (Every Symbol Explicitly)

* **Sky intensity $I(\hat{\mathbf{k}})$:** Unpolarized GW background intensity as a function of unit propagation direction $\hat{\mathbf{k}} \in S^2$ in ecliptic coordinates, bandlimited at maximum multipole $L$:
  $$I(\hat{\mathbf{k}}) = \sum_{\ell=0}^{L}\sum_{m=-\ell}^{\ell} a_{\ell m}\, S_{\ell m}(\hat{\mathbf{k}}), \qquad \mathbf{a} \in \mathbb{R}^{(L+1)^2},$$
  where $S_{\ell m}$ are unit-RMS real spherical harmonics: $S_{\ell 0} = \sqrt{4\pi}\,Y_{\ell 0}$, $S_{\ell, +|m|} = \sqrt{8\pi}\,\mathrm{Re}\,Y_{\ell |m|}$, and $S_{\ell, -|m|} = \sqrt{8\pi}\,\mathrm{Im}\,Y_{\ell |m|}$.
* **Body-frame TDI covariance beam $K_{ij}(f, \hat{\mathbf{k}})$:** For TDI channels $i, j \in \{X, Y, Z\}$ with complex polarization responses $H_i^P(f, \hat{\mathbf{k}})$ ($P \in \{+, \times\}$) evaluated in LISA's fixed equilateral triangle frame ($\tau = 2.5\times 10^9 / 299792458\,\mathrm{s}$):
  $$K_{ij}(f, \hat{\mathbf{k}}) \equiv \frac{1}{2}\sum_{P \in \{+, \times\}} H_i^P(f, \hat{\mathbf{k}})\, H_j^P(f, \hat{\mathbf{k}})^*, \qquad B_{ij,\ell n}(f) \equiv \frac{1}{4\pi}\int_{S^2} K_{ij}(f, \hat{\mathbf{k}})\, Y_{\ell n}(\hat{\mathbf{k}})\, d\Omega.$$
* **Annual cartwheel orbit $R(\alpha)$:** Parameterized by orbital phase $\alpha = 2\pi t / T_{\mathrm{yr}} \in [0, 2\pi)$, fixed inclination $\beta = \pi/3$, and initial roll $\gamma$ (set $\gamma = 0$ without changing singular values):
  $$R(\alpha) = R_z(\alpha)\, R_y(\beta)\, R_z(\gamma - \alpha).$$
* **Expected $3\times 3$ Hermitian covariance $C_{ij}(f, \alpha) = \mathbb{E}[X_i X_j^*]$:**
  $$C_{ij}(f, \alpha) = N_{ij}(f) + S_h(f)\,\frac{1}{4\pi}\int_{S^2} K_{ij}\!\big(f, R(\alpha)^{-1}\hat{\mathbf{k}}\big)\, I(\hat{\mathbf{k}})\, d\Omega,$$
  where $N_{ij}(f)$ is an **arbitrary unknown stationary Hermitian noise matrix** (independent of $\alpha$) and $S_h(f) > 0$ is the common spectral factor.

### 2. Annual Harmonic Expansion and the Joint Linear Operator $\mathcal{M}_L(f)$

Rotating sky harmonics into the spacecraft body frame uses the Wigner $D$-matrix identity $Y_{\ell m}(R(\alpha)\hat{\mathbf{k}}) = \sum_{n=-\ell}^{\ell} d^\ell_{mn}(\beta)\, e^{i(m-n)\alpha}\, Y_{\ell n}(\hat{\mathbf{k}})$. Taking the annual Fourier transform $C_{ij}^{(k)}(f) \equiv \frac{1}{2\pi}\int_0^{2\pi} C_{ij}(f, \alpha)\, e^{-ik\alpha}\, d\alpha$ for $k \in \{-2L, \dots, 2L\}$ turns the integral into a finite sum:

$$C_{ij}^{(k)}(f) = N_{ij}(f)\,\delta_{k,0} + S_h(f)\sum_{\ell=0}^{L}\sum_{\substack{m,n:\; m-n=k \\ |m|,|n|\le\ell}} d^\ell_{mn}(\beta)\, B_{ij,\ell n}(f)\, a_{\ell m}^{\mathbb{C}},$$

where $a_{\ell m}^{\mathbb{C}}$ are the complex-basis sky coefficients linearly equivalent to $\mathbf{a}$. Removing the DC harmonic $k = 0$ (which eliminates both $N_{ij}(f)$ and the $\ell = 0$ monopole; for annual drift $h = 1$, remove $|k| \le 1$) and packing the 9 real coordinates of each Hermitian matrix ($XX, YY, ZZ$, $\sqrt{2}\,\mathrm{Re}\,XY, YZ, ZX$, and $\sqrt{2}\,\mathrm{Im}\,XY, YZ, ZX$) across all kept $k$ defines the **joint design matrix** $\mathcal{M}_L(f)$:

$$\mathbf{d}(f) = \mathcal{M}_L(f)\,\mathbf{a}_{1:L}, \qquad \mathbf{a}_{1:L} \in \mathbb{R}^{(L+1)^2 - 1}.$$

### 3. Dictionary Back to LIGO Notation & Literature Lineage

**Why you rarely see this notation in LIGO papers:** the body-frame moment $B_{ij,\ell n}(f)$ **is literally the overlap reduction function $\gamma_{ij,\ell n}(f)$** in the detector's rest frame. LIGO simply undergoes pure Earth rotation $R_z(\omega_\oplus t)$ with zero tilt ($\beta = 0$) and no counter-rotation, so $d^\ell_{mn}(0) = \delta_{mn}$ collapses the entire sum to a single exponential:

$$\boxed{\sum_{n=-\ell}^{\ell} d^\ell_{mn}(\beta)\, e^{i(m-n)\alpha}\, B_{ij,\ell n}(f) \;\xrightarrow{\;\text{LIGO (pure } R_z)\;}\; e^{im\omega_\oplus t}\,\gamma_{ij,\ell m}(f).}$$

In addition, LIGO pairs are physically separate sites with uncorrelated noise, avoiding the shared-link $3\times 3$ Hermitian noise matrix $N_{ij}(f)$. This Wigner-$d$ / covariance-harmonic formalism dates back ~20 years before LIGO's modern radiometer papers:
- **Foundations (2001–2006):** Cornish (2001, [astro-ph/0105374](https://arxiv.org/abs/astro-ph/0105374)); Seto (2004, [gr-qc/0403014](https://arxiv.org/abs/gr-qc/0403014)) & Seto & Cooray (2004, [astro-ph/0403259](https://arxiv.org/abs/astro-ph/0403259)); **Kudoh & Taruya (2005, [gr-qc/0411017](https://arxiv.org/abs/gr-qc/0411017))**, **Taruya & Kudoh (2005, [gr-qc/0507114](https://arxiv.org/abs/gr-qc/0507114))**, and **Taruya (2006, [gr-qc/0607080](https://arxiv.org/abs/gr-qc/0607080))** (establishing parity, $\mathrm{Im}\,AE/AT/ET$, $(2,0)$ degeneracy, and SVD inversion).
- **Modern LISA TDI:** Contaldi et al. (2020, [2006.03313](https://arxiv.org/abs/2006.03313)) and **Bartolo et al. (2022, [2201.08782](https://arxiv.org/abs/2201.08782), LISA Cosmology WG, §§3–4 & App. A)**. The Dec 12 note adds the exact noiseless rank theorem against *arbitrary* stationary Hermitian $N_{ij}(f)$ and the sharp $\ell = 13$ null.

---

## Page 3 — The Frequency Catch-22: Geometry vs. Physical SNR Across $(\ell, \lvert m \rvert)$ and $f$

Practical LISA observations face a sharp **frequency Catch-22**: the **geometry** becomes well-conditioned at high frequency ($f \gtrsim 25\,\mathrm{mHz}$), while the **astrophysical signal-to-noise** lives at low frequency ($f \sim 3\,\mathrm{mHz}$).

All numbers below are for $L = 4$ after marginalizing all other modes through $L = 4$ and unknown constant noise ($h = 0$):
- **`integrated` (Physical SNR per unit sky RMS, $1/\sigma_{\ell m}$):** 1 Julian year, `0.4 mHz` bandwidth, compact-binary-like strain PSD $S_h(f) = 10^{-40}(f/3\,\mathrm{mHz})^{-7/3}\,\mathrm{Hz}^{-1}$, and LISA noise (`15 pm` optical + `3 fm s⁻²` test-mass per $\sqrt{\mathrm{Hz}}$).
- **`reduced` (Pure geometry):** strips out $S_h(f)$ and detector noise so only the finite-arm beam ($x = 2\pi f\tau \approx 0.16, 0.52, 1.31, 2.36$ at `3, 10, 25, 45 mHz`) remains.

### Physical Marginal SNR ($1/\sigma_{\ell m}$, $h = 0$, Unit Sky RMS)

| Mode $(\ell, \lvert m \rvert)$ | Low-$x$ scaling | **3 mHz** | **10 mHz** | **25 mHz** | **45 mHz** | **Split** *(4 bands)* |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`(2,1)`** | $O(1)$ | **7.60** | **1.20** | 0.105 | 0.0057 | **3.86** |
| **`(2,2)`** | $O(1)$ | **6.60** | **1.05** | 0.092 | 0.0047 | **3.35** |
| **`(4,0)`–`(4,3)`** | $O(1)$ | **1.32–1.78** | 0.21–0.28 | 0.018–0.023 | 0.0019–0.0029 | 0.67–0.90 |
| **`(3,0)`–`(3,2)`** | $O(x)$ | 0.17–0.20 | 0.09–0.11 | 0.021–0.025 | 0.0039–0.0049 | 0.10–0.12 |
| **`(4,4)`** | $O(1)$ *(small)* | 0.16 | 0.029 | 0.0048 | 0.0016 | 0.082 |
| **`(1,0)`** *(axial dipole)* | $O(x^3)$ | 0.018 | 0.021 | 0.013 | 0.0048 | 0.016 |
| **`(2,0)`** *(axial quad)* | $O(x^2)$ | 0.0093 | 0.016 | 0.0092 | 0.0019 | 0.011 |
| **`(3,3)`** | $O(x^3)$ | 0.0092 | 0.0094 | 0.0056 | 0.0021 | 0.0072 |
| **`(1,1)`** *(eq. dipole)* | $O(x^3)$ | 0.0053 | 0.0062 | 0.0036 | 0.0013 | 0.0045 |
| *Eigen-directions > 1* | — | **11 / 24** | **4 / 24** | **0 / 24** | **0 / 24** | **4 / 24** |

### Scale-Free Geometric Sensitivity (`reduced`, $h = 0$, No Spectrum or Noise Curve)

| Mode $(\ell, \lvert m \rvert)$ | **3 mHz** | **10 mHz** | **25 mHz** | **45 mHz** | **Split** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`(2,1)`** | **0.425** | **0.387** | **0.216** | 0.0281 | **0.308** |
| **`(4,2)`** | 0.0997 | 0.0895 | 0.0451 | 0.0157 | 0.0715 |
| **`(3,2)`** | 0.0113 | 0.0345 | 0.0520 | 0.0254 | 0.0341 |
| **`(2,0)`** | `5.19e-4` | 0.00525 | 0.0189 | 0.0107 | 0.0114 |
| **`(1,0)`** | `5.97e-5` | 0.00206 | 0.0214 | **0.0363** | 0.0214 |
| **`(1,1)`** | `1.72e-5` | `5.95e-4` | 0.00610 | 0.00891 | 0.0060 |
| *Geometric cond. number* | **24,825** | **656** | **36.5** | **4.32** | **51.8** |

**What jumps out:**
- **At `3 mHz` (where LISA has SNR > 1):** Literally the *only* modes clearing SNR 1 are **`(2,1)` (`7.60`), `(2,2)` (`6.60`), and `(4,0)`–`(4,3)` (`1.32–1.78`)**.
- **Why `(1,0)` and `(2,0)` peak at `10 mHz`:** From `3 → 10 mHz`, their geometric $x^3$/$x^2$ growth briefly beats the $f^{-7/3}$ falloff, nudging `(1,0)` from `0.018 → 0.021` and `(2,0)` from `0.0093 → 0.016` — still `~50–100×` below `3 mHz` $\ell = 2$.
- **At `45 mHz` (best geometry):** `cond = 4.32` and `(1,0)` even beats `(2,1)` geometrically (`0.0363` vs `0.0281`), yet $f^{-7/3}$ + optical noise collapses every physical SNR below `0.006`.
- **Annual noise drift ($h = 1$, 1 cycle/yr):** Kills `(1,0)` identically and collapses **`(2,1)` from `7.60 → 0.0031`** (`~2,450×` drop!), `(3,2)` `0.20 → 0.023`, and `(4,3)` `1.66 → 0.27`, leaving `(2,2)` (`6.60`) and `(4,0)`–`(4,2)` (`1.32–1.78`) untouched.

---

## Page 4 — Crossing the $\ell = 4$ Cliff: Full $\ell = 1 \dots 13$ Sensitivity & Single-Mode vs. Joint Inversion

### 1. Per-$\ell$ Sensitivity Through $\ell = 13$ (Max over $m$, $h = 0$)

To see all three transitions — $\ell = 2, 4$ dominance, the cliff past $\ell = 4$, and what happens up to $\ell = 13$ — compare the single-mode column norms $\|\mathcal{M}_{13}(f)\,\mathbf{e}_{\ell m}\|_2$ (taking the maximum over $m$ for each $\ell$):

| $\ell$ | Parity | Geom `f = 0` *(LWL)* | Geom `3 mHz` | Geom `45 mHz` | Geom `85 mHz` | Phys `3 mHz` | Phys `10 mHz` | Phys `45 mHz` | Phys `85 mHz` |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | odd | **`0`** (`1.5e-16`) | `5.97e-5` | `3.70e-2` | `2.64e-2` | `1.83e-2` | `2.15e-2` | `4.87e-3` | `7.94e-4` |
| **2** | **even** | **`4.31e-1`** | **`4.27e-1`** | `2.90e-2` | `3.51e-2` | **`7.66`** | **`1.21`** | `6.05e-3` | `1.14e-3` |
| **3** | odd | **`0`** (`2.2e-16`) | `1.13e-2` | `2.54e-2` | `2.93e-2` | `2.03e-1` | `1.07e-1` | `4.92e-3` | `8.82e-4` |
| **4** | **even** | **`1.01e-1`** | **`9.99e-2`** | `1.66e-2` | `2.09e-2` | **`1.79`** | `2.80e-1` | `2.93e-3` | `5.38e-4` |
| **5** | odd | `0` | `4.35e-4` | `7.23e-3` | `5.94e-3` | **`8.33e-3`** | `5.99e-3` | `9.59e-4` | `1.85e-4` |
| **6** | even | `0` | `2.03e-5` | `3.39e-3` | `6.32e-3` | `3.63e-4` | `6.46e-4` | `4.29e-4` | `2.01e-4` |
| **7** | odd | `0` | `1.17e-7` | `7.59e-4` | `3.11e-3` | `2.14e-6` | `1.45e-5` | `1.01e-4` | `9.37e-5` |
| **8** | even | `0` | `2.92e-9` | `1.45e-4` | `1.09e-3` | `5.27e-8` | `1.07e-6` | `2.57e-5` | `3.50e-5` |
| **9** | odd | `0` | `1.36e-11` | `1.95e-5` | `3.30e-4` | `2.45e-10` | `2.10e-8` | `3.70e-6` | `1.08e-5` |
| **10** | even | `0` | `7.93e-13` | `3.03e-6` | `9.69e-5` | `1.42e-11` | `3.10e-9` | `5.22e-7` | `3.34e-6` |
| **11** | odd | `0` | `1.28e-15` | `3.60e-7` | `2.20e-5` | `4.31e-14` | `2.54e-11` | `5.56e-8` | `6.81e-7` |
| **12** | even | `0` | `1.62e-15` | `5.40e-8` | `4.98e-6` | `7.54e-14` | `1.43e-12` | `7.82e-9` | `1.61e-7` |
| **13** | odd | `0` | `1.61e-16` | `5.16e-9` | `8.45e-7` | `5.34e-14` | `1.05e-14` | `7.03e-10` | `2.60e-8` |

Crossing $\ell = 4 \to 5$ at `3 mHz` causes an immediate **`215×` cliff** (`1.79 → 8.33e-3`), followed by `1–2` orders of magnitude loss per added multipole.

### 2. Single-Mode Sensitivity vs. Joint Inversion ($\sigma_{\min}$)

Notice that in the table above, $\ell = 13$ is **not** zero by itself (`8.45e-7` at `85 mHz`). The $\ell = 13$ theorem is about the **joint inversion** of all $(L_{\max}+1)^2 - 1$ modes simultaneously at one frequency:

- **Single-mode sensitivity:** fixes all other modes to zero and tests one column, $\|\mathcal{M}_L(f)\,\mathbf{e}_{\ell m}\|_2 > 0$.
- **Joint inversion:** tests whether $\mathcal{M}_L(f)$ is injective ($\ker\mathcal{M}_L(f) = \{\mathbf{0}\}$), i.e. whether **no nonzero combination** of modes cancels out simultaneously — measured by its smallest singular value:
  $$\sigma_{\min}\!\big(\mathcal{M}_L(f)\big) \equiv \min_{\|\mathbf{v}\|_2 = 1} \|\mathcal{M}_L(f)\,\mathbf{v}\|_2.$$

| Bandlimit $L_{\max}$ | Non-monopole modes | Geom `sv_min` (`10 mHz`) | Geom `sv_min` (`45 mHz`) | Geom `sv_min` (`85 mHz`) | Phys `sv_min` (`85 mHz`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1–2** | 3–8 | `5.95e-4` | `1.07e-2` | `7.61e-3` | `2.29e-4` |
| **3–4** | 15–24 | `5.95e-4` | `8.63e-3` | `2.80e-3` | `9.86e-5` |
| **5–6** | 35–48 | `1.28e-4` / `4.04e-6` | `8.71e-4` | `6.48e-4` | `1.98e-5` |
| **7–8** | 63–80 | `2.72e-8` / `1.54e-8` | `1.72e-5` | `6.44e-5` | `2.13e-6` |
| **9–10** | 99–120 | `4.39e-13` | `1.34e-7` | `1.48e-6` | `4.48e-8` |
| **11–12** | 143–168 | `1.33e-16` *(num. floor)* | `1.03e-10` | **`1.58e-9`** | **`4.75e-11`** |
| **13** | 195 | **`0`** (`7.6e-18`) | **`0`** (`8.2e-18`) | **`0`** (`8.5e-18`) | **`0`** (`2.7e-19`) |

Up through $L_{\max} = 12$, `sv_min` shrinks steeply but stays strictly positive (`1.58e-9` at `85 mHz`, `1.03e-10` at `45 mHz`). Right at **$L_{\max} = 13$**, it drops **9 orders of magnitude straight to exact mathematical zero** at every single frequency.

---

## Page 5 — Why Exactly $\ell = 13$? The Three Symmetries and the $7 \times 8$ Odd Collision

### 1. Three Exact Symmetries of an Equilateral Triangle

Every body-frame moment $B_{ij,\ell n}(f)$ obeys three exact selection rules:

1. **Planarity ($k_z \mapsto -k_z$):** $B_{ij,\ell n} = 0$ whenever $\ell + n$ is odd, forcing $n \equiv \ell \pmod 2$.
2. **Inversion ($\hat{\mathbf{k}} \mapsto -\hat{\mathbf{k}}$):** **Even $\ell$** enters only the real symmetric covariance ($\mathrm{Re}\,C_{ij}$: $XX, YY, ZZ$ and $\mathrm{Re}\,XY, YZ, ZX$); **odd $\ell$** enters only the imaginary antisymmetric cross-covariance ($\mathrm{Im}\,XY, YZ, ZX$). **All auto-spectra vanish identically for odd $\ell$.** *(Verified numerically at $L = 4, 10\,\mathrm{mHz}$: real-only rank = `14`, max odd leakage `3.41e-17`; imag-only rank = `10`, max even leakage `2.48e-18`.)*
3. **3-fold cyclic symmetry ($2\pi/3$ rotation):** Cycling $(X, Y, Z) \to (Y, Z, X)$ multiplies $B_{\cdot,\ell n}$ by $e^{2\pi i n/3}$, isolating a fixed residue $n \bmod 3$.

### 2. Solving Top-Down in $J = \ell + \lvert m \rvert$

Because $\lvert n \rvert \le \ell$, the highest annual harmonic produced by mode $(\ell, \lvert m \rvert)$ is $k = J \equiv \ell + \lvert m \rvert$ (attained uniquely at $n = -\ell$, $m = +\lvert m \rvert$). For two modes to collide at the same $k = m - n$, same parity ($\ell \bmod 2$), and same cyclic character ($n \bmod 3$), they must share $n \bmod 6$ — so their degrees must differ by a **multiple of 6**: $\ell_1 \equiv \ell_2 \pmod 6$.

- **$L \le 11$ (no collisions):** Candidate degrees at $k = J$ lie in $[\lceil J/2\rceil, \min(J, L)]$, an interval of width at most $\lfloor L/2\rfloor \le 5 < 6$. Solving downward from $J = 2L$ isolates every mode uniquely.
- **$L = 12$ (even collision resolved):** The first collision pairs $\ell = 6$ ($m = 6$) with $\ell = 12$ ($m = 0$) at $J = 12$. Because even $\ell$ appears in **two** independent channels ($XX$ and $\mathrm{Re}\,XY$), you get 2 equations for 2 unknowns; [PROOF.md](../experiments/lisa-cartwheel-revised-20261212/PROOF.md) gives the exact rational determinant $[t^{16}]\det[V_6, V_{12}] = -1061 / 128202902834131125000 \ne 0$.
- **$L = 13$ (exact $7 \times 8$ odd collision):** The first odd collision pairs $(7, 6)$ with $(13, 0)$ at $J = 13$. Restrict to odd modes with $m \in \{0, 6\}$ (zonals + $\cos 6\phi$) and $\ell + m \le 13$:
  - **8 unknowns:** the 7 odd zonals $(1,0), (3,0), (5,0), (7,0), (9,0), (11,0), (13,0)$ **plus** $(7,6)$.
  - **7 equations:** every mode produces only odd annual harmonics $k \in \{1, 3, 5, 7, 9, 11, 13\}$. Auto-spectra vanish, cyclic symmetry locks $\mathrm{Im}\,YZ$ and $\mathrm{Im}\,ZX$ to $\mathrm{Im}\,XY$, and reflection $k_x \mapsto -k_x$ (swapping $X \leftrightarrow Y$) makes each Fourier coefficient of $\mathrm{Im}\,XY$ purely **real** — leaving **1 real number per $k$**, or **7 equations total**.

Thus at every single frequency $f$, this closed block is a $7 \times 8$ real matrix:

$$M_{\mathrm{odd},13}(f) = \big[\,\underbrace{Z(f)}_{7\times 7}\;\big|\;\underbrace{\mathbf{b}(f)}_{7\times 1}\,\big] \quad\Longrightarrow\quad \boxed{\mathbf{v}(f) = \begin{pmatrix} -Z(f)^{-1}\mathbf{b}(f) \\ 1 \end{pmatrix} \in \ker \mathcal{M}_{13}(f).}$$

More generally, for odd $K \le L$, the same construction yields a quadratically growing null space:

$$\dim\ker_{\mathrm{odd}} \;\ge\; \sum_{1 \le s < K/12} \frac{K + 1 - 12s}{2}.$$

### 3. Explicit Witness at `85 mHz` and How Two Frequencies Break It

Constructing $I_\pm = 1 \pm \sum_j v_j S_j$ from [witness.json](../experiments/lisa-cartwheel-revised-20261212/results/witness.json) gives two strictly positive skies (both $\ge 0.20$) differing by **`20.1%`** (`0.2014`) RMS that match to **`3.09e-14`** relative Frobenius norm at `85 mHz` (`9.94e-15` after removing DC + annual drift). Because $\mathbf{v}(f)$ rotates with $x = 2\pi f\tau$, the same pair diverges to `4.80e-4` at `45 mHz` (`4.31e-5` at `93.7 mHz`).

Assuming a common spectral shape across frequency, stacking `45 + 85 mHz` builds a $14 \times 8$ block of full column rank `8`, lifting `sv_min` from **`8.53e-18 → 2.12e-8`** (rank **`194 → 195`**, cond `1.54e6`). In general, $\lceil L/12\rceil$ generic resolved frequencies suffice for any finite bandlimit $L$.

---

## Page 6 — Appendix: Honest Scope, Physical Limitations, and Companion Results

### A. Why This Is an Identifiability Boundary, Not an Operational LISA Map-Maker

1. **Severe ill-conditioning even below $\ell = 13$:** For $L = 12$ ($168$ non-monopole modes, reduced geometry), `cond = sv_max / sv_min` is **`2.94e15` at `10 mHz`** (`2.25e15` in the independent raw-TDI `audit_lisa.py` check), **`2.99e10` at `30 mHz`**, **`3.63e8` at `45 mHz`**, and **`2.27e7` at `85 mHz`**. Finite noise destroys invertibility far below $\ell = 12$.
2. **Practical invisibility of the $\ell = 13$ pair:** Resolving frequencies across `0.4 mHz` centered at `85 mHz` lifts the exact null mathematically, but gives a noise-weighted SNR distance of only **`2.48e-9`** (`5.93e-6` combining `0.2 mHz` each at `45` and `85 mHz`).
3. **Idealized rigid-triangle geometry:** The proof assumes frozen equal arms ($2.5\,\mathrm{Gm}$), 1st-gen TDI, no arm breathing, no data gaps, and no calibration errors. Adding just **`1%` unequal arms** (`audit_lisa.py`) lifts the exact `85 mHz` null from **`7.18e-16 → 1.45e-5`** (`1.11e-3` relative residual) — confirming the exact null is an ideal-symmetry artifact, though the residual stays tiny.
4. **Finite-cadence & aliasing bound:** Unaliased entrywise Fourier recovery requires $4L + 1$ equally spaced annual phases; separating parity/cyclic sectors first reduces this to $N_{\mathrm{sector}} = 1 + 2L + \max\{6\lfloor L/3\rfloor, h\}$ (`51` vs `53` at $L = 13, h = 1$). Fewer samples can alias catastrophically: at $L = 3, h = 1$ with 6 phases, changing initial roll from $\gamma = 0 \to \pi/6$ collapses the axial octupole column norm from `0.01286 → 9.19e-18`, dropping rank `14 → 13`.

### B. Companion Dec 12 LISA Results (One-Paragraph Map)

Two sibling studies complete the Dec 12 LISA identifiability picture: (1) for **finite sums of unknown power laws** across an open frequency band, boundary-delay residue proofs extend exact identifiability through **$\ell \le 62$** (still strictly idealized mathematically); and (2) for **two LISA-like constellations** measuring a **Stokes $V$ circular-polarization monopole** ([lisa-network-20261212](../experiments/lisa-network-20261212/README.md)), allowing unknown correlated stationary cross-noise **reverses** the preferred tilt geometry — opposite-tilt wins **`2.05×`** in SNR with clean cross-blocks, whereas equal-tilt wins **`4.93×`** with unknown stationary cross-noise (because equal tilt keeps the target symmetry sector at zero time mean).

### C. Master Summary Table

| Regime / Test | Bandlimit $L$ | Rank / Null | Key Metric | Practical Verdict |
| :--- | :---: | :---: | :--- | :--- |
| **Long-wavelength ($f = 0$, $h = 0$)** | $4$ | `13 / 24` | Only $\ell = 2$ (`0.431`), $\ell = 4$ (`0.101`) | Matches classic LWL picture |
| **`3 mHz` physical ($f^{-7/3}$, $h = 0$)** | $4$ | `11 / 24` SNR > 1 | `(2,1) = 7.60`, `(2,2) = 6.60`, `(4,m) = 1.32–1.78` | Only $\ell = 2, 4$ observable |
| **`3 mHz` annual drift ($h = 1$)** | $4$ | `(1,0)` killed | `(2,1): 7.60 → 0.0031`; `(2,2) = 6.60` | Kills $m = 0$ dipole & `2,450×` on `(2,1)` |
| **`45 mHz` physical ($f^{-7/3}$, $h = 0$)** | $4$ | `0 / 24` SNR > 1 | Best geom (`cond = 4.32`), max SNR `0.0057` | Spectrum + optical noise kill all modes |
| **`10–85 mHz` 1-freq (`h = 0`)** | $12$ | **`168 / 168`** | `cond = 2.94e15` (`10 mHz`) to `2.27e7` (`85 mHz`) | Algebraically invertible; noise-killed |
| **`85 mHz` 1-freq (`h = 0`)** | $13$ | **`194 / 195`** | `sv_min = 8.53e-18`; `20.1%` pair at `3.09e-14` | Exact $7\times 8$ odd-sector null |
| **`45 + 85 mHz` 2-freq (`h = 0`)** | $13$ | **`195 / 195`** | `sv_min = 2.12e-8`; SNR dist `5.93e-6` | Exact lift; physically unobservable |
| **`1%` unequal arms (`85 mHz`)** | $13$ | Null lifted | `sv_min/sv_max: 7.18e-16 → 1.45e-5` | Ideal symmetry broken, tiny residual |

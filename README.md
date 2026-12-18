# PC-541: Certified 1D Shear-Band Multiplicity Above $W = 11.25$ in Diffusive Johnson–Segalman Planar Couette Flow

## Summary

We construct a computer-assisted, exact rational/integer Newton–Kantorovich proof certifying a continuous branch of one-dimensional steady shear-banded states coexisting with homogeneous planar Couette flow over the Weissenberg interval

$$W \in [11.25,\; 11.930870]$$

for the diffusive Johnson–Segalman benchmark ($\delta = 1/100$, $\varepsilon = 1/1000$, $a = 1/2$) of Lewy, Fielding, Olmsted, and Kerswell (2026).

| Metric | Value |
|---|---|
| Certified interval | $[11.25,\; 11.930870]$ ($\Delta W_{\text{total}} = 0.680870$) |
| Published 1D ramp-down record | $W = 11.3$ ($\Delta W = 0.05$, comparison margin $0.05$, L3 threshold $11.35$) |
| Gain over baseline interval | **$13.62\times$** wider certified interval ($+0.630870$ above $11.3$) |
| Official checker verdict | `valid: true`, `level: "A"`, `milestone: "L3"`, `score: 11.93087`, `improves_record: true` |
| Discretization | $M = 481$ cosine modes per field, $12$ cubic Bernstein segments |
| Certificate size | `364,128` bytes (`0.364 MB`, limit `1.000 MB`) |
| Isolated verifier wall time | `127.97 s` (`python3 -I check.py`, limit `180 s`) |

Exact verbatim stdout from `check_output.txt`:

```json
{"valid": true, "level": "A", "milestone": "L3", "score": 11.93087, "objective": 11.93087, "improves_record": true, "message": "Certified a connected shear-band branch and the homogeneous state over W in [11.25, 11.930870]."}
```

---

## Physical Shear-Band Profiles

In dimensionless gap coordinate $t = (y + 1)/2 \in [0, 1]$ with cosine expansions $s(t) = \sum_{k=0}^{M-1} s_k \cos(k\pi t)$ and $r(t) = \sum_{k=0}^{M-1} r_k \cos(k\pi t)$ (which enforce $s'(\pm 1) = r'(\pm 1) = 0$ identically), the steady 1D diffusive Johnson–Segalman boundary value problem is

$$g(t) = W - 100\big(s(t) - s_0\big), \qquad (1 - \varepsilon \partial_y^2) s = g(1 - r), \qquad (1 - \varepsilon \partial_y^2) r = \frac{3}{4} g s,$$

where $B = (1 - \varepsilon \partial_y^2)^{-1}$ is diagonal in the cosine basis with entries $B_k = (1 + k^2 \pi^2 / 4000)^{-1}$.

Direct spectral Newton continuation at $M = 481$ provides numerical evidence that the single-interface shear-banded branch persists across $W \in [11.25, 16.0]$ (above the local minimum of the homogeneous constitutive curve $W/100 + W/(1 + 3W^2/4)$ at $W \approx 11.37003754$ — given by the larger root of $(1+x)^2 + 100(1-x) = 0$ with $x = 3W^2/4$ — and above the protocol-dependent 1D ramp-down transition reported at $W = 11.3$ in Lewy et al., which is not a nonexistence theorem). Note that the computer-assisted proof itself certifies the branch only on $[11.25, 11.930870]$; continuation up to $W = 16.0$ is numerical support only:

- **Selected total shear stress plateau**: $\Sigma_{\text{tot}} = \delta W + s_0 = 0.32960174$ (constant to $8$ digits across $W \in [11.25, 16.0]$).
- **Low-shear bulk band**: $g_L = 0.35723$ (strictly inside $(0, 1)$ on $t \in [1/8, 3/8]$).
- **High-shear bulk band**: $g_H = 28.24794$ (strictly above $15$ on $t \in [3/4, 7/8]$).
- **Interface width (10%–90% of $g_H - g_L$)**: $\Delta t_{10\text{--}90} = 0.01343$ (reflecting the diffusion length $\ell \sim \sqrt{\varepsilon} / 2 \approx 0.0158$).
- **Lever-rule interface migration**: $t^*(W) \approx t^*(11.25) - (W - 11.25)/(g_H - g_L)$ with $dt^*/dW = -0.03585$, moving smoothly from $t^* = 0.6094$ at $W = 11.25$, through $t^* = 0.5859$ at $W = 11.93087$, to $t^* = 0.4395$ at $W = 16.0$ (remaining well inside $(3/8, 3/4)$ throughout).
- **Spectral decay**: At $M = 481$, $|s_{480}| \approx 1.6 \times 10^{-11}$ and $|r_{480}| \approx 8.7 \times 10^{-12}$, with total Wiener-algebra norm $\|s\|_1 + \|r\|_1 \approx 2.91 < 4$.

---

## Mathematical Formulation & Certification Strategy

The V3 verifier certifies existence and continuity of an exact branch $x^*(W(v))$ on each segment $[W_L, W_R]$ ($v \in [0, 1]$) inside an explicit $\ell^1$ ball of radius $r$ around a cubic Bernstein center $x(v) = \sum_{i=0}^3 \binom{3}{i} v^i (1-v)^{3-i} x_i$, using a fixed quadratic Bernstein approximate inverse $A(v)$ interpolating $DF_{\text{fin}}(0)^{-1}$, $DF_{\text{fin}}(1/2)^{-1}$, and $DF_{\text{fin}}(1)^{-1}$. Existence requires uniform contraction $Z_1 < 1$ and the Newton–Kantorovich discriminant condition

$$\rho := \frac{4 Y Z_2}{(1 - Z_1)^2} < 1, \qquad r = \frac{1 - Z_1}{2 Z_2},$$

together with interior shear-rate layer bounds $0 < g < 1$ on $t \in [1/8, 3/8]$ and $g > 15$ on $t \in [3/4, 7/8]$ certified across all four Bernstein controls (including grid, slope, and $100 r$ error margins).

### Empirical Segment-Width Bottlenecks in the Explored Family (No Proved Hard Ceiling)

Although numerical continuation of the single-interface branch extends to $W = 16.0$, three empirical bottlenecks were observed for our explored family of cubic Bernstein segments under `check.py`'s degree-(3, 2) enclosure:

1. **Fourier far-tail contribution**: At $M = 481$ (the maximum allowed mode count), $\|DG\|_1 \approx 331.6$ and $B_{481} \approx 1.749 \times 10^{-3}$, giving `far_tail` $\approx 0.575\text{--}0.581$ along our constructed controls.
2. **Small translation singular value and quadratic preconditioner**: Along our single-interface branch, the Jacobian has an isolated small singular value $\sigma_{\min}(J) \approx 0.01991$ (next singular value $\approx 0.735$), giving $\|A\|_1 \approx 65.6$ and $Z_2 \approx 4340\text{--}4535$. For our explored controls, the degree-5 Bernstein contraction term $C_1 = \|\frac{3}{5} A_0 J_1 + \frac{2}{5} A_1 J_0 - I\|_1$ grows roughly as $O(\Delta W^3)$, overtaking `far_tail` near $\Delta W \approx 0.057$, reaching $0.827$ at $\Delta W = 0.065$, and exceeding $1.0$ by $\Delta W = 0.069$.
3. **Degree-8 Bernstein residual**: Along our explored controls, $Y$ scales roughly as $O(\Delta W^4)$ and approaches the discriminant cap $(1 - Z_1)^2 / (4 Z_2) \approx 9.9 \times 10^{-6}$ around $\Delta W \approx 0.057$.

Empirically, for our explored family of 12-segment chains, these bottlenecks place the reachable endpoint near $W_{\text{end}} \approx 11.93\text{--}11.94$. **This is an empirical estimate / conjecture for the explored family, not a proved global upper bound**: as clarified in community review #2703 (Xinglang Zhang & Zhiqing Cui), neither the scalar minimax residual `3/160`, nor single-point singular values and asymptotic $O(\Delta W^3)/O(\Delta W^4)$ scaling, nor linearized LP duals furnish a global lower bound over all admissible 12-segment chains after nonlinear corrections, inverse interpolation, and branch choice.

### Bernstein-8 Minimax Collocation & Alternating Sparse LP Optimization

Standard cubic Hermite interpolation fails even at $\Delta W = 0.05$ ($\rho = 2.50 > 1$) because the degree-8 Bernstein elevation of $v^2(1-v)^2$ has peak coefficient $3/35 \approx 0.085714$. Chebyshev $T_4$ interpolation has peak degree-8 Bernstein coefficient $3/128 \approx 0.023438$ (yielding $\rho = 0.689$ at $\Delta W = 0.05$ and failing at $\Delta W = 0.055$).

To construct the certified chain through `11.930870`, `solve_and_certify.py` combines three techniques:

1. **Scalar degree-8 Bernstein minimax collocation nodes**: For monic degree-4 polynomials elevated to the degree-8 Bernstein basis, the unique scalar minimax polynomial $v^4 - 2v^3 + \frac{13}{10}v^2 - \frac{3}{10}v + \frac{3}{160}$ has peak coefficient $3/160 = 0.018750$ (**$4.57\times$** smaller than Hermite and **$1.25\times$** smaller than Chebyshev $T_4$), achieved at the four collocation nodes
   $$v \in \{0.09845642,\; 0.30311740,\; 0.69688260,\; 0.90154358\}.$$
   (This is an exact scalar minimax property used as an initializer; continuity across adjacent segments of differing widths is enforced explicitly by shared junction controls $x_3^{(m)} = x_0^{(m+1)}$.)
2. **Alternating interior & junction sparse LP refinement**: Linearizing $A(v) F(x + \delta x) \approx P(v) + E_{3\to 8}\,\delta x$, we alternate HiGHS sparse LPs minimizing $\max_{m=0..8} \|P_m + (E_{3\to 8} \delta x)_m\|_1$ over interior controls $(x_1, x_2)$ of each segment and over each shared junction $x_3^{(m)} = x_0^{(m+1)}$ weighted by adjacent-segment sensitivities $4 Z_2 / (1 - Z_1)^2$. This reduces $Y$ by an additional $\sim 4\%$ within the linearized subproblem (not a global dual bound on the full nonlinear problem).
3. **Adaptive non-uniform segment widths**: Outer adaptive passes tune all 12 segment widths in $10^{-5}$ Weissenberg steps so every segment achieves a uniform safety margin ($\rho \in [0.9508, 0.9729]$). Community review #2703 independently confirmed the certified branch through `11.930870` via a separate weighted $\ell^1$ contraction proof.

---

## Per-Segment Exact Certified Verifier Bounds

All values below were extracted directly from the isolated verifier's exact integer / `Fraction` arithmetic on `submission/certificate.json` ($M = 481$, $12$ segments):

| Seg | $W_{\text{left}}$ | $W_{\text{right}}$ | $\Delta W$ | $Z_1$ | `far_tail` | Margin $1 - Z_1$ | $Z_2$ | $Y$ | Radius $r$ | $\rho = \frac{4YZ_2}{(1-Z_1)^2}$ | Certified $g_{\text{low}}$ | Certified $g_{\text{high,min}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.250000 | 11.307190 | 0.057190 | 0.58046 | 0.58046 | 0.41954 | 4390.8 | 9.7382e-06 | 4.778e-05 | 0.97171 | $[0.1808, 0.5337]$ | 28.0715 |
| 2 | 11.307190 | 11.364010 | 0.056820 | 0.57983 | 0.57983 | 0.42017 | 4414.0 | 9.7140e-06 | 4.760e-05 | 0.97149 | $[0.1809, 0.5336]$ | 28.0716 |
| 3 | 11.364010 | 11.420880 | 0.056870 | 0.57836 | 0.57836 | 0.42164 | 4418.5 | 9.7428e-06 | 4.771e-05 | 0.96857 | $[0.1809, 0.5336]$ | 28.0716 |
| 4 | 11.420880 | 11.477870 | 0.056990 | 0.57841 | 0.57841 | 0.42159 | 4379.2 | 9.8718e-06 | 4.814e-05 | 0.97291 | $[0.1809, 0.5336]$ | 28.0717 |
| 5 | 11.477870 | 11.534660 | 0.056790 | 0.57913 | 0.57707 | 0.42087 | 4405.2 | 9.7065e-06 | 4.777e-05 | 0.96557 | $[0.1818, 0.5327]$ | 28.0725 |
| 6 | 11.534660 | 11.591460 | 0.056800 | 0.58125 | 0.57715 | 0.41875 | 4377.2 | 9.7065e-06 | 4.783e-05 | 0.96921 | $[0.1807, 0.5338]$ | 28.0714 |
| 7 | 11.591460 | 11.648250 | 0.056790 | 0.58222 | 0.57750 | 0.41778 | 4343.4 | 9.7260e-06 | 4.809e-05 | 0.96811 | $[0.1806, 0.5339]$ | 28.0713 |
| 8 | 11.648250 | 11.705000 | 0.056750 | 0.58145 | 0.57714 | 0.41855 | 4370.6 | 9.7012e-06 | 4.788e-05 | 0.96811 | $[0.1808, 0.5336]$ | 28.0716 |
| 9 | 11.705000 | 11.761660 | 0.056660 | 0.58134 | 0.57659 | 0.41866 | 4427.4 | 9.6120e-06 | 4.728e-05 | 0.97121 | $[0.1810, 0.5335]$ | 28.0716 |
| 10 | 11.761660 | 11.818180 | 0.056520 | 0.57932 | 0.57576 | 0.42068 | 4468.2 | 9.5482e-06 | 4.707e-05 | 0.96432 | $[0.1810, 0.5335]$ | 28.0717 |
| 11 | 11.818180 | 11.874580 | 0.056400 | 0.58031 | 0.57507 | 0.41969 | 4508.1 | 9.4456e-06 | 4.655e-05 | 0.96700 | $[0.1811, 0.5333]$ | 28.0719 |
| 12 | 11.874580 | 11.930870 | 0.056290 | 0.58186 | 0.57518 | 0.41814 | 4533.7 | 9.1668e-06 | 4.611e-05 | 0.95080 | $[0.1810, 0.5335]$ | 28.0717 |

Every segment satisfies $Z_1 \le 0.58222$ (contraction margin $1 - Z_1 \ge 0.41778$), $\rho \le 0.97291 < 1$, and strict interior shear-band inequalities $0.1806 \le g_{\text{low}} \le 0.5339 \subset (0, 1)$ and $g_{\text{high}} \ge 28.0713 > 15$.

---

## Verified Sources Opened

1. Theo A. Lewy, Suzanne M. Fielding, Peter D. Olmsted, and Rich R. Kerswell, *Elastic turbulence in highly entangled polymers and wormlike micelles*, Phys. Rev. Lett. **136**, 104001 (2026), arXiv:2506.07146v2 — opened at <https://arxiv.org/abs/2506.07146v2> and <https://arxiv.org/html/2506.07146v2> (benchmark diffusive Johnson–Segalman planar Couette model, Fig. 2(a), and 1D ramp-down curve reporting banded flow for $0.55 < W < 11.3$ and homogeneous flow for $W > 11.3$ starting from $W = 20$).
2. Ewan J. Hemingway and Suzanne M. Fielding, *Edge-induced shear banding in entangled polymeric fluids*, Phys. Rev. Lett. **120**, 138002 (2018), arXiv:1801.08798 — opened at <https://arxiv.org/abs/1801.08798> (distinguishing intrinsic bulk shear banding driven by a non-monotonic constitutive curve from edge-fracture-induced banding).
3. Lucas L. Nelson, Gary S. Grest, and Peter D. Olmsted, *Shear Banding in Simulations of Polymer Melts*, arXiv:2604.03424 (2026) — opened at <https://arxiv.org/abs/2604.03424> (microscopic polymer melt simulations compared against CCR tube models for shear-banding criteria).

---

## Files & Reproduction

- `solve_and_certify.py` — self-contained solver, Bernstein-8 minimax initializer, alternating sparse LP optimizer, and certificate writer.
- `submission/certificate.json` — certified strict UTF-8 integer cosine-series witness (`364,128` bytes).
- `check_output.txt` — exact verbatim JSON output from isolated `python3 -I check.py`.
- `log.md` — chronological work log.

### Reproducing the Certificate and Verification

```bash
# 1. Regenerate submission/certificate.json (requires numpy, scipy)
python3 solve_and_certify.py

# 2. Verify with the official verifier in an isolated directory
python3 -I path/to/verifier/check.py ./submission
```

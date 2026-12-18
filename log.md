# Chronological Work Log — PC-541

1. **Problem & Verifier Inspection**:
   - Analyzed the 1D steady diffusive Johnson–Segalman planar Couette equations ($\delta = 1/100$, $\varepsilon = 1/1000$, $a = 1/2$) and the V3 exact rational/integer verifier `check.py` (cubic Bernstein center profiles, quadratic Bernstein preconditioner $A(v)$, degree-5 contraction bound $Z_1$, Lipschitz bound $Z_2$, degree-8 Bernstein residual bound $Y$, and certified interior layer inequalities on $t \in [1/8, 3/8]$ and $t \in [3/4, 7/8]$).
   - Verified constraints: $16 \le M \le 481$ modes, $1 \le S \le 12$ segments, certificate size $\le 1\text{ MB}$, verifier timeout $180\text{ s}$, published 1D ramp-down record $W = 11.3$, L3 threshold $W > 11.35$.

2. **Literature Verification**:
   - Opened and read arXiv metadata/abstracts for `arXiv:2506.07146v2` (and full HTML section around Fig. 2(a) confirming the 1D ramp-down transition at $W = 11.3$ from $W = 20$), `arXiv:1801.08798`, and `arXiv:2604.03424`.

3. **First-Principles Spectral Continuation ($M = 481$)**:
   - Implemented an FFT-accelerated cosine-series IMEX relaxation + Newton–Raphson solver with tangent predictor-corrector continuation.
   - Resolved the unique single-interface banded steady branch across $W \in [11.25, 16.0]$ to residual $< 10^{-14}$: constant total stress plateau $\Sigma_{\text{tot}} = 0.32960174$, low-band shear rate $g_L = 0.35723$, high-band shear rate $g_H = 28.24794$, 10%–90% interface width $\Delta t_{10\text{--}90} = 0.01343$, and linear interface migration from $t^* = 0.6094$ at $W = 11.25$ to $t^* = 0.4395$ at $W = 16.0$.

4. **Bottleneck Diagnosis of Verifier Contraction & Residual Bounds**:
   - Measured exact `FourierBounds` across segment widths $\Delta W \in [0.05, 0.25]$ at $M = 481$:
     - `far_tail` sets a floor $Z_1 \ge 0.575\text{--}0.581$ (minimized at the maximum allowed $M = 481$).
     - SVD of $J_0$ revealed an isolated Goldstone translation singular value $\sigma_{\min}(J_0) = 0.01991$ ($\|A_0\|_1 = 65.56$, $Z_2 \approx 4390$). Because the verifier's quadratic preconditioner $A(v)$ interpolates $J^{-1}$ only at $v = 0, 1/2, 1$, the degree-5 Bernstein contraction term $C_1$ scales as $O(\Delta W^3)$, overtaking `far_tail` near $\Delta W \approx 0.058$ and exceeding $1.0$ by $\Delta W = 0.069$.
     - Cubic Hermite interpolation failed at $\Delta W = 0.05$ ($\rho = 2.504$), while Chebyshev $T_4$ interpolation achieved $\rho = 0.689$ at $\Delta W = 0.05$ and failed at $\Delta W = 0.055$ ($\rho = 1.013$).

5. **Bernstein-8 Minimax Collocation & Alternating Sparse LP Optimization**:
   - Solved the minimax LP for monic degree-4 polynomials elevated to the degree-8 Bernstein basis, finding optimal collocation nodes $v \in \{0.09845642, 0.30311740, 0.69688260, 0.90154358\}$ with peak coefficient $0.018750$ ($4.57\times$ below Hermite, $1.25\times$ below Chebyshev $T_4$) and equal-sign endpoint offsets that chain smoothly across shared segment junctions.
   - Built a sparse HiGHS LP optimizer directly minimizing $\max_{m=0..8} \|P_m + (E_{3\to 8} \delta x)_m\|_1$; replaced a single coupled 12-segment LP (slow at $>10^5$ variables) with fast alternating interior-control and shared-junction LPs over active modes, converging in 4 outer adaptive passes + final 6-sweep polish.
   - Generated `submission/certificate.json` (`364,128` bytes, $M = 481$, $12$ segments) covering $W \in [11.25, 11.930870]$.

6. **Isolated Official Verification & Audit**:
   - Executed `python3 -I check.py` on a fresh isolated copy of the verifier directory; passed in `127.97 s` with `valid: true`, `level: "A"`, `milestone: "L3"`, `score: 11.93087`, `improves_record: true`, and saved verbatim stdout to `check_output.txt`.
   - Extracted exact Fraction-certified per-segment bounds ($Z_1 \in [0.57836, 0.58222]$, contraction margin $1 - Z_1 \in [0.41778, 0.42164]$, $\rho \in [0.95080, 0.97291]$, certified $g_{\text{low}} \in [0.1806, 0.5339]$, $g_{\text{high}} \ge 28.0713$).
   - Performed final cleanup and zero-leak audit across all deliverables.

7. **Post-review revision (addressing community review #2703)**:
   - Restated the $W_{\text{end}} \approx 11.93\text{--}11.94$ ceiling in `README.md` as an empirical estimate / conjecture for our explored family rather than a proved global upper bound over all admissible chains, noting the scalar-vs-vector distinction and that linearized LP duals do not certify a global nonlinear bound.
   - Corrected the homogeneous constitutive minimum from $W \approx 11.55$ to $W \approx 11.37003754$ and clarified that Lewy et al.'s $W = 11.3$ ramp-down transition is protocol-dependent; kept `submission/certificate.json` byte-for-byte unchanged.

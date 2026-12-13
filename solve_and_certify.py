#!/usr/bin/env python3
"""First-principles cosine-series continuation and Bernstein-8 minimax LP
certification for steady 1D shear-banded states in diffusive Johnson-Segalman
planar Couette flow (delta = 1/100, epsilon = 1/1000, a = 1/2).

Produces submission/certificate.json and prints physical profiles and
Newton-Kantorovich certification diagnostics for every segment.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix


# Exact scaling constants matching the V3 rational/integer verifier
RATE_SCALE = 1_000_000
STATE_SCALE = 3 * 10**14
JACOBIAN_SCALE = 10**8
INVERSE_SCALE = 10**6
RESIDUAL_SCALE = 10**12

# Physical parameters (Lewy et al., PRL 136, 104001 (2026), Fig. 2(a))
DELTA = 1.0 / 100.0
EPSILON = 1.0 / 1000.0
W_START = 11.25
W_START_TICK = 11_250_000
MODES = 481
NUM_SEGMENTS = 12

# Optimal collocation nodes minimizing max_{m=0..8} |Bernstein_8(v^4 + cubic)_m|
# Achieved max degree-8 Bernstein coefficient = 0.01875 (4.57x below Hermite,
# 1.25x below Chebyshev T_4).
B8_OPT_NODES = np.array([0.09845642, 0.30311740, 0.69688260, 0.90154358])


def eval_cosine_grid(coeffs: np.ndarray, n_grid: int) -> np.ndarray:
    """Evaluate sum_{k=0}^{M-1} c_k cos(k pi j / n_grid) for j = 0..n_grid."""
    m = len(coeffs)
    spec = np.zeros(n_grid + 1, dtype=np.float64)
    spec[0] = 2.0 * n_grid * coeffs[0]
    spec[1:m] = n_grid * coeffs[1:m]
    return np.fft.irfft(spec, n=2 * n_grid)[: n_grid + 1]


def grid_to_cosine(values: np.ndarray, modes: int) -> np.ndarray:
    """Project grid values at t_j = j/N (j=0..N) onto cos(k pi t), k=0..modes-1."""
    n_grid = len(values) - 1
    even = np.concatenate([values, values[-2:0:-1]])
    spec = np.fft.rfft(even).real
    coeffs = np.zeros(modes, dtype=np.float64)
    coeffs[0] = spec[0] / (2.0 * n_grid)
    coeffs[1:modes] = spec[1:modes] / n_grid
    return coeffs


def cosine_mul(a: np.ndarray, b: np.ndarray, out_modes: int | None = None) -> np.ndarray:
    """Exact truncated cosine-series product via zero-padded real FFT."""
    if out_modes is None:
        out_modes = len(a)
    n_grid = 1
    while n_grid < 2 * max(len(a), len(b), out_modes):
        n_grid *= 2
    return grid_to_cosine(
        eval_cosine_grid(a, n_grid) * eval_cosine_grid(b, n_grid),
        out_modes,
    )


def bernstein_pairs(deg_l: int, deg_r: int, index: int):
    for left in range(max(0, index - deg_r), min(deg_l, index) + 1):
        right = index - left
        yield left, right, math.comb(deg_l, left) * math.comb(deg_r, right)


def build_elevation_3_to_8() -> np.ndarray:
    """Degree-elevation matrix from cubic (4) to degree-8 (9) Bernstein basis."""
    mat = np.zeros((9, 4), dtype=np.float64)
    for i in range(4):
        for k in range(6):
            mat[i + k, i] = math.comb(3, i) * math.comb(5, k) / math.comb(8, i + k)
    return mat


E_3TO8 = build_elevation_3_to_8()


class JSSolver:
    """Spectral Newton solver and predictor-corrector continuation for 1D JS BVP."""

    def __init__(self, modes: int = MODES):
        self.modes = modes
        k = np.arange(modes, dtype=np.float64)
        self.B = 1.0 / (1.0 + (k**2) * (np.pi**2) / 4000.0)
        idx_i = np.arange(modes)[:, None]
        idx_j = np.arange(modes)[None, :]
        self.diff = np.abs(idx_i - idx_j)
        self.tot = idx_i + idx_j

        self.pm = 2 * modes - 1
        self.dm = 3 * modes - 2
        self.B_all = 1.0 / (1.0 + (np.arange(self.dm, dtype=np.float64) ** 2) * (np.pi**2) / 4000.0)
        self.B_fine = self.B_all[: self.pm]
        self.fine_high = np.tile(self.B_fine[:modes], 2)

        rows = np.arange(self.dm)[:, None]
        cols = np.arange(self.pm)[None, :]
        self.full_diff = np.abs(rows - cols)
        self.full_tot = rows + cols
        self.low_rows = np.r_[np.arange(modes), self.dm + np.arange(modes)]
        self.high_rows = np.r_[np.arange(modes, self.dm), self.dm + np.arange(modes, self.dm)]
        self.low_cols = np.r_[np.arange(modes), self.pm + np.arange(modes)]

    def mul_mat(self, a: np.ndarray) -> np.ndarray:
        m = self.modes
        c = np.zeros(2 * m, dtype=np.float64)
        c[:m] = a
        c[0] *= 2.0
        mat = 0.5 * (c[self.diff] + c[self.tot])
        mat[0, :] *= 0.5
        return mat

    def full_mul_mat(self, a: np.ndarray) -> np.ndarray:
        c = np.zeros(self.dm + self.pm, dtype=np.float64)
        c[: len(a)] = a
        c[0] *= 2.0
        mat = 0.5 * (c[self.full_diff] + c[self.full_tot])
        mat[0, :] *= 0.5
        return mat

    def residual(self, W: float, s: np.ndarray, r: np.ndarray) -> np.ndarray:
        g = -100.0 * s
        g[0] = W
        one_m_r = -r.copy()
        one_m_r[0] += 1.0
        f1 = s - self.B * cosine_mul(g, one_m_r, self.modes)
        f2 = r - self.B * (0.75 * cosine_mul(g, s, self.modes))
        return np.concatenate([f1, f2])

    def jacobian(self, W: float, s: np.ndarray, r: np.ndarray) -> np.ndarray:
        m = self.modes
        g = -100.0 * s
        g[0] = W
        one_m_r = -r.copy()
        one_m_r[0] += 1.0
        mg = self.mul_mat(g)
        m1r = self.mul_mat(one_m_r)
        m1r[:, 0] = 0.0
        ms = self.mul_mat(s)
        ms[:, 0] = 0.0
        j11 = np.eye(m) + self.B[:, None] * (100.0 * m1r)
        j12 = self.B[:, None] * mg
        j21 = -self.B[:, None] * (0.75 * (mg - 100.0 * ms))
        j22 = np.eye(m)
        return np.block([[j11, j12], [j21, j22]])

    def dF_dW(self, s: np.ndarray, r: np.ndarray) -> np.ndarray:
        one_m_r = -r.copy()
        one_m_r[0] += 1.0
        return np.concatenate([-self.B * one_m_r, -self.B * (0.75 * s)])

    def solve(self, W: float, s0: np.ndarray, r0: np.ndarray, tol: float = 1e-13, max_iter: int = 20):
        m = self.modes
        s, r = s0.copy(), r0.copy()
        err = float("inf")
        for it in range(max_iter):
            res = self.residual(W, s, r)
            err = float(np.sum(np.abs(res)))
            if err < tol:
                return s, r, err, it
            delta = np.linalg.solve(self.jacobian(W, s, r), -res)
            alpha = 1.0
            while alpha > 1e-4:
                sn = s + alpha * delta[:m]
                rn = r + alpha * delta[m:]
                if float(np.sum(np.abs(self.residual(W, sn, rn)))) < err:
                    s, r = sn, rn
                    break
                alpha *= 0.5
            else:
                s = s + alpha * delta[:m]
                r = r + alpha * delta[m:]
        return s, r, err, max_iter

    def tangent(self, W: float, s: np.ndarray, r: np.ndarray):
        dx = np.linalg.solve(self.jacobian(W, s, r), -self.dF_dW(s, r))
        return dx[: self.modes], dx[self.modes :]

    def initial_banded_state(self, W0: float = W_START):
        """Construct the single-interface shear-banded state at W0 via IMEX + Newton."""
        n_grid = 2048
        t = np.linspace(0.0, 1.0, n_grid + 1)
        g_l, g_h = 0.35723, 28.24794
        t_star = 1.0 - (W0 - g_l) / (g_h - g_l)
        g_t = g_l + (g_h - g_l) * 0.5 * (1.0 + np.tanh((t - t_star) / 0.012))
        s = grid_to_cosine(0.329602 - 0.01 * g_t, self.modes)
        r = grid_to_cosine(0.75 * g_t**2 / (1.0 + 0.75 * g_t**2), self.modes)
        lap = 1.0 + (np.arange(self.modes, dtype=np.float64) ** 2) * (np.pi**2) / 4000.0
        dt = 0.002
        for _ in range(300):
            g = -100.0 * s
            g[0] = W0
            omr = -r.copy()
            omr[0] += 1.0
            s = (s + dt * cosine_mul(g, omr, self.modes)) / (1.0 + dt * lap)
            r = (r + dt * 0.75 * cosine_mul(g, s, self.modes)) / (1.0 + dt * lap)
        s, r, err, _ = self.solve(W0, s, r)
        assert err < 1e-12, f"Initial Newton solve failed: err={err}"
        return s, r

    def continue_to(self, W_from: float, s: np.ndarray, r: np.ndarray, W_to: float, max_step: float = 0.025):
        W_cur = W_from
        sc, rc = s.copy(), r.copy()
        while abs(W_to - W_cur) > 1e-12:
            ds, dr = self.tangent(W_cur, sc, rc)
            dW = W_to - W_cur
            if abs(dW) > max_step:
                dW = math.copysign(max_step, dW)
            W_next = W_cur + dW
            sc, rc, err, _ = self.solve(W_next, sc + dW * ds, rc + dW * dr)
            assert err < 1e-12, f"Continuation failed at W={W_next}: err={err}"
            W_cur = W_next
        return sc, rc

    def eval_Y_fast(self, W_L: float, W_R: float, controls: list[np.ndarray], inv=None):
        """Fast evaluation of degree-8 Bernstein residual terms P_0..P_8."""
        m, pm = self.modes, self.pm
        rates = [((3 - i) * W_L + i * W_R) / 3.0 for i in range(4)]
        shears = [np.r_[w, -100.0 * c[0, 1:]] for c, w in zip(controls, rates)]
        rems = [np.r_[1.0 - c[1, 0], -c[1, 1:]] for c in controls]
        if inv is None:
            j0 = self.jacobian(rates[0], controls[0][0], controls[0][1])
            xmid = (controls[0] + 3.0 * controls[1] + 3.0 * controls[2] + controls[3]) / 8.0
            jm = self.jacobian(0.5 * (W_L + W_R), xmid[0], xmid[1])
            j3 = self.jacobian(rates[3], controls[3][0], controls[3][1])
            a0, am, a2 = np.linalg.inv(j0), np.linalg.inv(jm), np.linalg.inv(j3)
            inv = [a0, 2.0 * am - 0.5 * (a0 + a2), a2]
        res_heads, res_tails = [], []
        for idx in range(7):
            cnt = math.comb(6, idx)
            terms = list(bernstein_pairs(3, 3, idx))
            x = np.zeros((2, pm), dtype=np.float64)
            x[:, :m] = sum(w * controls[i] for i, _, w in terms) / cnt
            g1 = sum(w * cosine_mul(shears[i], rems[j], pm) for i, j, w in terms) / cnt
            g2 = 0.75 * sum(w * cosine_mul(shears[i], controls[j][0], pm) for i, j, w in terms) / cnt
            u = x - self.B_fine[None, :] * np.vstack([g1, g2])
            res_heads.append(u[:, :m].ravel())
            res_tails.append(u[:, m:].ravel())
        prods_r = [[a @ h for h in res_heads] for a in inv]
        p_heads, y_terms = [], []
        for idx in range(9):
            cnt = math.comb(8, idx)
            terms = list(bernstein_pairs(2, 6, idx))
            h = sum(w * prods_r[i][j] for i, j, w in terms) / cnt
            t = sum(w * res_tails[j] for _, j, w in terms) / cnt
            p_heads.append(h)
            y_terms.append(float(np.sum(np.abs(h)) + np.sum(np.abs(t))))
        inv_norm = max(1.0, *(float(np.abs(a).sum(axis=0).max()) for a in inv))
        res_overhead = inv_norm * (2.0 * pm / RESIDUAL_SCALE)
        return max(y_terms) + res_overhead, y_terms, np.array(p_heads), inv

    def eval_segment_bounds(self, W_L: float, W_R: float, controls: list[np.ndarray]):
        """Float64 mirror of check.py's exact certification bounds (including
        integer-quantization uniform_error and residual rounding overhead)."""
        m, pm = self.modes, self.pm
        rates = [((3 - i) * W_L + i * W_R) / 3.0 for i in range(4)]
        shears = [np.r_[w, -100.0 * c[0, 1:]] for c, w in zip(controls, rates)]
        rems = [np.r_[1.0 - c[1, 0], -c[1, 1:]] for c in controls]

        heads, tails, far_tails, roundings = [], [], [], []
        for c, g, rem in zip(controls, shears, rems):
            mg = self.full_mul_mat(g)
            mr = self.full_mul_mat(rem)
            mr[:, 0] = 0.0
            ms = self.full_mul_mat(c[0])
            ms[:, 0] = 0.0
            dg = np.block([[-100.0 * mr, -mg], [0.75 * (mg - 100.0 * ms), np.zeros_like(mg)]])
            scaled = np.tile(self.B_all, 2)[:, None] * dg
            head = -scaled[self.low_rows]
            head[np.arange(2 * m), self.low_cols] += 1.0
            tail = scaled[self.high_rows]
            norm_g = float(np.sum(np.abs(g)))
            norm = max(
                100.0 * float(np.sum(np.abs(rem)))
                + 0.75 * (norm_g + 100.0 * float(np.sum(np.abs(c[0])))),
                norm_g,
            )
            far_tail = norm * float(self.B_all[m])
            rounding = (2.0 * (2 * self.dm) + norm) / JACOBIAN_SCALE
            heads.append(head)
            tails.append(tail)
            far_tails.append(far_tail)
            roundings.append(rounding)

        core = [h[:, self.low_cols] for h in heads]
        middle = (core[0] + 3.0 * core[1] + 3.0 * core[2] + core[3]) / 8.0
        a0 = np.linalg.inv(core[0])
        am = np.linalg.inv(middle)
        a2 = np.linalg.inv(core[-1])
        inv = [a0, 2.0 * am - 0.5 * (a0 + a2), a2]
        inv_norm = max(1.0, *(float(np.abs(a).sum(axis=0).max()) for a in inv))
        uniform_err = inv_norm * max(roundings)

        products = [[a @ h for h in heads] for a in inv]
        z1_terms = []
        for idx in range(6):
            cnt = math.comb(5, idx)
            pairs = list(bernstein_pairs(2, 3, idx))
            h = sum(w * products[i][j] for i, j, w in pairs) / cnt
            t = sum(w * tails[j] for _, j, w in pairs) / cnt
            h[np.arange(2 * m), self.low_cols] -= 1.0
            z1_terms.append(float((np.abs(h).sum(axis=0) + np.abs(t).sum(axis=0)).max()) + uniform_err)

        z1 = max(max(far_tails), max(z1_terms))
        z2 = 150.0 * max(
            max(float((np.abs(a).sum(axis=0) * self.fine_high).max()) for a in inv),
            float(self.B_fine[m]),
        )
        y_val, y_terms, p_mat, _ = self.eval_Y_fast(W_L, W_R, controls, inv=inv)
        if z1 < 1.0:
            radius = (1.0 - z1) / (2.0 * z2)
            ratio = 4.0 * y_val * z2 / ((1.0 - z1) ** 2)
        else:
            radius = 0.0
            ratio = float("inf")
        return {
            "Z1": z1,
            "far_tail": max(far_tails),
            "Z1_finite": max(z1_terms),
            "Z2": z2,
            "Y": y_val,
            "radius": radius,
            "ratio": ratio,
            "inv_norm": inv_norm,
            "Y_terms": y_terms,
            "P": p_mat,
            "inv": inv,
        }


def solve_single_segment_lp(P: np.ndarray, free_idx: list[int], active_tol: float = 1e-11) -> np.ndarray:
    """Solve min_{dx} max_{m=0..8} || P_m + (E dx)_m ||_1 over active modes via sparse HiGHS LP."""
    n_total = P.shape[1]
    active = np.where(np.max(np.abs(P), axis=0) > active_tol)[0]
    nf = len(free_idx)
    dx_full = np.zeros((nf, n_total), dtype=np.float64)
    if len(active) == 0:
        return dx_full

    scale = 1e6
    ps = P[:, active] * scale
    inactive_l1 = np.sum(np.abs(P[:, np.setdiff1d(np.arange(n_total), active)]), axis=1) * scale
    n_k = len(active)
    e_mat = E_3TO8[:, free_idx]
    n_dx = nf * n_k
    n_u = 9 * n_k
    n_vars = n_dx + n_u + 1

    rows, cols, vals = [], [], []
    b_ub = np.zeros(18 * n_k + 9, dtype=np.float64)
    ks = np.arange(n_k)
    for m in range(9):
        r1 = m * n_k + ks
        r2 = (9 + m) * n_k + ks
        u_col = n_dx + m * n_k + ks
        for j in range(nf):
            ev = e_mat[m, j]
            if abs(ev) > 1e-15:
                dx_col = j * n_k + ks
                rows.append(r1); cols.append(dx_col); vals.append(np.full(n_k, ev))
                rows.append(r2); cols.append(dx_col); vals.append(np.full(n_k, -ev))
        rows.append(r1); cols.append(u_col); vals.append(np.full(n_k, -1.0))
        rows.append(r2); cols.append(u_col); vals.append(np.full(n_k, -1.0))
        b_ub[r1] = -ps[m]
        b_ub[r2] = ps[m]
        rows.append(np.full(n_k, 18 * n_k + m))
        cols.append(u_col)
        vals.append(np.ones(n_k))
        rows.append(np.array([18 * n_k + m]))
        cols.append(np.array([n_vars - 1]))
        vals.append(np.array([-1.0]))
        b_ub[18 * n_k + m] = -inactive_l1[m]

    a_ub = csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(18 * n_k + 9, n_vars),
    )
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[-1] = 1.0
    bounds = [(None, None)] * n_dx + [(0.0, None)] * (n_u + 1)
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Single-segment LP failed: {res.message}")
    dx_full[:, active] = res.x[:n_dx].reshape(nf, n_k) / scale
    return dx_full


def solve_junction_lp(
    P_left: np.ndarray,
    P_right: np.ndarray,
    w_left: float,
    w_right: float,
    active_tol: float = 1e-11,
) -> np.ndarray:
    """Optimize a single shared junction control x_3^(left) = x_0^(right)
    jointly for the two adjacent segments."""
    n_total = P_left.shape[1]
    active = np.where(
        np.maximum(np.max(np.abs(P_left), axis=0), np.max(np.abs(P_right), axis=0)) > active_tol
    )[0]
    dx_full = np.zeros(n_total, dtype=np.float64)
    if len(active) == 0:
        return dx_full

    scale = 1e6
    n_k = len(active)
    ps_l = P_left[:, active] * scale
    ps_r = P_right[:, active] * scale
    inact = np.setdiff1d(np.arange(n_total), active)
    inact_l = np.sum(np.abs(P_left[:, inact]), axis=1) * scale
    inact_r = np.sum(np.abs(P_right[:, inact]), axis=1) * scale

    # Control x_3 has column E_3TO8[:, 3] in left seg; control x_0 has column E_3TO8[:, 0] in right seg.
    e_l = E_3TO8[:, 3]
    e_r = E_3TO8[:, 0]
    n_dx = n_k
    n_u = 18 * n_k
    n_vars = n_dx + n_u + 1

    rows, cols, vals = [], [], []
    b_ub = np.zeros(36 * n_k + 18, dtype=np.float64)
    ks = np.arange(n_k)

    for side, (ps, e_vec, wt, in_l1) in enumerate(
        [(ps_l, e_l, w_left, inact_l), (ps_r, e_r, w_right, inact_r)]
    ):
        for m in range(9):
            slot = side * 9 + m
            r1 = slot * n_k + ks
            r2 = (18 + slot) * n_k + ks
            u_col = n_dx + slot * n_k + ks
            ev = e_vec[m]
            if abs(ev) > 1e-15:
                rows.append(r1); cols.append(ks); vals.append(np.full(n_k, ev))
                rows.append(r2); cols.append(ks); vals.append(np.full(n_k, -ev))
            rows.append(r1); cols.append(u_col); vals.append(np.full(n_k, -1.0))
            rows.append(r2); cols.append(u_col); vals.append(np.full(n_k, -1.0))
            b_ub[r1] = -ps[m]
            b_ub[r2] = ps[m]

            r_sum = 36 * n_k + slot
            rows.append(np.full(n_k, r_sum))
            cols.append(u_col)
            vals.append(np.full(n_k, wt))
            rows.append(np.array([r_sum]))
            cols.append(np.array([n_vars - 1]))
            vals.append(np.array([-1.0]))
            b_ub[r_sum] = -wt * in_l1[m]

    a_ub = csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(36 * n_k + 18, n_vars),
    )
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[-1] = 1.0
    bounds = [(None, None)] * n_dx + [(0.0, None)] * (n_u + 1)
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Junction LP failed: {res.message}")
    dx_full[active] = res.x[:n_dx] / scale
    return dx_full


def fit_b8_controls_from_branch(
    solver: JSSolver,
    W_L: float,
    sL: np.ndarray,
    rL: np.ndarray,
    W_R: float,
):
    """Build initial cubic Bernstein controls via optimal Bernstein-8 collocation nodes."""
    dW = W_R - W_L
    ys = []
    Wc, sc, rc = W_L, sL, rL
    for v in B8_OPT_NODES:
        Wt = W_L + float(v) * dW
        sc, rc = solver.continue_to(Wc, sc, rc, Wt)
        Wc = Wt
        ys.append(np.vstack([sc, rc]))
    sR, rR = solver.continue_to(Wc, sc, rc, W_R)
    bmat = np.array(
        [[math.comb(3, i) * (v**i) * ((1.0 - v) ** (3 - i)) for i in range(4)] for v in B8_OPT_NODES],
        dtype=np.float64,
    )
    binv = np.linalg.inv(bmat)
    ctrls = [sum(binv[i, j] * ys[j] for j in range(4)) for i in range(4)]
    return ctrls, sR, rR


def build_and_optimize_chain(
    solver: JSSolver,
    s_start: np.ndarray,
    r_start: np.ndarray,
    end_ticks: list[int],
    sweeps: int = 4,
):
    """Construct and alternating-LP optimize a continuous 12-segment cubic Bernstein chain."""
    n_seg = len(end_ticks)
    w_knots = [W_START_TICK] + end_ticks

    # Step 1: Independent B8-OPT initialization per segment + average shared junctions
    seg_inits = []
    sc, rc = s_start.copy(), r_start.copy()
    for seg in range(n_seg):
        w_l = w_knots[seg] / RATE_SCALE
        w_r = w_knots[seg + 1] / RATE_SCALE
        ctrls, sc, rc = fit_b8_controls_from_branch(solver, w_l, sc, rc, w_r)
        seg_inits.append(ctrls)

    all_ctrls: list[np.ndarray] = [seg_inits[0][0].copy()]
    for seg in range(n_seg):
        all_ctrls.append(seg_inits[seg][1].copy())
        all_ctrls.append(seg_inits[seg][2].copy())
        if seg + 1 < n_seg:
            all_ctrls.append(0.5 * (seg_inits[seg][3] + seg_inits[seg + 1][0]))
        else:
            all_ctrls.append(seg_inits[seg][3].copy())

    # Step 2: Initial full bounds once
    metrics = []
    for seg in range(n_seg):
        w_l = w_knots[seg] / RATE_SCALE
        w_r = w_knots[seg + 1] / RATE_SCALE
        metrics.append(solver.eval_segment_bounds(w_l, w_r, all_ctrls[3 * seg : 3 * seg + 4]))

    # Step 3: Fast alternating interior + junction sparse LP sweeps (using fixed inv per sweep!)
    for _ in range(sweeps):
        # 3a) Optimize interior controls (x1, x2) independently on each segment (and free x0 on seg 0, x3 on last seg)
        for seg in range(n_seg):
            w_l = w_knots[seg] / RATE_SCALE
            w_r = w_knots[seg + 1] / RATE_SCALE
            free_idx = [1, 2]
            if seg == 0:
                free_idx = [0, 1, 2]
            if seg == n_seg - 1:
                free_idx = free_idx + [3]
            c4 = [all_ctrls[3 * seg + j].copy() for j in range(4)]
            y_cur, _, p_cur, inv = solver.eval_Y_fast(w_l, w_r, c4, inv=metrics[seg]["inv"])
            dx = solve_single_segment_lp(p_cur, free_idx)
            for alpha in (1.0, 0.5, 0.25):
                cand = [c.copy() for c in c4]
                for j, idx in enumerate(free_idx):
                    cand[idx] = cand[idx] + alpha * dx[j].reshape(2, solver.modes)
                y_new, _, p_new, _ = solver.eval_Y_fast(w_l, w_r, cand, inv=inv)
                if y_new < y_cur:
                    for j in range(4):
                        all_ctrls[3 * seg + j] = cand[j]
                    metrics[seg]["Y"] = y_new
                    metrics[seg]["P"] = p_new
                    break

        # 3b) Optimize each shared junction x_3^(seg) = x_0^(seg+1) jointly for its two neighbors
        for seg in range(n_seg - 1):
            w_l1, w_r1 = w_knots[seg] / RATE_SCALE, w_knots[seg + 1] / RATE_SCALE
            w_l2, w_r2 = w_knots[seg + 1] / RATE_SCALE, w_knots[seg + 2] / RATE_SCALE
            y1, _, p1, inv1 = solver.eval_Y_fast(w_l1, w_r1, all_ctrls[3 * seg : 3 * seg + 4], inv=metrics[seg]["inv"])
            y2, _, p2, inv2 = solver.eval_Y_fast(w_l2, w_r2, all_ctrls[3 * (seg + 1) : 3 * (seg + 1) + 4], inv=metrics[seg + 1]["inv"])
            wt1 = 4.0 * metrics[seg]["Z2"] / max(1e-8, (1.0 - metrics[seg]["Z1"]) ** 2)
            wt2 = 4.0 * metrics[seg + 1]["Z2"] / max(1e-8, (1.0 - metrics[seg + 1]["Z1"]) ** 2)
            wm = 0.5 * (wt1 + wt2)
            dx_j = solve_junction_lp(p1, p2, wt1 / wm, wt2 / wm)
            cur_obj = max(wt1 * y1, wt2 * y2)
            j_idx = 3 * seg + 3
            orig = all_ctrls[j_idx].copy()
            for alpha in (1.0, 0.5, 0.25):
                all_ctrls[j_idx] = orig + alpha * dx_j.reshape(2, solver.modes)
                yn1, _, pn1, _ = solver.eval_Y_fast(w_l1, w_r1, all_ctrls[3 * seg : 3 * seg + 4], inv=inv1)
                yn2, _, pn2, _ = solver.eval_Y_fast(w_l2, w_r2, all_ctrls[3 * (seg + 1) : 3 * (seg + 1) + 4], inv=inv2)
                if max(wt1 * yn1, wt2 * yn2) < cur_obj:
                    metrics[seg]["Y"], metrics[seg]["P"] = yn1, pn1
                    metrics[seg + 1]["Y"], metrics[seg + 1]["P"] = yn2, pn2
                    break
            else:
                all_ctrls[j_idx] = orig

    # Step 4: Final exact-mirror re-evaluation of all 12 segments
    final_metrics = []
    for seg in range(n_seg):
        w_l = w_knots[seg] / RATE_SCALE
        w_r = w_knots[seg + 1] / RATE_SCALE
        final_metrics.append(solver.eval_segment_bounds(w_l, w_r, all_ctrls[3 * seg : 3 * seg + 4]))
    return all_ctrls, final_metrics


def main():
    t_start = time.time()
    out_dir = Path(__file__).resolve().parent
    sub_dir = out_dir / "submission"
    sub_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing diffusive Johnson-Segalman spectral solver (M={MODES}, S={NUM_SEGMENTS})...", flush=True)
    solver = JSSolver(MODES)
    s0, r0 = solver.initial_banded_state(W_START)
    print(
        f"Initial banded state at W={W_START:.2f} solved in {time.time() - t_start:.2f}s "
        f"(s_tot={0.01 * W_START + s0[0]:.8f}, |s_end|={abs(s0[-1]):.2e})",
        flush=True,
    )

    # Target float64 ratio <= 0.970 (yields clean ~2-3% margin under exact Fraction arithmetic)
    target_ratio = 0.970

    # Initial adaptive segment widths (ticks of 1e-6)
    dW_ticks = [57500, 57400, 57400, 57400, 57000, 56800, 56600, 56400, 56200, 56000, 55800, 55600]
    end_ticks = []
    acc = W_START_TICK
    for dw in dW_ticks:
        acc += dw
        end_ticks.append(acc)

    for outer in range(4):
        t_pass = time.time()
        print(f"\n--- Outer adaptive pass {outer + 1}: W_end = {end_ticks[-1] / RATE_SCALE:.6f} ---", flush=True)
        all_ctrls, metrics = build_and_optimize_chain(solver, s0, r0, end_ticks, sweeps=4)
        for seg, m in enumerate(metrics, 1):
            w_l = (W_START_TICK if seg == 1 else end_ticks[seg - 2]) / RATE_SCALE
            w_r = end_ticks[seg - 1] / RATE_SCALE
            print(
                f"  Seg {seg:2d} [{w_l:.6f}, {w_r:.6f}] dW={w_r - w_l:.6f}: "
                f"Z1={m['Z1']:.5f} (ft={m['far_tail']:.5f}, fin={m['Z1_finite']:.5f}) "
                f"Z2={m['Z2']:.1f} Y={m['Y']:.3e} ratio={m['ratio']:.4f}",
                flush=True,
            )
        print(f"  Pass {outer + 1} elapsed: {time.time() - t_pass:.1f}s, max ratio={max(m['ratio'] for m in metrics):.4f}", flush=True)

        new_dW = []
        for seg, m in enumerate(metrics):
            cur_dw = end_ticks[seg] - (W_START_TICK if seg == 0 else end_ticks[seg - 1])
            rat = m["ratio"]
            p_exp = 6.5 if m["Z1_finite"] > m["far_tail"] else 4.2
            scale_fac = (target_ratio / rat) ** (1.0 / p_exp)
            scale_fac = max(0.95, min(1.03, 0.80 * scale_fac + 0.20))
            dw_next = int(round((cur_dw * scale_fac) / 10.0) * 10)
            new_dW.append(dw_next)

        max_change = max(
            abs(new_dW[i] - (end_ticks[i] - (W_START_TICK if i == 0 else end_ticks[i - 1])))
            for i in range(NUM_SEGMENTS)
        )
        if max_change <= 20 and max(m["ratio"] for m in metrics) <= 0.978:
            print("Adaptive segment widths converged cleanly.", flush=True)
            break

        end_ticks = []
        acc = W_START_TICK
        for dw in new_dW:
            acc += dw
            end_ticks.append(acc)

    # Final polish with 6 alternating LP sweeps
    print(f"\n--- Final alternating LP polish: W_end = {end_ticks[-1] / RATE_SCALE:.6f} ---", flush=True)
    all_ctrls, metrics = build_and_optimize_chain(solver, s0, r0, end_ticks, sweeps=6)

    # Quantize to exact integers and print full physical + mathematical diagnostics
    int_ctrls = [np.rint(c * STATE_SCALE).astype(np.int64) for c in all_ctrls]
    print("\n=== Final Certified Branch Summary (M = 481, 12 Segments) ===", flush=True)
    for seg, m in enumerate(metrics, 1):
        w_l = (W_START_TICK if seg == 1 else end_ticks[seg - 2]) / RATE_SCALE
        w_r = end_ticks[seg - 1] / RATE_SCALE
        c_end = int_ctrls[3 * seg] / STATE_SCALE
        g_end = np.r_[w_r, -100.0 * c_end[0, 1:]]
        gt = eval_cosine_grid(g_end, 1024)
        t_grid = np.linspace(0.0, 1.0, 1025)
        t_star = float(t_grid[int(np.argmin(np.abs(gt - 14.0)))])
        g_low_min, g_low_max = float(gt[128:385].min()), float(gt[128:385].max())
        g_high_min, g_high_max = float(gt[768:897].min()), float(gt[768:897].max())
        s_tot = 0.01 * w_r + float(c_end[0, 0])
        print(
            f"Seg {seg:2d} [{w_l:.6f}, {w_r:.6f}] dW={w_r - w_l:.6f} | "
            f"Z1={m['Z1']:.5f} Z2={m['Z2']:.1f} Y={m['Y']:.3e} rad={m['radius']:.2e} ratio={m['ratio']:.4f} | "
            f"t*={t_star:.4f} s_tot={s_tot:.8f} gL=[{g_low_min:.4f},{g_low_max:.4f}] gH=[{g_high_min:.4f},{g_high_max:.4f}]",
            flush=True,
        )

    cert = {
        "start": [int_ctrls[0][0].tolist(), int_ctrls[0][1].tolist()],
        "segments": [
            {
                "end": int(end_ticks[seg]),
                "controls": [
                    [int_ctrls[3 * seg + j][0].tolist(), int_ctrls[3 * seg + j][1].tolist()]
                    for j in (1, 2, 3)
                ],
            }
            for seg in range(NUM_SEGMENTS)
        ],
    }

    cert_path = sub_dir / "certificate.json"
    raw = json.dumps(cert, separators=(",", ":"), allow_nan=False)
    cert_path.write_text(raw, encoding="utf-8")
    size_bytes = cert_path.stat().st_size
    print(
        f"\nWrote {cert_path.name} ({size_bytes:,} bytes, {size_bytes / 1_000_000:.3f} MB) "
        f"covering W in [{W_START:.2f}, {end_ticks[-1] / RATE_SCALE:.6f}] "
        f"in {time.time() - t_start:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()

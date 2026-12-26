"""Asynchronous intra-course yielding and load sharing when stiffness and strength fields differ.
Solves all ns cells x 16 through-thickness fibres explicitly without homogenizing cell multipliers.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import time
import numpy as np
import pandas as pd
from math import sin, cos
from numba import njit
from concurrent.futures import ThreadPoolExecutor, as_completed
from plate import fields, mult, buck, H
import plates_o, fibre

N = 256
E_LIST = [0.25, 0.5, 1.0, 2.0, 4.0]
C_LIST = [0.1, 1.424]
V_LIST = [0.05, 0.10, 0.15, 0.20, 0.25]
SEED_E = 2026122450
SEED_Y = 2026122490
LEVELS = np.array([0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0, 1.05, 1.10, 1.20, 1.40, 1.60])

@njit(nogil=True, cache=True)
def held_hetero(mE, mY, a, c, s, k, offset, cap):
    # mE, mY: shape (78, ns)
    ns = mE.shape[1]
    inv_f = 1.0 / (16.0 * ns)
    dp = np.zeros((78, ns, 16))
    dn = np.zeros_like(dp)
    prev = np.zeros_like(dp)
    neg = np.zeros_like(dp)
    used = np.zeros(78, np.int64)
    hit = 0
    theta = np.zeros(79)
    eps = np.zeros(78)
    ax = np.empty(78); iv = np.empty(78); lc = np.empty(78); rc = np.empty(78)
    diag = np.empty(79); b = np.empty(79); upper = np.empty(79); slope = np.empty(79); b0 = np.empty(79)
    bound = 0.0
    mE_bar = np.empty(78)
    max_ratio = np.empty(78)
    for i in range(cap):
        s_me = 0.0
        mr = 0.0
        for g in range(ns):
            s_me += mE[i, g]
            r_g = mE[i, g] / mY[i, g]
            if r_g > mr:
                mr = r_g
        mE_bar[i] = s_me / ns
        max_ratio[i] = mr

    for n in range(1, cap + 1):
        theta[n] = theta[n - 1]
        for it in range(30):
            diag[0] = b[0] = 0.0
            err = 0.0
            ok = True
            stable = True
            for i in range(n):
                d = (n - 0.5 - i) * 0.05
                E_base = 48.0 * (1.0 + a * d)
                Y_base = s * (1.0 + a * c * d)
                e = eps[i]
                curv = theta[i + 1] - theta[i]
                t = 0.5 * (theta[i + 1] + theta[i])
                cs = cos(t); sn = sin(t)
                slope0 = offset * 0.5 * 0.05 * (2 * i + 1) * 0.25
                x = (1.0 - e) * sn + slope0 * cs
                z = (1.0 - e) * cs - slope0 * sn
                r = 0.5 * d * sn
                K = -0.25 * d * z
                hi_q = e + 4.6875 * abs(curv)
                lo_q = e - 4.6875 * abs(curv)
                if (used[i] == 0 and hi_q <= 0.25 and
                    E_base * max_ratio[i] * hi_q <= Y_base and
                    E_base * max_ratio[i] * lo_q >= -0.2 * Y_base):
                    A = E_base * mE_bar[i]
                    B = 0.0
                    D = A * 8.30078125
                    N_sec = A * e
                    M_sec = D * curv
                else:
                    A = B = D = N_sec = M_sec = 0.0
                    used[i] = 1
                    for g in range(ns):
                        Eg = E_base * mE[i, g]
                        Yg = Y_base * mY[i, g]
                        for j in range(16):
                            y = (j - 7.5) * 0.625
                            q = e + y * curv
                            p = dp[i, g, j]
                            v = dn[i, g, j]
                            stress = Eg * (q - p + v)
                            T = Eg
                            pos = stress >= 0.0
                            C = Yg if pos else 0.2 * Yg
                            floor = 0.15 * C if pos else 0.0
                            h_soft = C / (1.0 / k + C / Eg)
                            past = p if pos else v
                            ini = max(floor, C - h_soft * past)
                            over = abs(stress) - ini
                            if over > 0.0:
                                dg = min(over / (Eg - h_soft), (abs(stress) - floor) / Eg)
                                if pos:
                                    p += dg
                                else:
                                    v += dg
                                lim = max(floor, C - h_soft * (past + dg))
                                stress = lim if pos else -lim
                                T = -Eg * h_soft / (Eg - h_soft) if lim > floor else 0.0
                            prev[i, g, j] = p
                            neg[i, g, j] = v
                            if q > 0.25:
                                stress += Eg * 5.0 * (q - 0.25)
                                T += Eg * 5.0
                            A += T
                            B += T * y
                            D += T * y * y
                            N_sec += stress
                            M_sec += stress * y
                    A *= inv_f; B *= inv_f; D *= inv_f; N_sec *= inv_f; M_sec *= inv_f
                rx = N_sec - d * cs
                rl = -M_sec - 0.5 * d * x
                rr = M_sec - 0.5 * d * x
                err = max(err, abs(rx))
                if i > 0:
                    err = max(err, abs(b0[i] + rl))
                b0[i + 1] = rr
                if abs(A) < 1.0e-13:
                    return n - 1, hit, bound, 2
                if A <= 0.0:
                    stable = False
                u = 1.0 / A
                L_c = r - B; R_c = r + B
                ax[i] = rx; iv[i] = u; lc[i] = L_c; rc[i] = R_c
                diag[i] += D + K - L_c * L_c * u
                diag[i + 1] = D + K - R_c * R_c * u
                upper[i] = -D + K - L_c * R_c * u
                b[i] += L_c * rx * u - rl
                b[i + 1] = R_c * rx * u - rr
            err = max(err, abs(b0[n])) * 0.05
            for i in range(1, n + 1):
                if i > 1:
                    factor = upper[i - 1] / diag[i - 1]
                    diag[i] -= factor * upper[i - 1]
                    b[i] -= factor * b[i - 1]
                if diag[i] <= 0.0:
                    stable = False
                if abs(diag[i]) < 1.0e-16 or not np.isfinite(diag[i]):
                    ok = False
                    break
            if not ok:
                return n - 1, hit, bound, 3
            if err < 2.0e-9:
                if not stable:
                    return n - 1, hit, bound, 1
                bound = max(bound, err)
                for i in range(n):
                    if used[i]:
                        for g in range(ns):
                            for j in range(16):
                                dp[i, g, j] = prev[i, g, j]
                                dn[i, g, j] = neg[i, g, j]
                                if hit == 0 and max(dp[i, g, j], dn[i, g, j]) > 1.0e-9:
                                    hit = n
                break
            slope[n] = b[n] / diag[n]
            slope[0] = 0.0
            for j in range(n - 1, 0, -1):
                slope[j] = (b[j] - upper[j] * slope[j + 1]) / diag[j]
            for i in range(n):
                de = -(ax[i] + lc[i] * slope[i] + rc[i] * slope[i + 1]) * iv[i]
                if max(abs(de), abs(slope[i + 1])) > 3.0:
                    return n - 1, hit, bound, 4
                eps[i] += de
                theta[i + 1] += slope[i + 1]
        else:
            return n - 1, hit, bound, 5
    return cap, hit, bound, 0

@njit(nogil=True, cache=True)
def solve_walls_hetero(ME, MY, a, c, s, k, e, targets, stop_at_target):
    # ME, MY: shape (nw, n_strips, 78, ns)
    nw, n_strips, ny, ns = ME.shape
    comp = np.empty(nw, np.int64)
    reached = np.ones(nw, np.uint8)
    for i in range(nw):
        tgt = targets[i]
        low = tgt if stop_at_target else ny
        for j in range(n_strips):
            cap = tgt if stop_at_target else min(ny, low + 1)
            n_done, _, _, _ = held_hetero(ME[i, j], MY[i, j], a, c, s, k, e, cap)
            if stop_at_target:
                if n_done < tgt:
                    reached[i] = 0
                    low = n_done
                    break
            else:
                if n_done < low:
                    low = n_done
        comp[i] = low
        if low < tgt:
            reached[i] = 0
    return comp, reached

def bracket_strength(ME, MY, a, c, s_ref, k, targets, label, regime, v, ell, ns):
    def evaluate(level):
        _, ok = solve_walls_hetero(ME, MY, a, c, level * s_ref, k, 0.005, targets, True)
        flags.append((label, regime, a, c, v, ell, ns, level, int(level in LEVELS),
                      int(ok.sum()), np.packbits(ok).tobytes().hex()))
        return int(ok.sum())

    grid = {}
    for lv in LEVELS:
        grid[float(lv)] = evaluate(float(lv))
    for _ in range(10):
        xx = sorted(grid)
        idx = next((j for j, lv in enumerate(xx) if grid[lv] >= N // 2), None)
        if idx is None or idx == 0:
            break
        lo, hi = xx[idx - 1], xx[idx]
        if hi - lo <= 0.0031250001:
            break
        mid = 0.5 * (lo + hi)
        grid[mid] = evaluate(mid)
    xx = sorted(grid)
    idx = next((j for j, lv in enumerate(xx) if grid[lv] >= N // 2), None)
    if idx is None:
        return xx[-1] * s_ref, np.inf, grid[1.0]
    assert idx > 0
    return xx[idx - 1] * s_ref, xx[idx] * s_ref, grid[1.0]

flags = []

def main():
    flags.clear()
    t0 = time.time()
    out_dir = plates_o.OUT
    k_slope = pd.read_csv(out_dir / 'material.csv').slope.iloc[0]
    refs = plates_o.references()

    # 1. Cross-check held_hetero against full dense fibre.grow on 12 heterogeneous (mE != mY) strips!
    rng1 = np.random.default_rng(2026122501)
    eps1 = rng1.standard_normal((8, 78, 48))
    eps2 = rng1.standard_normal((8, 78, 48))
    ME_chk = mult(fields(eps1, 1.0), 0.15)
    MY_chk = mult(fields(eps2, 1.0), 0.15)
    for w_i in range(4):
        for ns in (1, 6, 48):
            me_s = ME_chk[w_i, :, :ns].copy()
            my_s = MY_chk[w_i, :, :ns].copy()
            rows_dense, _ = fibre.grow(me_s, my_s, dict(s=1.90, k=k_slope, a=0.1, c=1.424, e0=0.005), end=68)
            n_cond, hit_cond, _, _ = held_hetero(me_s, my_s, 0.1, 1.424, 1.90, k_slope, 0.005, 68)
            hit_dense = next((r['n'] for r in rows_dense if r['plast'] > 1e-9), 0)
            assert n_cond == len(rows_dense) and hit_cond == hit_dense, (w_i, ns, n_cond, len(rows_dense), hit_cond, hit_dense)
    print(f"Completed courses and first plastic course match on 12 heterogeneous strips ({time.time()-t0:.2f}s)", flush=True)

    # 2. Detailed 5-length x 3-width strength-bracket study at (a=0.1, c=1.424, V=0.15) across 4 coupling regimes!
    s_ref = refs[(1, 2, 1.424)]
    B0 = buck(np.ones((1, 78, 48)), 0.1, 42, (5, 6))[0]
    target_fixed = np.full(N, int(np.floor(0.95 * B0 / H)), dtype=np.int64)
    epsE_main = np.random.default_rng(SEED_E + 1).standard_normal((N, 78, 48))
    epsY_orth = np.random.default_rng(SEED_Y + 1).standard_normal((N, 78, 48))
    cap_o = pd.read_csv(out_dir / 'capacity_o.csv')

    rows = []
    def run_benchmark(ell):
        GE = fields(epsE_main, ell)
        GY_orth = fields(epsY_orth, ell)
        ME_full = mult(GE, 0.15)
        B_own = buck(ME_full, 0.1, 42, (5, 6))
        target_own = np.floor(0.95 * B_own / H).astype(np.int64)

        for regime, gamma, unif_E in [
            ('proportional_gamma1', 1.0, False),
            ('partial_gamma05', 0.5, False),
            ('independent_gamma0', 0.0, False),
            ('uniform_stiffness_mE1', 0.0, True),
        ]:
            if unif_E:
                ME_use = np.ones_like(ME_full)
                MY_use = mult(GY_orth, 0.15)
                tgt_use = target_fixed
            else:
                ME_use = ME_full
                GY = gamma * GE + np.sqrt(max(0.0, 1.0 - gamma * gamma)) * GY_orth
                MY_use = mult(GY, 0.15)
                tgt_use = target_own

            for ns in (1, 6, 48):
                n_strips = 48 // ns
                ME_s = ME_use.reshape(N, 78, n_strips, ns).transpose(0, 2, 1, 3).copy()
                MY_s = MY_use.reshape(N, 78, n_strips, ns).transpose(0, 2, 1, 3).copy()
                lo, hi, ok_at_sr = bracket_strength(ME_s, MY_s, 0.1, 1.424, s_ref, k_slope, tgt_use, "benchmark_5lengths", regime, 0.15, ell, ns)
                comp_sr, _ = solve_walls_hetero(ME_s, MY_s, 0.1, 1.424, s_ref, k_slope, 0.005, tgt_use, False)
                if regime == 'proportional_gamma1':
                    ref_row = cap_o[(cap_o.a == 0.1) & (cap_o.c == 1.424) & (cap_o.V == 0.15) &
                                    (cap_o.ell == ell) & (cap_o.width == ns)].iloc[0]
                    assert abs(lo - ref_row.lo) < 1e-12 and abs(hi - ref_row.hi) < 1e-12, (ell, ns, lo, ref_row.lo, hi, ref_row.hi)
                rows.append(dict(
                    panel='benchmark_5lengths', regime=regime, a=0.1, c=1.424, V=0.15, ell=ell, width=ns,
                    s_ref=s_ref, lo=lo, hi=hi, mid=0.5*(lo + hi),
                    miss_pct=100.0 * (1.0 - ok_at_sr / N), mean_courses=float(comp_sr.mean())
                ))
        print(f"Finished benchmark ell={ell} ({time.time()-t0:.1f}s)", flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run_benchmark, E_LIST))

    # 3. Full 145-series endpoint check (ell=0.25 vs ell=4.0) under INDEPENDENT stiffness and strength (gamma=0)
    # for width=1 and width=48: check target miss at s_r AND 50%-completion strength bracket!
    jobs = [(k, iv) for k in range(15) for iv in range(5)]
    def run_pair(job):
        k, iv = job
        a_val = k / 10.0
        v_val = V_LIST[iv]
        c_vals = C_LIST if k > 0 else C_LIST[:1]
        epsE = np.random.default_rng(SEED_E + k).standard_normal((N, 78, 48))
        epsY = np.random.default_rng(SEED_Y + k).standard_normal((N, 78, 48))
        local_rows = []
        guess = round(40 + 19 * a_val - 2 * a_val * a_val)
        for ell in (0.25, 4.0):
            ME_f = mult(fields(epsE, ell), v_val)
            MY_f = mult(fields(epsY, ell), v_val)
            B_f = buck(ME_f, a_val, guess, (5, 6))
            tgt_f = np.floor(0.95 * B_f / H).astype(np.int64)
            for c_val in c_vals:
                sr = refs[(k, iv, c_val)]
                for ns in (1, 48):
                    n_strips = 48 // ns
                    ME_s = ME_f.reshape(N, 78, n_strips, ns).transpose(0, 2, 1, 3).copy()
                    MY_s = MY_f.reshape(N, 78, n_strips, ns).transpose(0, 2, 1, 3).copy()
                    lo, hi, ok_sr = bracket_strength(ME_s, MY_s, a_val, c_val, sr, k_slope, tgt_f, "grid145_gamma0_endpoints", "independent_gamma0", v_val, ell, ns)
                    local_rows.append(dict(
                        panel='grid145_gamma0_endpoints', regime='independent_gamma0',
                        a=a_val, c=c_val, V=v_val, ell=ell, width=ns,
                        s_ref=sr, lo=lo, hi=hi, mid=0.5*(lo + hi) if np.isfinite(hi) else np.inf,
                        miss_pct=100.0 * (1.0 - ok_sr / N), mean_courses=np.nan
                    ))
                # Within-course control. Keep the same B and separate E and Y means.
                eqE = ME_f.mean(axis=2)[:, None, :, None].copy()
                eqY = MY_f.mean(axis=2)[:, None, :, None].copy()
                bracket_strength(eqE, eqY, a_val, c_val, sr, k_slope, tgt_f,
                                 "mean_control", "independent_gamma0", v_val, ell, 48)
        return local_rows

    with ThreadPoolExecutor(int(os.environ.get('ASYNC_WORK', '12'))) as pool:
        futs = {pool.submit(run_pair, jb): jb for jb in jobs}
        for idx_f, f in enumerate(as_completed(futs)):
            rows.extend(f.result())
            if idx_f < 3 or (idx_f + 1) % 15 == 0:
                print(f"Grid 145 gamma=0 progress: {idx_f+1}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    names = "panel regime a c V ell width ratio fixed n_ok success_bits".split()
    raw = pd.DataFrame(flags, columns=names).sort_values(names[:8])
    assert not raw.duplicated(names[:8]).any()
    assert raw.fixed.sum() == (640 + 290) * len(LEVELS)
    raw.to_csv(out_dir / "decisions_p.csv", index=False, float_format="%.15g")
    df_out = pd.DataFrame(rows).sort_values(['panel', 'regime', 'width', 'a', 'c', 'V', 'ell']).reset_index(drop=True)
    df_out.to_csv(out_dir / 'asynchronous_p.csv', index=False, float_format='%.15g')

    print("\n=== BENCHMARK SUMMARY (a=0.1, c=1.424, V=0.15) ===")
    bm = df_out[df_out.panel == 'benchmark_5lengths']
    for reg, grp in bm.groupby('regime'):
        print(f"-- {reg} --")
        p_mid = grp.pivot(index='width', columns='ell', values='mid')
        print(p_mid.round(4))

    print("\n=== 145-SERIES ENDPOINT DIRECTION SUMMARY FOR INDEPENDENT STIFFNESS & STRENGTH (gamma=0) ===")
    g145 = df_out[df_out.panel == 'grid145_gamma0_endpoints']
    for ns in (1, 48):
        sub = g145[g145.width == ns]
        p_lo = sub.pivot(index=['a', 'c', 'V'], columns='ell', values='lo')
        p_hi = sub.pivot(index=['a', 'c', 'V'], columns='ell', values='hi')
        dn = int((p_lo[0.25] >= p_hi[4.0]).sum())
        up = int((p_hi[0.25] <= p_lo[4.0]).sum())
        unres = 145 - dn - up
        p_miss = sub.pivot(index=['a', 'c', 'V'], columns='ell', values='miss_pct')
        print(f"gamma=0, width={ns:2d}: Lower={dn}, Unresolved={unres}, Higher={up} | mean miss_pct: ell=0.25 -> {p_miss[0.25].mean():.2f}%, ell=4.0 -> {p_miss[4.0].mean():.2f}%")

if __name__ == '__main__':
    main()

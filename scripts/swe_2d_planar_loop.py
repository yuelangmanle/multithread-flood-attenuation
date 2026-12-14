"""
Conservative two-dimensional shallow-water (2D SWE) finite-volume solver on a
90-degree planar bifurcation-confluence loop (dx = dy = 20 m and 10 m).

Solves 2D continuity and horizontal momentum (hu, hv) with Audusse et al. (2004)
hydrostatic reconstruction, 2D HLL Riemann fluxes, semi-implicit Manning friction,
and optional Elder depth-averaged horizontal eddy viscosity.

Outputs:
  - data/swe_2d_planar_loop.csv
  - figures/fig5_2d_swe_verification.png
"""

import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import sys
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import swe_1d_benchmarks as s1

BASE_DIR = ROOT_DIR / "data"
BASE_DIR.mkdir(parents=True, exist_ok=True)
OUT_FIG = ROOT_DIR / "figures" / "fig5_2d_swe_verification.png"

G = 9.81
HDRY = 1e-4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4A525D",
    "axes.linewidth": 0.85,
    "grid.color": "#DCE2E8",
    "grid.linewidth": 0.55,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#D5DCE2",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_NAVY = "#1F4E79"
C_RUST = "#C04B2C"
C_TEAL = "#2A8C82"
C_OCHR = "#C98B2B"
C_PLUM = "#6C4A7E"
C_MUTE = "#8B95A1"
C_CHAR = "#222933"


@njit
def hll_2d_x(hL, huL, hvL, hR, huR, hvR):
    if hL <= HDRY and hR <= HDRY:
        return 0.0, 0.0, 0.0
    uL = huL / hL if hL > HDRY else 0.0
    vL = hvL / hL if hL > HDRY else 0.0
    uR = huR / hR if hR > HDRY else 0.0
    vR = hvR / hR if hR > HDRY else 0.0
    cL = math.sqrt(G * hL) if hL > HDRY else 0.0
    cR = math.sqrt(G * hR) if hR > HDRY else 0.0
    if hL <= HDRY:
        sL = uR - 2.0 * cR
        sR = uR + cR
    elif hR <= HDRY:
        sL = uL - cL
        sR = uL + 2.0 * cL
    else:
        sL = min(uL - cL, uR - cR)
        sR = max(uL + cL, uR + cR)
    FL_h = huL if hL > HDRY else 0.0
    FL_hu = (huL * uL + 0.5 * G * hL * hL) if hL > HDRY else 0.0
    FL_hv = (huL * vL) if hL > HDRY else 0.0
    FR_h = huR if hR > HDRY else 0.0
    FR_hu = (huR * uR + 0.5 * G * hR * hR) if hR > HDRY else 0.0
    FR_hv = (huR * vR) if hR > HDRY else 0.0
    if sL >= 0.0:
        return FL_h, FL_hu, FL_hv
    if sR <= 0.0:
        return FR_h, FR_hu, FR_hv
    inv = 1.0 / max(sR - sL, 1e-12)
    Fh = (sR * FL_h - sL * FR_h + sL * sR * (hR - hL)) * inv
    Fhu = (sR * FL_hu - sL * FR_hu + sL * sR * (huR - huL)) * inv
    Fhv = (sR * FL_hv - sL * FR_hv + sL * sR * (hvR - hvL)) * inv
    return Fh, Fhu, Fhv


@njit
def build_2d_domain(enable_bif=True, dx=20.0):
    """
    Staircase-free 2D planar loop parameterized by refinement factor rf = round(20 / dx):
      dx = 20 m (rf=1): 3,728 active cells (6 mainstem, 4 anabranch).
      dx = 10 m (rf=2): 14,912 active cells (12 mainstem, 8 anabranch).
      Mainstem:  6,080 m long, W1 = 120 m, S1 = 3.0e-4, n1 = 0.030.
      Anabranch: L1 = 4,000 m, L2 = 9,520 m, W2 = 80 m, z_sill = z2_m = 2.2 m, n2 = 0.048, harmonic loop closure.
    """
    rf = int(round(20.0 / dx))
    nx = 304 * rf
    ny = 146 * rf
    jm = 6 * rf
    ib0, ib1 = 50 * rf, 54 * rf
    ic0, ic1 = 250 * rf, 254 * rf
    jt0 = 142 * rf

    active = np.zeros((nx, ny), dtype=np.int8)
    z = np.full((nx, ny), 100.0)
    nman = np.full((nx, ny), 0.030)
    S1 = 3.0e-4

    for i in range(nx):
        zi = (nx - 0.5 - i) * dx * S1
        for j in range(jm):
            active[i, j] = 1
            z[i, j] = zi
            nman[i, j] = 0.030

    z_top = (nx - 0.5 - 52.0 * rf) * dx * S1 + 2.2
    z_bot = (nx - 0.5 - 252.0 * rf) * dx * S1 + 2.2
    s_tot = 476.0 * rf
    if enable_bif:
        for j in range(jm, ny):
            for i in range(ib0, ib1):
                active[i, j] = 1
                s_c = (j - (jm - 0.5))
                if j >= jt0:
                    s_c = 136.0 * rf + (j - (jt0 - 0.5)) * 0.5 + (i - (ib0 - 0.5)) * 0.5
                frac = min(max(s_c / s_tot, 0.0), 1.0)
                z[i, j] = z_top * (1.0 - frac) + z_bot * frac
                nman[i, j] = 0.048
        for i in range(ib1, ic0):
            for j in range(jt0, ny):
                active[i, j] = 1
                s_c = 140.0 * rf + (i - (ib1 - 0.5))
                frac = s_c / s_tot
                z[i, j] = z_top * (1.0 - frac) + z_bot * frac
                nman[i, j] = 0.048
        for j in range(jm, ny):
            for i in range(ic0, ic1):
                active[i, j] = 1
                s_c = 340.0 * rf + (jt0 - 0.5 - j)
                if j >= jt0:
                    s_c = 336.0 * rf + (i - (ic0 - 0.5)) * 0.5 + (ny - 0.5 - j) * 0.5
                frac = min(max(s_c / s_tot, 0.0), 1.0)
                z[i, j] = z_top * (1.0 - frac) + z_bot * frac
                nman[i, j] = 0.048
    return active, z, nman


@njit
def test_2d_c_property(dx=20.0):
    """Verify exact 2D lake-at-rest C-property over the 2.2 m perched sill and sloping 2D bed."""
    active, z, _ = build_2d_domain(True, dx)
    nx, ny = active.shape
    eta0 = 10.0
    max_res = 0.0
    for i in range(nx):
        for j in range(ny):
            if active[i, j] == 0:
                continue
            hL = max(0.0, eta0 - z[i, j])
            if i + 1 < nx and active[i + 1, j] == 1:
                hR = max(0.0, eta0 - z[i + 1, j])
                zs = max(z[i, j], z[i + 1, j])
                hLs = max(0.0, z[i, j] + hL - zs)
                hRs = max(0.0, z[i + 1, j] + hR - zs)
                Fh, Fhu, Fhv = hll_2d_x(hLs, 0.0, 0.0, hRs, 0.0, 0.0)
                resL = abs(Fhu + 0.5 * G * (hL * hL - hLs * hLs) - 0.5 * G * hL * hL)
                resR = abs(Fhu + 0.5 * G * (hR * hR - hRs * hRs) - 0.5 * G * hR * hR)
                max_res = max(max_res, abs(Fh), abs(Fhv), resL, resR)
            if j + 1 < ny and active[i, j + 1] == 1:
                hR = max(0.0, eta0 - z[i, j + 1])
                zs = max(z[i, j], z[i, j + 1])
                hLs = max(0.0, z[i, j] + hL - zs)
                hRs = max(0.0, z[i, j + 1] + hR - zs)
                Fh, Fhv, Fhu = hll_2d_x(hLs, 0.0, 0.0, hRs, 0.0, 0.0)
                resL = abs(Fhv + 0.5 * G * (hL * hL - hLs * hLs) - 0.5 * G * hL * hL)
                resR = abs(Fhv + 0.5 * G * (hR * hR - hRs * hRs) - 0.5 * G * hR * hR)
                max_res = max(max_res, abs(Fh), abs(Fhu), resL, resR)
    return max_res


@njit
def run_2d_loop(Q_in, dt_out, enable_bif=True, backwater=True, dx=20.0, snap_it=-1, alpha_t=0.0):
    active, z, nman = build_2d_domain(enable_bif, dx)
    nx, ny = active.shape
    rf = int(round(20.0 / dx))
    jm = 6 * rf
    ic0, ic1 = 250 * rf, 254 * rf
    S1 = 3.0e-4

    cell_id = np.full((nx, ny), -1, dtype=np.int32)
    n_act = 0
    for i in range(nx):
        for j in range(ny):
            if active[i, j] == 1:
                cell_id[i, j] = n_act
                n_act += 1

    z_a = np.empty(n_act)
    n_a = np.empty(n_act)
    ci_a = np.empty(n_act, dtype=np.int32)
    cj_a = np.empty(n_act, dtype=np.int32)
    for i in range(nx):
        for j in range(ny):
            cid = cell_id[i, j]
            if cid >= 0:
                z_a[cid] = z[i, j]
                n_a[cid] = nman[i, j]
                ci_a[cid] = i
                cj_a[cid] = j

    xf_L = np.empty(n_act, dtype=np.int32)
    xf_R = np.empty(n_act, dtype=np.int32)
    n_xf = 0
    yf_L = np.empty(n_act, dtype=np.int32)
    yf_R = np.empty(n_act, dtype=np.int32)
    yf_is_conf = np.zeros(n_act, dtype=np.int8)
    n_yf = 0
    for i in range(nx):
        for j in range(ny):
            cL = cell_id[i, j]
            if cL < 0:
                continue
            if i + 1 < nx and cell_id[i + 1, j] >= 0:
                xf_L[n_xf] = cL
                xf_R[n_xf] = cell_id[i + 1, j]
                n_xf += 1
            if j + 1 < ny and cell_id[i, j + 1] >= 0:
                yf_L[n_yf] = cL
                yf_R[n_yf] = cell_id[i, j + 1]
                if j == jm - 1 and i >= ic0 and i < ic1:
                    yf_is_conf[n_yf] = 1
                n_yf += 1

    wall_L = np.zeros(n_act, dtype=np.int8)
    wall_R = np.zeros(n_act, dtype=np.int8)
    wall_B = np.zeros(n_act, dtype=np.int8)
    wall_T = np.zeros(n_act, dtype=np.int8)
    for i in range(nx):
        for j in range(ny):
            c = cell_id[i, j]
            if c < 0:
                continue
            if i > 0 and cell_id[i - 1, j] < 0:
                wall_L[c] = 1
            if i + 1 < nx and cell_id[i + 1, j] < 0:
                wall_R[c] = 1
            if j == 0 or cell_id[i, j - 1] < 0:
                wall_B[c] = 1
            if j + 1 == ny or cell_id[i, j + 1] < 0:
                wall_T[c] = 1

    in_cells = np.empty(jm, dtype=np.int32)
    out_cells = np.empty(jm, dtype=np.int32)
    for j in range(jm):
        in_cells[j] = cell_id[0, j]
        out_cells[j] = cell_id[nx - 1, j]

    q0 = Q_in[0]
    W1 = float(jm) * dx
    y0 = 1.0
    for _ in range(40):
        A = W1 * y0
        R = A / (W1 + 2.0 * y0)
        q_cur = (1.0 / 0.030) * A * (R ** (2.0 / 3.0)) * math.sqrt(S1)
        y0 *= (q0 / max(q_cur, 1e-6)) ** 0.4

    h = np.zeros(n_act)
    hu = np.zeros(n_act)
    hv = np.zeros(n_act)
    for c in range(n_act):
        if cj_a[c] < jm:
            h[c] = y0
            hu[c] = q0 / W1

    s_init = np.sum(h) * dx * dx
    dh = np.zeros(n_act)
    dhu = np.zeros(n_act)
    dhv = np.zeros(n_act)

    nt = Q_in.shape[0]
    Q_out = np.zeros(nt)
    Q_conf_ts = np.zeros(nt)
    min_Q_conf = 1e9
    max_Fr_bulk = 0.0
    inv_dx = 1.0 / dx

    snap_h = np.zeros((nx, ny))
    snap_u = np.zeros((nx, ny))
    snap_v = np.zeros((nx, ny))

    for it in range(nt):
        qi = Q_in[it]
        t_rem = dt_out
        q_out_acc = 0.0
        q_conf_acc = 0.0
        while t_rem > 1e-9:
            max_spd = 1e-4
            max_nu = 0.0
            for c in range(n_act):
                hc = h[c]
                if hc > HDRY:
                    uc = hu[c] / hc
                    vc = hv[c] / hc
                    spd = math.sqrt(uc * uc + vc * vc)
                    cc = math.sqrt(G * hc)
                    sp = max(abs(uc) + cc, abs(vc) + cc)
                    if sp > max_spd:
                        max_spd = sp
                    if alpha_t > 0.0:
                        nu = alpha_t * math.sqrt(G) * n_a[c] * spd * (hc ** (5.0 / 6.0))
                        if nu > max_nu:
                            max_nu = nu
            dt_adv = 0.42 * dx / max_spd
            dt_diff = 0.20 * dx * dx / max(max_nu, 1e-9) if alpha_t > 0.0 else 1e9
            dts = min(t_rem, min(dt_adv, dt_diff))
            t_rem -= dts

            for c in range(n_act):
                dh[c] = 0.0
                dhu[c] = 0.0
                dhv[c] = 0.0
                hc = h[c]
                if hc > HDRY:
                    p_wall = 0.5 * G * hc * hc * inv_dx
                    if wall_L[c] == 1:
                        dhu[c] += p_wall
                    if wall_R[c] == 1:
                        dhu[c] -= p_wall
                    if wall_B[c] == 1:
                        dhv[c] += p_wall
                    if wall_T[c] == 1:
                        dhv[c] -= p_wall

            q_in_u = qi / W1
            for k in range(jm):
                c = in_cells[k]
                hc = max(h[c], 0.1)
                u_in = q_in_u / hc
                dh[c] += q_in_u * inv_dx
                dhu[c] += (q_in_u * u_in + 0.5 * G * hc * hc) * inv_dx

            for k in range(jm):
                c = out_cells[k]
                hc = h[c]
                if hc > HDRY:
                    q_dn_u = (1.0 / 0.030) * (hc ** (5.0 / 3.0)) * math.sqrt(S1)
                    u_dn = q_dn_u / hc
                    dh[c] -= q_dn_u * inv_dx
                    dhu[c] -= (q_dn_u * u_dn + 0.5 * G * hc * hc) * inv_dx
                    q_out_acc += q_dn_u * dx * dts

            for f in range(n_xf):
                cL = xf_L[f]
                cR = xf_R[f]
                hL = h[cL]
                hR = h[cR]
                if hL <= HDRY and hR <= HDRY:
                    continue
                zs = max(z_a[cL], z_a[cR])
                hLs = max(0.0, z_a[cL] + hL - zs)
                hRs = max(0.0, z_a[cR] + hR - zs)
                rL = hLs / hL if hL > HDRY else 0.0
                rR = hRs / hR if hR > HDRY else 0.0
                Fh, Fhu, Fhv = hll_2d_x(hLs, hu[cL] * rL, hv[cL] * rL, hRs, hu[cR] * rR, hv[cR] * rR)
                if alpha_t > 0.0 and hLs > HDRY and hRs > HDRY:
                    uL, vL = hu[cL] / hL, hv[cL] / hL
                    uR, vR = hu[cR] / hR, hv[cR] / hR
                    hf = 0.5 * (hLs + hRs)
                    nf = 0.5 * (n_a[cL] + n_a[cR])
                    spdf = 0.5 * (math.sqrt(uL * uL + vL * vL) + math.sqrt(uR * uR + vR * vR))
                    nuf = alpha_t * math.sqrt(G) * nf * spdf * (hf ** (5.0 / 6.0))
                    Fhu -= nuf * hf * (uR - uL) * inv_dx
                    Fhv -= nuf * hf * (vR - vL) * inv_dx
                dh[cL] -= Fh * inv_dx
                dhu[cL] -= (Fhu + 0.5 * G * (hL * hL - hLs * hLs)) * inv_dx
                dhv[cL] -= Fhv * inv_dx
                dh[cR] += Fh * inv_dx
                dhu[cR] += (Fhu + 0.5 * G * (hR * hR - hRs * hRs)) * inv_dx
                dhv[cR] += Fhv * inv_dx

            q_conf_now = 0.0
            for f in range(n_yf):
                cL = yf_L[f]
                cR = yf_R[f]
                hL = h[cL]
                hR = h[cR]
                if hL <= HDRY and hR <= HDRY:
                    continue
                zs = max(z_a[cL], z_a[cR])
                hLs = max(0.0, z_a[cL] + hL - zs)
                hRs = max(0.0, z_a[cR] + hR - zs)
                if (not backwater) and yf_is_conf[f] == 1:
                    hLs = 0.0
                rL = hLs / hL if hL > HDRY else 0.0
                rR = hRs / hR if hR > HDRY else 0.0
                Fh, Fhv, Fhu = hll_2d_x(hLs, hv[cL] * rL, hu[cL] * rL, hRs, hv[cR] * rR, hu[cR] * rR)
                if alpha_t > 0.0 and hLs > HDRY and hRs > HDRY:
                    uL, vL = hu[cL] / hL, hv[cL] / hL
                    uR, vR = hu[cR] / hR, hv[cR] / hR
                    hf = 0.5 * (hLs + hRs)
                    nf = 0.5 * (n_a[cL] + n_a[cR])
                    spdf = 0.5 * (math.sqrt(uL * uL + vL * vL) + math.sqrt(uR * uR + vR * vR))
                    nuf = alpha_t * math.sqrt(G) * nf * spdf * (hf ** (5.0 / 6.0))
                    Fhv -= nuf * hf * (vR - vL) * inv_dx
                    Fhu -= nuf * hf * (uR - uL) * inv_dx
                if yf_is_conf[f] == 1:
                    q_conf_now -= Fh * dx
                dh[cL] -= Fh * inv_dx
                dhv[cL] -= (Fhv + 0.5 * G * (hL * hL - hLs * hLs)) * inv_dx
                dhu[cL] -= Fhu * inv_dx
                dh[cR] += Fh * inv_dx
                dhv[cR] += (Fhv + 0.5 * G * (hR * hR - hRs * hRs)) * inv_dx
                dhu[cR] += Fhu * inv_dx
            q_conf_acc += q_conf_now * dts
            if enable_bif and q_conf_now < min_Q_conf:
                min_Q_conf = q_conf_now

            for c in range(n_act):
                hn = h[c] + dts * dh[c]
                if hn <= HDRY:
                    h[c] = max(hn, 0.0)
                    hu[c] = 0.0
                    hv[c] = 0.0
                else:
                    hun = hu[c] + dts * dhu[c]
                    hvn = hv[c] + dts * dhv[c]
                    u_old = hu[c] / max(h[c], HDRY) if h[c] > HDRY else 0.0
                    v_old = hv[c] / max(h[c], HDRY) if h[c] > HDRY else 0.0
                    spd = math.sqrt(u_old * u_old + v_old * v_old)
                    cf = G * n_a[c] * n_a[c] * spd / (hn ** (4.0 / 3.0))
                    denom = 1.0 + dts * cf
                    h[c] = hn
                    hu[c] = hun / denom
                    hv[c] = hvn / denom
                    if hn > 0.15:
                        fr = math.sqrt((hu[c] / hn) ** 2 + (hv[c] / hn) ** 2) / math.sqrt(G * hn)
                        if fr > max_Fr_bulk:
                            max_Fr_bulk = fr

        Q_out[it] = q_out_acc / dt_out
        Q_conf_ts[it] = q_conf_acc / dt_out
        if it == snap_it:
            for c in range(n_act):
                ii = ci_a[c]
                jj = cj_a[c]
                snap_h[ii, jj] = h[c]
                if h[c] > HDRY:
                    snap_u[ii, jj] = hu[c] / h[c]
                    snap_v[ii, jj] = hv[c] / h[c]

    s_end = np.sum(h) * dx * dx
    return Q_out, Q_conf_ts, s_end - s_init, min_Q_conf, max_Fr_bulk, n_act, snap_h, snap_u, snap_v


def make_right_skewed_gamma(t_sec, Q_base, Qp, sig_hr, k_shape=3, t_start_hr=1.5):
    m = k_shape - 1.0
    sig_s = sig_hr * 3600.0
    theta = sig_s / math.sqrt(k_shape)
    tp = m * theta
    tau = np.maximum(t_sec - t_start_hr * 3600.0, 0.0)
    u = tau / max(tp, 1e-6)
    shape = np.where(tau > 0.0, (u ** m) * np.exp(m * (1.0 - u)), 0.0)
    Q = Q_base + (Qp - Q_base) * shape
    Q[0] = Q_base
    return Q


def main():
    t_start = time.time()
    c_res = test_2d_c_property(20.0)
    print(f"2D SWE lake-at-rest C-property max residual over 2.2 m perched sill/bed: {c_res:.3e}")

    dt_out = 300.0
    Q_base = 80.0
    Qp = 3200.0
    L1_c, L2_c, W1_c, W2_c = 4000.0, 9520.0, 120.0, 80.0
    S1_c, S2_c = 3.0e-4, 3.0e-4 * (4000.0 / 9520.0)
    spec1d = [s1.make_uniform_spec(L1_c, L2_c, W1_c, W2_c, 0.030, 0.048, S1_c, S2_c, 2.2, 2.2, dx=200.0)]
    geom1d = [(L1_c, L2_c, W1_c, W2_c, 0.030, 0.048, S1_c, S2_c, 2.2, 2.2)]

    cases = [
        ("2D Bimodal Gaussian (σ=0.8h)", "gauss", 0.8, 22.0, True),
        ("2D Right-skewed Gamma (k=3, σ=0.8h)", "gamma3", 0.8, 22.0, False),
        ("2D Unimodal Gaussian (σ=4.8h)", "gauss", 4.8, 42.0, False),
    ]

    rows = []
    bimodal_store = {}
    for lbl, kind, sig, t_end_hr, do_nobw in cases:
        t_sec = np.arange(0.0, t_end_hr * 3600.0, dt_out)
        if kind == "gauss":
            t0 = max(4.0, 3.2 * sig) * 3600.0
            Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - t0) / (sig * 3600.0)) ** 2))
            Q_in[0] = Q_base
            snap_idx = int(round((t0 + 1800.0) / dt_out)) if do_nobw else -1
        else:
            Q_in = make_right_skewed_gamma(t_sec, Q_base, Qp, sig, k_shape=3, t_start_hr=2.5)
            snap_idx = -1

        Q_tr2, _, _, _, _, _, _, _, _ = run_2d_loop(Q_in, dt_out, enable_bif=False, backwater=True)
        Q_bf2, Q_cf2, dS_bf2, minQ2_2d, fr2d, n_act, sh, su, sv = run_2d_loop(
            Q_in, dt_out, enable_bif=True, backwater=True, snap_it=snap_idx
        )
        # Re-run snapshot at exact peak reverse backflow time for maximum clarity
        if do_nobw:
            peak_rev_it = int(np.argmin(Q_cf2))
            _, _, _, _, _, _, sh, su, sv = run_2d_loop(
                Q_in, dt_out, enable_bif=True, backwater=True, snap_it=peak_rev_it
            )
            Q_nb2, _, _, _, _, _, _, _, _ = run_2d_loop(Q_in, dt_out, enable_bif=True, backwater=False)
            rp_2d_nobw = float((np.max(Q_nb2) - Q_base) / (np.max(Q_tr2) - Q_base))
        else:
            Q_nb2 = None
            rp_2d_nobw = np.nan

        vol_in = np.sum(Q_in - Q_base) * dt_out
        mb2 = abs((np.sum(Q_bf2 - Q_base) * dt_out + dS_bf2) - vol_in) / vol_in * 100.0
        rp_2d = float((np.max(Q_bf2) - Q_base) / (np.max(Q_tr2) - Q_base))

        Q_tr1, _, _, _, _, _, _, _, _ = s1.run_swe(Q_in, dt_out, spec1d, enable_bif=False, dx=200.0)
        Q_bf1, _, _, minQ2_1d, _, _, _, _, _ = s1.run_swe(Q_in, dt_out, spec1d, enable_bif=True, dx=200.0, backwater=True)
        rp_1d = float((np.max(Q_bf1) - Q_base) / (np.max(Q_tr1) - Q_base))
        if do_nobw:
            Q_nb1, _, _, _, _, _, _, _, _ = s1.run_swe(Q_in, dt_out, spec1d, enable_bif=True, dx=200.0, backwater=False)
            rp_1d_nobw = float((np.max(Q_nb1) - Q_base) / (np.max(Q_tr1) - Q_base))
        else:
            rp_1d_nobw = np.nan

        _, _, _, _, B_v, Bc_v, is_bi, rp_pred, rp_var = s1.predict_corridor_mixture(Qp, sig, geom1d, Q_base, True)

        print(f"\n{lbl}:")
        print(f"  2D SWE: Rp={rp_2d:.4f} (No-BW={rp_2d_nobw:.4f}) | minQ2={minQ2_2d:.1f} m3/s | maxFr(h>0.15m)={fr2d:.2f} | MB={mb2:.2e}%")
        print(f"  1D SWE: Rp={rp_1d:.4f} (No-BW={rp_1d_nobw:.4f}) | minQ2={minQ2_1d:.1f} m3/s")
        print(f"  Closure: Rp_pred={rp_pred:.4f} (Δ vs 2D = {rp_pred-rp_2d:+.4f}) | VarScale={rp_var:.4f} | B={B_v:.2f} / Bc={Bc_v:.2f}")

        rows.append({
            "case_label": lbl, "sigma_in_hr": sig, "B_bimod": B_v, "Bc_alpha": Bc_v,
            "Rp_2D_SWE": rp_2d, "Rp_2D_NoBW": rp_2d_nobw, "Rp_1D_SWE": rp_1d, "Rp_1D_NoBW": rp_1d_nobw,
            "Rp_closure": rp_pred, "Rp_varscale": rp_var,
            "min_Q2_2D_m3s": minQ2_2d, "min_Q2_1D_m3s": minQ2_1d,
            "max_Fr_2D_bulk": fr2d, "mass_err_2D_pct": mb2, "c_prop_2D": c_res,
        })
        if do_nobw:
            bimodal_store = dict(
                t_hr=t_sec / 3600.0, Q_tr2=Q_tr2, Q_bf2=Q_bf2, Q_nb2=Q_nb2, Q_bf1=Q_bf1,
                Q_cf2=Q_cf2, sh=sh, su=su, sv=sv, t_snap_hr=peak_rev_it * dt_out / 3600.0,
                minQ2_2d=minQ2_2d, rp_2d=rp_2d, rp_2d_nobw=rp_2d_nobw,
            )

    # Grid refinement run at dx = dy = 10 m (14,912 active cells: 12 mainstem, 8 anabranch)
    c_res_10 = test_2d_c_property(10.0)
    print(f"\nRunning 2D SWE refinement benchmark at dx = dy = 10 m (C-property = {c_res_10:.3e})...", flush=True)
    t_sec_bi = np.arange(0.0, 22.0 * 3600.0, dt_out)
    t0_bi = 4.0 * 3600.0
    Q_in_bi = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec_bi - t0_bi) / (0.8 * 3600.0)) ** 2))
    Q_in_bi[0] = Q_base
    Q_tr2_10, _, _, _, _, _, _, _, _ = run_2d_loop(Q_in_bi, dt_out, enable_bif=False, backwater=True, dx=10.0)
    peak_rev_it_20 = int(round(bimodal_store["t_snap_hr"] * 3600.0 / dt_out))
    Q_bf2_10, Q_cf2_10, dS_bf2_10, minQ2_10, fr2d_10, n_act_10, sh10, su10, sv10 = run_2d_loop(
        Q_in_bi, dt_out, enable_bif=True, backwater=True, dx=10.0, snap_it=peak_rev_it_20
    )
    Q_nb2_10, _, _, _, _, _, _, _, _ = run_2d_loop(
        Q_in_bi, dt_out, enable_bif=True, backwater=False, dx=10.0
    )
    vol_in_bi = np.sum(Q_in_bi - Q_base) * dt_out
    mb2_10 = abs((np.sum(Q_bf2_10 - Q_base) * dt_out + dS_bf2_10) - vol_in_bi) / vol_in_bi * 100.0
    rp_2d_10 = float((np.max(Q_bf2_10) - Q_base) / (np.max(Q_tr2_10) - Q_base))
    rp_2d_nobw_10 = float((np.max(Q_nb2_10) - Q_base) / (np.max(Q_tr2_10) - Q_base))
    r0 = rows[0]
    print(f"2D Bimodal Gaussian (dx=10 m, {n_act_10:,} cells): Rp={rp_2d_10:.4f} (No-BW={rp_2d_nobw_10:.4f}, boost=+{(rp_2d_nobw_10-rp_2d_10)*100:.2f}%, vs 20 m: {rp_2d_10-r0['Rp_2D_SWE']:+.4f}, vs 1D: {rp_2d_10-r0['Rp_1D_SWE']:+.4f}) | minQ2={minQ2_10:.1f} m3/s | maxFr={fr2d_10:.2f} | MB={mb2_10:.2e}%", flush=True)
    rows.append({
        "case_label": "2D Bimodal Gaussian (dx=10m, σ=0.8h)", "sigma_in_hr": 0.8,
        "B_bimod": r0["B_bimod"], "Bc_alpha": r0["Bc_alpha"],
        "Rp_2D_SWE": rp_2d_10, "Rp_2D_NoBW": rp_2d_nobw_10, "Rp_1D_SWE": r0["Rp_1D_SWE"], "Rp_1D_NoBW": r0["Rp_1D_NoBW"],
        "Rp_closure": r0["Rp_closure"], "Rp_varscale": r0["Rp_varscale"],
        "min_Q2_2D_m3s": minQ2_10, "min_Q2_1D_m3s": r0["min_Q2_1D_m3s"],
        "max_Fr_2D_bulk": fr2d_10, "mass_err_2D_pct": mb2_10, "c_prop_2D": c_res_10,
    })

    df_2d = pd.DataFrame(rows)
    df_2d.to_csv(BASE_DIR / "swe_2d_planar_loop.csv", index=False)
    print(f"\nSaved data/swe_2d_planar_loop.csv (total wall time: {time.time() - t_start:.1f} s)")

    # =========================================================================
    # Plot 3-panel 2D shallow-water verification figure (Fig. 5)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=300, facecolor="white")

    # Panel (a): Outlet hydrograph comparison (2D 20m + 10m vs 2D No-BW vs 1D SWE)
    ax = axes[0]
    t_hr = bimodal_store["t_hr"]
    ax.plot(t_hr, bimodal_store["Q_tr2"], "--", color=C_NAVY, lw=2.0, label="2D single-threaded SWE")
    ax.plot(t_hr, bimodal_store["Q_nb2"], ":", color=C_OCHR, lw=2.0,
            label=f"2D no-backwater ($R_p = {bimodal_store['rp_2d_nobw']:.3f}$)")
    ax.plot(t_hr, bimodal_store["Q_bf2"], "-", color=C_RUST, lw=2.6,
            label=f"Full 2D SWE, 20 m ($R_p = {bimodal_store['rp_2d']:.3f}$)")
    ax.plot(t_hr, Q_bf2_10, "--", color="#7A1F12", lw=1.6, alpha=0.92,
            label=f"Full 2D SWE, 10 m ($R_p = {rp_2d_10:.3f}$)")
    ax.plot(t_hr, bimodal_store["Q_bf1"], "-.", color=C_TEAL, lw=1.6, alpha=0.88,
            label=f"Full 1D SWE ($R_p = {df_2d.iloc[0]['Rp_1D_SWE']:.3f}$)")
    bw_boost_20 = (bimodal_store["rp_2d_nobw"] - bimodal_store["rp_2d"]) * 100.0
    bw_boost_10 = (rp_2d_nobw_10 - rp_2d_10) * 100.0
    ax.annotate(
        f"2D backwater boost:\n"
        f"20 m: +{bw_boost_20:.1f}% ({bimodal_store['minQ2_2d']:.0f} m$^3$ s$^{{-1}}$)\n"
        f"10 m: +{bw_boost_10:.1f}% ({minQ2_10:.0f} m$^3$ s$^{{-1}}$)",
        xy=(5.2, np.max(Q_bf2_10)), xytext=(8.2, 1820),
        arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.1),
        fontsize=6.9, fontweight="bold", color=C_RUST,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#E0C4BB", lw=0.85)
    )
    ax.set_xlim(2.5, 16.0)
    ax.set_ylim(0, 3450)
    ax.set_xlabel("Time $t$ (hr)")
    ax.set_ylabel("Outlet discharge $Q$ (m$^3$ s$^{-1}$)")
    ax.set_title("a   Full 2D (20 m & 10 m) vs. 1D SWE ($90^\\circ$ loop)", loc="left", pad=10)
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.4)

    # Panel (b): Live 10 m High-Res 2D Confluence Junction Velocity Field & Reverse Backwater Plume
    ax = axes[1]
    i0, i1 = 238 * 2, 266 * 2
    j0, j1 = 0, 26 * 2
    sub_h = sh10[i0:i1, j0:j1].T
    sub_u = su10[i0:i1, j0:j1].T
    sub_v = sv10[i0:i1, j0:j1].T
    act_full, _, _ = build_2d_domain(True, 10.0)
    sub_act = act_full[i0:i1, j0:j1].T
    masked_h = np.ma.masked_where(sub_act == 0, sub_h)

    x_m = (np.arange(i0, i1) - 252.0 * 2 + 0.5) * 10.0
    y_m = (np.arange(j0, j1) + 0.5) * 10.0
    ax.set_facecolor("#EDEBE6")
    pcm = ax.pcolormesh(x_m, y_m, masked_h, cmap="YlGnBu", vmin=0.0, vmax=8.5, shading="auto")
    cbar = plt.colorbar(pcm, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Water depth $h$ (m)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)

    Xg, Yg = np.meshgrid(x_m, y_m)
    wet = (sub_act == 1) & (sub_h > 0.25)
    mask_q = np.zeros_like(wet)
    mask_q[2:12:3, ::5] = wet[2:12:3, ::5]
    mask_q[12:50:4, 24:32:2] = wet[12:50:4, 24:32:2]
    ax.quiver(Xg[mask_q], Yg[mask_q], sub_u[mask_q], sub_v[mask_q],
              color="#1A222B", scale=28.0, width=0.0040, headwidth=3.6, headlength=4.2, zorder=4)
    ax.plot([-40, 40], [120, 120], "--", color=C_RUST, lw=1.8, zorder=5)
    ax.text(-245, 390, "Alluvial island\n(reflective walls)", fontsize=7.4, color="#6B655B", fontweight="bold")
    ax.annotate(f"Reverse 2D inflow\ninto anabranch\n($v > 0$, ${minQ2_10:.0f}$ m$^3$ s$^{{-1}}$)",
                xy=(0, 210), xytext=(72, 330),
                arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.2),
                fontsize=7.2, fontweight="bold", color=C_RUST,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RUST, lw=0.8))
    ax.text(-255, 58, "Mainstem flow", fontsize=7.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.14", fc=C_NAVY, ec="none", alpha=0.65))
    ax.set_xlabel("Distance relative to confluence center $x$ (m)")
    ax.set_ylabel("Cross-stream distance $y$ (m)")
    ax.set_title(f"b   2D reverse plume at $\\Delta x = 10$ m ($t = {bimodal_store['t_snap_hr']:.1f}$ hr)", loc="left", pad=10)

    # Panel (c): 3-Regime Comparison Bar Chart (2D SWE vs 1D SWE vs Closure vs Variance Scaling)
    ax = axes[2]
    df_3 = df_2d.iloc[:3].reset_index(drop=True)
    x = np.arange(len(df_3))
    w = 0.20
    ax.bar(x - 1.5 * w, df_3["Rp_2D_SWE"], width=w, color=C_RUST, edgecolor="white", lw=0.7, label="Full 2D SWE (20 m)")
    ax.scatter([0 - 1.5 * w], [rp_2d_10], s=42, marker="D", color="#7A1F12", edgecolors="white", lw=0.8, zorder=6,
               label=f"Full 2D SWE (10 m: {rp_2d_10:.3f})")
    ax.bar(x - 0.5 * w, df_3["Rp_1D_SWE"], width=w, color=C_NAVY, edgecolor="white", lw=0.7, label="Full 1D SWE")
    ax.bar(x + 0.5 * w, df_3["Rp_closure"], width=w, color=C_TEAL, edgecolor="white", lw=0.7, label="Reduced-order closure")
    ax.bar(x + 1.5 * w, df_3["Rp_varscale"], width=w, color=C_MUTE, alpha=0.85, edgecolor="white", lw=0.7, label="Variance scaling")
    for i, r in df_3.iterrows():
        ax.text(i - 1.5 * w, max(r["Rp_2D_SWE"], rp_2d_10 if i == 0 else 0) + 0.025, f"{r['Rp_2D_SWE']:.2f}", ha="center", fontsize=6.4, fontweight="bold", color=C_RUST)
        ax.text(i + 0.5 * w, r["Rp_closure"] + 0.015, f"{r['Rp_closure']:.2f}", ha="center", fontsize=6.4, fontweight="bold", color=C_TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(["Bimodal\nGaussian\n($\\sigma=0.8$ h)", "Right-skewed\nGamma ($k=3$)\n($\\sigma=0.8$ h)", "Unimodal\nGaussian\n($\\sigma=4.8$ h)"], fontsize=7.6)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Excess peak discharge ratio $R_p$")
    ax.set_title("c   2D SWE vs. 1D SWE & reduced-order closure", loc="left", pad=10)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="lower right", fontsize=6.4)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", OUT_FIG)


if __name__ == "__main__":
    main()

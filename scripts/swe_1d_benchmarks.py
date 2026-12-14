"""
Coupled one-dimensional dynamic Saint-Venant (1D SWE) and local-inertial (LInA)
finite-volume solvers for multi-loop bifurcated river corridors, together with
the reduced-order path-mixture and M1 confluence backwater closure.

Outputs (written to data/):
  - swe_1d_suite_a.csv
  - swe_1d_suites_bc.csv
  - swe_1d_process_isolation.csv
  - swe_1d_suite_d.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
BASE_DIR = ROOT_DIR / "data"
BASE_DIR.mkdir(parents=True, exist_ok=True)
G_ACC = 9.81
H_DRY = 1e-5


# =============================================================================
# 1. EXACT FINITE-WIDTH & COMPOUND CROSS-SECTION GEOMETRY (Valiani & Caleffi 2024)
# =============================================================================
@njit
def area_from_y(y, W, y_bf, W_fp):
    if y <= 0.0:
        return 0.0
    if W_fp <= 0.0 or y <= y_bf:
        return W * y
    return W * y + W_fp * (y - y_bf)


@njit
def y_from_area(A, W, y_bf, W_fp):
    if A <= 0.0:
        return 0.0
    if W_fp <= 0.0:
        return A / W
    A_bf = W * y_bf
    if A <= A_bf:
        return A / W
    return y_bf + (A - A_bf) / (W + W_fp)


@njit
def top_width_from_y(y, W, y_bf, W_fp):
    if W_fp > 0.0 and y > y_bf:
        return W + W_fp
    return W


@njit
def hydrostatic_I1(y, W, y_bf, W_fp):
    """Exact hydrostatic pressure integral I1(y) = int_0^y (y - eta) b(eta) d(eta)."""
    if y <= 0.0:
        return 0.0
    if W_fp <= 0.0 or y <= y_bf:
        return 0.5 * W * y * y
    dy = y - y_bf
    return 0.5 * W * y * y + 0.5 * W_fp * dy * dy


@njit
def wave_celerity(y, W, y_bf, W_fp):
    """Exact compound-channel dynamic gravity wave celerity c = sqrt(g * A / b)."""
    if y <= H_DRY:
        return 0.0
    A = area_from_y(y, W, y_bf, W_fp)
    b = top_width_from_y(y, W, y_bf, W_fp)
    return np.sqrt(G_ACC * A / b)


@njit
def conveyance_K(y, W, n_ch, y_bf, W_fp, n_fp):
    """Finite-width divided-channel Manning conveyance K_c(y)."""
    if y <= H_DRY:
        return 0.0
    if W_fp <= 0.0 or y <= y_bf:
        A = W * y
        P = W + 2.0 * y
        R = A / P
        return (1.0 / n_ch) * A * (R ** (2.0 / 3.0))
    # Divided compound channel (main channel + floodplain)
    A_ch = W * y
    P_ch = W + 2.0 * y_bf
    R_ch = A_ch / P_ch
    K_ch = (1.0 / n_ch) * A_ch * (R_ch ** (2.0 / 3.0))
    dy = y - y_bf
    A_fp = W_fp * dy
    P_fp = W_fp + 2.0 * dy
    R_fp = A_fp / P_fp
    K_fp = (1.0 / n_fp) * A_fp * (R_fp ** (2.0 / 3.0))
    return K_ch + K_fp


@njit
def normal_depth_solve(Q, W, n_ch, S0, y_bf=1e6, W_fp=0.0, n_fp=0.08):
    """Exact normal depth solving K_c(y) * sqrt(S0) = Q via bisection + Newton."""
    if Q <= 1e-9:
        return 0.0
    sqrtS = np.sqrt(max(S0, 1e-12))
    lo, hi = 0.0, 40.0
    while conveyance_K(hi, W, n_ch, y_bf, W_fp, n_fp) * sqrtS < Q:
        hi *= 2.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if conveyance_K(mid, W, n_ch, y_bf, W_fp, n_fp) * sqrtS < Q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit
def hll_flux_face(yL, qL, yR, qR, W, y_bf, W_fp):
    """
    HLL Riemann flux for 1D conservative Saint-Venant equations on reconstructed
    depths (yL, yR) and discharges (qL, qR) for a channel cross-section (W, y_bf, W_fp).
    Returns (F_A, F_Q).
    """
    if yL <= H_DRY and yR <= H_DRY:
        return 0.0, 0.0
    AL = area_from_y(yL, W, y_bf, W_fp)
    AR = area_from_y(yR, W, y_bf, W_fp)
    uL = qL / AL if yL > H_DRY else 0.0
    uR = qR / AR if yR > H_DRY else 0.0
    cL = wave_celerity(yL, W, y_bf, W_fp)
    cR = wave_celerity(yR, W, y_bf, W_fp)

    # Exact dry-bed rarefaction front speeds (Toro, 2001)
    if yL <= H_DRY:
        sL = uR - 2.0 * cR
        sR = uR + cR
    elif yR <= H_DRY:
        sL = uL - cL
        sR = uL + 2.0 * cL
    else:
        sL = min(uL - cL, uR - cR)
        sR = max(uL + cL, uR + cR)

    FL_A = qL if yL > H_DRY else 0.0
    FL_Q = (qL * uL + G_ACC * hydrostatic_I1(yL, W, y_bf, W_fp)) if yL > H_DRY else 0.0
    FR_A = qR if yR > H_DRY else 0.0
    FR_Q = (qR * uR + G_ACC * hydrostatic_I1(yR, W, y_bf, W_fp)) if yR > H_DRY else 0.0

    if sL >= 0.0:
        return FL_A, FL_Q
    if sR <= 0.0:
        return FR_A, FR_Q
    inv = 1.0 / max(sR - sL, 1e-12)
    FA = (sR * FL_A - sL * FR_A + sL * sR * (AR - AL)) * inv
    FQ = (sR * FL_Q - sL * FR_Q + sL * sR * (FR_A - FL_A)) * inv
    return FA, FQ


# =============================================================================
# 2. TRUE COUPLED MULTI-LOOP FULL 1D SAINT-VENANT (SWE) NETWORK SOLVER
# =============================================================================
@njit
def solve_coupled_corridor_swe(
    Q_in, dt,
    L1_arr, L2_arr, W1_arr, W2_arr, S1_arr, S2_arr, z_sill_arr, z2_m_arr,
    n1_flat, n1_off, n1_len,
    n2_flat, n2_off, n2_len,
    dx_target, enable_bif, dry_bed=True, backwater=True,
    y_bf=1e6, W_fp=0.0, n_fp=0.08,
    K_J_conf=0.0, xi_ent=0.0, use_total_head_ent=False,
    cfl_target=0.45,
):
    """
    Hydraulically coupled K-loop 1D Full Conservative Saint-Venant (SWE) network solver.
    Topology:
      J_0 -> [Loop 0: Mainstem 0 (nx1 cells) || Anabranch 0 (nx2 cells)] -> J_1 -> ... -> J_K (outlet)
    All loops share continuous descending bed elevation z_J[k] - z_J[k+1] = L1[k]*S1[k] = L2[k]*S2[k].
    """
    K = L1_arr.shape[0]
    nt = Q_in.shape[0]

    # Build continuous bed elevation at K+1 junction nodes (J_K at z=0)
    zJ = np.zeros(K + 1)
    for k in range(K - 1, -1, -1):
        zJ[k] = zJ[k + 1] + L1_arr[k] * S1_arr[k]

    # Junction geometric properties (use downstream loop width/n, or last loop at outlet)
    WJ = np.empty(K + 1)
    dxJ = np.empty(K + 1)
    nJ = np.empty(K + 1)
    SJ = np.empty(K + 1)
    for k in range(K):
        WJ[k] = W1_arr[k]
        dxJ[k] = L1_arr[k] / n1_len[k]
        nJ[k] = n1_flat[n1_off[k]]
        SJ[k] = S1_arr[k]
    WJ[K] = W1_arr[K - 1]
    dxJ[K] = L1_arr[K - 1] / n1_len[K - 1]
    nJ[K] = n1_flat[n1_off[K - 1] + n1_len[K - 1] - 1]
    SJ[K] = S1_arr[K - 1]

    # Total cells in mainstem branches and anabranch branches
    tot_m = 0
    tot_a = 0
    dx1_arr = np.empty(K)
    dx2_arr = np.empty(K)
    for k in range(K):
        tot_m += n1_len[k]
        tot_a += n2_len[k]
        dx1_arr[k] = L1_arr[k] / n1_len[k]
        dx2_arr[k] = L2_arr[k] / n2_len[k]

    # Cell bed elevations
    z1 = np.empty(tot_m)
    z2 = np.empty(tot_a)
    for k in range(K):
        o1 = n1_off[k]
        m1 = n1_len[k]
        d1 = dx1_arr[k]
        for i in range(m1):
            # Cell centers distributed linearly between zJ[k] and zJ[k+1]
            z1[o1 + i] = zJ[k] - (i + 0.5) * d1 * S1_arr[k]
        o2 = n2_off[k]
        m2 = n2_len[k]
        d2 = dx2_arr[k]
        z2_top = zJ[k] + z_sill_arr[k]
        z2_bot = zJ[k + 1] + z2_m_arr[k]
        for i in range(m2):
            frac = (i + 0.5) / m2
            z2[o2 + i] = z2_top * (1.0 - frac) + z2_bot * frac

    # Initial steady baseflow state
    q0 = max(Q_in[0], 0.0)
    AJ = np.zeros(K + 1)
    yJ = np.zeros(K + 1)
    QJ = np.zeros(K + 1)
    A1 = np.zeros(tot_m)
    y1 = np.zeros(tot_m)
    Q1 = np.zeros(tot_m)
    A2 = np.zeros(tot_a)
    y2 = np.zeros(tot_a)
    Q2 = np.zeros(tot_a)

    for k in range(K + 1):
        yk = normal_depth_solve(q0, WJ[k], nJ[k], SJ[k], y_bf, W_fp, n_fp)
        yJ[k] = yk
        AJ[k] = area_from_y(yk, WJ[k], y_bf, W_fp)
        QJ[k] = q0

    for k in range(K):
        o1 = n1_off[k]
        m1 = n1_len[k]
        for i in range(m1):
            yi = normal_depth_solve(q0, W1_arr[k], n1_flat[o1 + i], S1_arr[k], y_bf, W_fp, n_fp)
            y1[o1 + i] = yi
            A1[o1 + i] = area_from_y(yi, W1_arr[k], y_bf, W_fp)
            Q1[o1 + i] = q0
        o2 = n2_off[k]
        m2 = n2_len[k]
        for i in range(m2):
            if enable_bif and (not dry_bed) and q0 > 0.0:
                yi = normal_depth_solve(max(q0 * 0.15, 20.0), W2_arr[k], n2_flat[o2 + i], S2_arr[k], 1e6, 0.0, n_fp)
                y2[o2 + i] = yi
                A2[o2 + i] = W2_arr[k] * yi
                Q2[o2 + i] = max(q0 * 0.15, 20.0)
            elif enable_bif and backwater:
                yp = max(0.0, (zJ[k + 1] + yJ[k + 1]) - z2[o2 + i])
                y2[o2 + i] = yp
                A2[o2 + i] = W2_arr[k] * yp
                Q2[o2 + i] = 0.0
            else:
                y2[o2 + i] = 0.0
                A2[o2 + i] = 0.0
                Q2[o2 + i] = 0.0

    # Initial total storage
    s_init = 0.0
    for k in range(K + 1):
        s_init += AJ[k] * dxJ[k]
    for k in range(K):
        o1 = n1_off[k]
        for i in range(n1_len[k]):
            s_init += A1[o1 + i] * dx1_arr[k]
        if enable_bif:
            o2 = n2_off[k]
            for i in range(n2_len[k]):
                s_init += A2[o2 + i] * dx2_arr[k]

    # Scratch arrays for flux accumulation
    dA_J = np.zeros(K + 1)
    dQ_J = np.zeros(K + 1)
    dA_1 = np.zeros(tot_m)
    dQ_1 = np.zeros(tot_m)
    dA_2 = np.zeros(tot_a)
    dQ_2 = np.zeros(tot_a)

    Q_out = np.zeros(nt)
    min_q2_rev = 1e9
    max_y1 = 0.0
    max_Fr1 = 0.0
    max_Fr2 = 0.0
    max_Fr_rev = 0.0
    max_u2 = 0.0
    peak_alpha_in = 0.0
    q_in_peak_seen = -1.0

    # Determine adaptive safe substepping inside each output interval dt
    for it in range(nt):
        qi_in = Q_in[it]
        t_rem = dt
        q_out_acc = 0.0

        while t_rem > 1e-9:
            # Compute global stable dt_sub from max wave speed
            max_rate = 1e-6
            for k in range(K + 1):
                if yJ[k] > H_DRY:
                    u = abs(QJ[k] / AJ[k])
                    c = wave_celerity(yJ[k], WJ[k], y_bf, W_fp)
                    r = (u + c) / dxJ[k]
                    if r > max_rate:
                        max_rate = r
            for k in range(K):
                o1 = n1_off[k]
                d1 = dx1_arr[k]
                W1 = W1_arr[k]
                for i in range(n1_len[k]):
                    yi = y1[o1 + i]
                    if yi > H_DRY:
                        u = abs(Q1[o1 + i] / A1[o1 + i])
                        c = wave_celerity(yi, W1, y_bf, W_fp)
                        r = (u + c) / d1
                        if r > max_rate:
                            max_rate = r
                if enable_bif:
                    o2 = n2_off[k]
                    d2 = dx2_arr[k]
                    W2 = W2_arr[k]
                    for i in range(n2_len[k]):
                        yi = y2[o2 + i]
                        if yi > H_DRY:
                            u = abs(Q2[o2 + i] / A2[o2 + i])
                            c = np.sqrt(G_ACC * yi)
                            r = (u + c) / d2
                            if r > max_rate:
                                max_rate = r

            dts = min(t_rem, cfl_target / max_rate)
            # Cap dts at 20 s for smooth temporal resolution
            if dts > 20.0:
                dts = 20.0
            t_rem -= dts

            # Reset increments
            dA_J[:] = 0.0
            dQ_J[:] = 0.0
            dA_1[:] = 0.0
            dQ_1[:] = 0.0
            if enable_bif:
                dA_2[:] = 0.0
                dQ_2[:] = 0.0

            # Upstream inflow boundary into J_0
            dA_J[0] += qi_in / dxJ[0]
            if yJ[0] > H_DRY:
                u0 = qi_in / AJ[0]
                dQ_J[0] += (qi_in * u0 + G_ACC * hydrostatic_I1(yJ[0], WJ[0], y_bf, W_fp)) / dxJ[0]

            # Downstream normal-depth rating outflow from J_K
            q_dn = conveyance_K(yJ[K], WJ[K], nJ[K], y_bf, W_fp, n_fp) * np.sqrt(SJ[K])
            dA_J[K] -= q_dn / dxJ[K]
            if yJ[K] > H_DRY:
                uK = q_dn / AJ[K]
                dQ_J[K] -= (q_dn * uK + G_ACC * hydrostatic_I1(yJ[K], WJ[K], y_bf, W_fp)) / dxJ[K]
            q_out_acc += q_dn * dts

            # Process each loop k = 0 .. K-1
            for k in range(K):
                W1 = W1_arr[k]
                W2 = W2_arr[k]
                d1 = dx1_arr[k]
                d2 = dx2_arr[k]
                o1 = n1_off[k]
                m1 = n1_len[k]
                o2 = n2_off[k]
                m2 = n2_len[k]

                # --- MAINSTEM FACES ---
                # Face (J_k -> mainstem cell 0)
                zstar = max(zJ[k], z1[o1])
                yLs = max(0.0, zJ[k] + yJ[k] - zstar)
                yRs = max(0.0, z1[o1] + y1[o1] - zstar)
                qLs = QJ[k] * (area_from_y(yLs, W1, y_bf, W_fp) / AJ[k]) if yJ[k] > H_DRY else 0.0
                qRs = Q1[o1] * (area_from_y(yRs, W1, y_bf, W_fp) / A1[o1]) if y1[o1] > H_DRY else 0.0
                FA, FQ = hll_flux_face(yLs, qLs, yRs, qRs, W1, y_bf, W_fp)
                # Well-balanced bed-source splitting (Audusse 2004)
                dA_J[k] -= FA / dxJ[k]
                dQ_J[k] -= (FQ + G_ACC * (hydrostatic_I1(yJ[k], W1, y_bf, W_fp) - hydrostatic_I1(yLs, W1, y_bf, W_fp))) / dxJ[k]
                dA_1[o1] += FA / d1
                dQ_1[o1] += (FQ + G_ACC * (hydrostatic_I1(y1[o1], W1, y_bf, W_fp) - hydrostatic_I1(yRs, W1, y_bf, W_fp))) / d1

                # Interior mainstem faces (i-1 -> i)
                for i in range(1, m1):
                    idxL = o1 + i - 1
                    idxR = o1 + i
                    zstar = max(z1[idxL], z1[idxR])
                    yLs = max(0.0, z1[idxL] + y1[idxL] - zstar)
                    yRs = max(0.0, z1[idxR] + y1[idxR] - zstar)
                    qLs = Q1[idxL] * (area_from_y(yLs, W1, y_bf, W_fp) / A1[idxL]) if y1[idxL] > H_DRY else 0.0
                    qRs = Q1[idxR] * (area_from_y(yRs, W1, y_bf, W_fp) / A1[idxR]) if y1[idxR] > H_DRY else 0.0
                    FA, FQ = hll_flux_face(yLs, qLs, yRs, qRs, W1, y_bf, W_fp)
                    dA_1[idxL] -= FA / d1
                    dQ_1[idxL] -= (FQ + G_ACC * (hydrostatic_I1(y1[idxL], W1, y_bf, W_fp) - hydrostatic_I1(yLs, W1, y_bf, W_fp))) / d1
                    dA_1[idxR] += FA / d1
                    dQ_1[idxR] += (FQ + G_ACC * (hydrostatic_I1(y1[idxR], W1, y_bf, W_fp) - hydrostatic_I1(yRs, W1, y_bf, W_fp))) / d1

                # Face (mainstem last cell -> J_{k+1})
                idxL = o1 + m1 - 1
                zstar = max(z1[idxL], zJ[k + 1])
                yLs = max(0.0, z1[idxL] + y1[idxL] - zstar)
                yRs = max(0.0, zJ[k + 1] + yJ[k + 1] - zstar)
                qLs = Q1[idxL] * (area_from_y(yLs, W1, y_bf, W_fp) / A1[idxL]) if y1[idxL] > H_DRY else 0.0
                qRs = QJ[k + 1] * (area_from_y(yRs, W1, y_bf, W_fp) / AJ[k + 1]) if yJ[k + 1] > H_DRY else 0.0
                FA, FQ = hll_flux_face(yLs, qLs, yRs, qRs, W1, y_bf, W_fp)
                dA_1[idxL] -= FA / d1
                dQ_1[idxL] -= (FQ + G_ACC * (hydrostatic_I1(y1[idxL], W1, y_bf, W_fp) - hydrostatic_I1(yLs, W1, y_bf, W_fp))) / d1
                dA_J[k + 1] += FA / dxJ[k + 1]
                dQ_J[k + 1] += (FQ + G_ACC * (hydrostatic_I1(yJ[k + 1], W1, y_bf, W_fp) - hydrostatic_I1(yRs, W1, y_bf, W_fp))) / dxJ[k + 1]

                # --- ANABRANCH FACES (in-bank confined rectangular secondary channel) ---
                if enable_bif:
                    # Entrance face (J_k -> anabranch cell 0) across sill z_ent = zJ[k] + z_sill
                    z_ent = max(zJ[k] + z_sill_arr[k], z2[o2])
                    eta_J_ent = zJ[k] + yJ[k]
                    if use_total_head_ent and yJ[k] > H_DRY:
                        uJ_k = QJ[k] / AJ[k]
                        eta_J_ent += 0.5 * uJ_k * uJ_k / G_ACC
                    # Apply exact local entrance head loss dh_ent = xi_ent * u2^2 / (2g) if enabled
                    if xi_ent > 0.0 and y2[o2] > H_DRY and Q2[o2] > 0.0:
                        u2_0 = Q2[o2] / A2[o2]
                        eta_J_ent -= 0.5 * xi_ent * u2_0 * u2_0 / G_ACC
                    yLs = max(0.0, eta_J_ent - z_ent)
                    yRs = max(0.0, z2[o2] + y2[o2] - z_ent)
                    # Lateral entry from J_k has zero normal approach momentum (pure hydrostatic/head drive)
                    qLs = 0.0
                    qRs = Q2[o2] * (yRs / y2[o2]) if y2[o2] > H_DRY else 0.0
                    FA_ent, FQ_ent = hll_flux_face(yLs, qLs, yRs, qRs, W2, 1e6, 0.0)
                    # Guard mass positivity of J_k
                    if FA_ent > 0.0 and FA_ent * dts > 0.4 * AJ[k] * dxJ[k]:
                        FA_ent = 0.4 * AJ[k] * dxJ[k] / dts
                    dA_J[k] -= FA_ent / dxJ[k]
                    dA_2[o2] += FA_ent / d2
                    dQ_2[o2] += (FQ_ent + G_ACC * (0.5 * W2 * y2[o2] * y2[o2] - 0.5 * W2 * yRs * yRs)) / d2

                    if k == 0 and qi_in > q_in_peak_seen:
                        q_in_peak_seen = qi_in
                        peak_alpha_in = FA_ent / max(qi_in, 1e-9)

                    # Interior anabranch faces
                    for i in range(1, m2):
                        idxL = o2 + i - 1
                        idxR = o2 + i
                        zstar = max(z2[idxL], z2[idxR])
                        yLs = max(0.0, z2[idxL] + y2[idxL] - zstar)
                        yRs = max(0.0, z2[idxR] + y2[idxR] - zstar)
                        qLs = Q2[idxL] * (yLs / y2[idxL]) if y2[idxL] > H_DRY else 0.0
                        qRs = Q2[idxR] * (yRs / y2[idxR]) if y2[idxR] > H_DRY else 0.0
                        FA, FQ = hll_flux_face(yLs, qLs, yRs, qRs, W2, 1e6, 0.0)
                        dA_2[idxL] -= FA / d2
                        dQ_2[idxL] -= (FQ + G_ACC * (0.5 * W2 * y2[idxL] * y2[idxL] - 0.5 * W2 * yLs * yLs)) / d2
                        dA_2[idxR] += FA / d2
                        dQ_2[idxR] += (FQ + G_ACC * (0.5 * W2 * y2[idxR] * y2[idxR] - 0.5 * W2 * yRs * yRs)) / d2

                    # Confluence mouth face (anabranch last cell -> J_{k+1})
                    idxL = o2 + m2 - 1
                    z_m = max(z2[idxL], zJ[k + 1] + z2_m_arr[k])
                    if backwater:
                        yLs = max(0.0, z2[idxL] + y2[idxL] - z_m)
                        yRs = max(0.0, zJ[k + 1] + yJ[k + 1] - z_m)
                        qLs = Q2[idxL] * (yLs / y2[idxL]) if y2[idxL] > H_DRY else 0.0
                        qRs = 0.0  # Lateral junction cell
                        FA_m, FQ_m = hll_flux_face(yLs, qLs, yRs, qRs, W2, 1e6, 0.0)
                        # Guard mass positivity
                        if FA_m < 0.0 and (-FA_m) * dts > 0.4 * AJ[k + 1] * dxJ[k + 1]:
                            FA_m = -0.4 * AJ[k + 1] * dxJ[k + 1] / dts
                        dA_2[idxL] -= FA_m / d2
                        dQ_2[idxL] -= (FQ_m + G_ACC * (0.5 * W2 * y2[idxL] * y2[idxL] - 0.5 * W2 * yLs * yLs)) / d2
                        dA_J[k + 1] += FA_m / dxJ[k + 1]
                        if FA_m < min_q2_rev:
                            min_q2_rev = FA_m
                        if FA_m < 0.0 and yRs > H_DRY:
                            u_rev = abs(FA_m) / (W2 * yRs)
                            fr_rev = u_rev / np.sqrt(G_ACC * yRs)
                            if fr_rev > max_Fr_rev:
                                max_Fr_rev = fr_rev
                    else:
                        # One-way free-draining normal-depth confluence (process isolation only)
                        q2_free = conveyance_K(y2[idxL], W2, n2_flat[idxL], 1e6, 0.0, n_fp) * np.sqrt(S2_arr[k])
                        if q2_free * dts > 0.5 * A2[idxL] * d2:
                            q2_free = 0.5 * A2[idxL] * d2 / dts
                        uL = q2_free / A2[idxL] if y2[idxL] > H_DRY else 0.0
                        dA_2[idxL] -= q2_free / d2
                        dQ_2[idxL] -= (q2_free * uL + G_ACC * 0.5 * W2 * y2[idxL] * y2[idxL]) / d2
                        dA_J[k + 1] += q2_free / dxJ[k + 1]

            # --- UPDATE CONSERVATIVE STATES + SEMI-IMPLICIT MANNING & LOCAL JUNCTION LOSS ---
            for k in range(K + 1):
                An = max(0.0, AJ[k] + dts * dA_J[k])
                yn = y_from_area(An, WJ[k], y_bf, W_fp)
                AJ[k] = An
                yJ[k] = yn
                if yn <= H_DRY:
                    QJ[k] = 0.0
                else:
                    Qs = QJ[k] + dts * dQ_J[k]
                    Kc = conveyance_K(yn, WJ[k], nJ[k], y_bf, W_fp, n_fp)
                    fric = G_ACC * An * dts * abs(Qs) / max(Kc * Kc, 1e-12)
                    # Optional local confluence form head loss K_J * u^2 / (2g) at confluence junctions k >= 1
                    jloss = 0.0
                    if enable_bif and K_J_conf > 0.0 and k >= 1:
                        jloss = 0.5 * K_J_conf * dts * abs(Qs) / max(An * dxJ[k], 1e-12)
                    QJ[k] = Qs / (1.0 + fric + jloss)

            for k in range(K):
                W1 = W1_arr[k]
                o1 = n1_off[k]
                for i in range(n1_len[k]):
                    idx = o1 + i
                    An = max(0.0, A1[idx] + dts * dA_1[idx])
                    yn = y_from_area(An, W1, y_bf, W_fp)
                    A1[idx] = An
                    y1[idx] = yn
                    if yn <= H_DRY:
                        Q1[idx] = 0.0
                    else:
                        Qs = Q1[idx] + dts * dQ_1[idx]
                        Kc = conveyance_K(yn, W1, n1_flat[idx], y_bf, W_fp, n_fp)
                        fric = G_ACC * An * dts * abs(Qs) / max(Kc * Kc, 1e-12)
                        Q1[idx] = Qs / (1.0 + fric)
                        if yn > max_y1:
                            max_y1 = yn
                        c1 = wave_celerity(yn, W1, y_bf, W_fp)
                        fr1 = abs(Q1[idx] / An) / max(c1, 1e-9)
                        if fr1 > max_Fr1:
                            max_Fr1 = fr1

                if enable_bif:
                    W2 = W2_arr[k]
                    o2 = n2_off[k]
                    m2 = n2_len[k]
                    d2 = dx2_arr[k]
                    for i in range(m2):
                        idx = o2 + i
                        An = max(0.0, A2[idx] + dts * dA_2[idx])
                        yn = An / W2
                        A2[idx] = An
                        y2[idx] = yn
                        if yn <= H_DRY:
                            Q2[idx] = 0.0
                        else:
                            Qs = Q2[idx] + dts * dQ_2[idx]
                            Kc = conveyance_K(yn, W2, n2_flat[idx], 1e6, 0.0, n_fp)
                            fric = G_ACC * An * dts * abs(Qs) / max(Kc * Kc, 1e-12)
                            # Apply local entrance/mouth form loss at first/last anabranch cell
                            jloss = 0.0
                            if i == 0 and xi_ent > 0.0:
                                jloss += 0.5 * xi_ent * dts * abs(Qs) / max(An * d2, 1e-12)
                            if i == m2 - 1 and K_J_conf > 0.0:
                                jloss += 0.5 * K_J_conf * dts * abs(Qs) / max(An * d2, 1e-12)
                            Q2[idx] = Qs / (1.0 + fric + jloss)
                            u2 = abs(Q2[idx] / An)
                            if u2 > max_u2:
                                max_u2 = u2
                            if yn > 0.05:  # bulk wetting-body Froude number
                                fr2 = u2 / np.sqrt(G_ACC * yn)
                                if fr2 > max_Fr2:
                                    max_Fr2 = fr2

        Q_out[it] = q_out_acc / dt

    # Final storage
    s_end = 0.0
    for k in range(K + 1):
        s_end += AJ[k] * dxJ[k]
    for k in range(K):
        o1 = n1_off[k]
        for i in range(n1_len[k]):
            s_end += A1[o1 + i] * dx1_arr[k]
        if enable_bif:
            o2 = n2_off[k]
            for i in range(n2_len[k]):
                s_end += A2[o2 + i] * dx2_arr[k]

    return (
        Q_out, (s_end - s_init), peak_alpha_in, min_q2_rev, max_y1,
        max_Fr1, max_Fr2, max_Fr_rev, max_u2
    )


# =============================================================================
# 3. PARALLEL COUPLED BATES (2010) / DE ALMEIDA (2012) LOCAL-INERTIAL SOLVER
#    (on the same coupled network with free-overfall lip at perched mouths)
# =============================================================================
@njit
def solve_coupled_corridor_lina(
    Q_in, dt,
    L1_arr, L2_arr, W1_arr, W2_arr, S1_arr, S2_arr, z_sill_arr, z2_m_arr,
    n1_flat, n1_off, n1_len,
    n2_flat, n2_off, n2_len,
    enable_bif, dry_bed=True, backwater=True,
    y_bf=1e6, W_fp=0.0, n_fp=0.08, n_sub=60,
):
    """Coupled K-loop 1D Local-Inertial (Bates et al., 2010) solver on identical grid."""
    K = L1_arr.shape[0]
    nt = Q_in.shape[0]
    zJ = np.zeros(K + 1)
    for k in range(K - 1, -1, -1):
        zJ[k] = zJ[k + 1] + L1_arr[k] * S1_arr[k]

    WJ = np.empty(K + 1)
    dxJ = np.empty(K + 1)
    nJ = np.empty(K + 1)
    SJ = np.empty(K + 1)
    for k in range(K):
        WJ[k] = W1_arr[k]
        dxJ[k] = L1_arr[k] / n1_len[k]
        nJ[k] = n1_flat[n1_off[k]]
        SJ[k] = S1_arr[k]
    WJ[K] = W1_arr[K - 1]
    dxJ[K] = L1_arr[K - 1] / n1_len[K - 1]
    nJ[K] = n1_flat[n1_off[K - 1] + n1_len[K - 1] - 1]
    SJ[K] = S1_arr[K - 1]

    tot_m = 0
    tot_a = 0
    dx1_arr = np.empty(K)
    dx2_arr = np.empty(K)
    for k in range(K):
        tot_m += n1_len[k]
        tot_a += n2_len[k]
        dx1_arr[k] = L1_arr[k] / n1_len[k]
        dx2_arr[k] = L2_arr[k] / n2_len[k]

    z1 = np.empty(tot_m)
    z2 = np.empty(tot_a)
    for k in range(K):
        o1, m1, d1 = n1_off[k], n1_len[k], dx1_arr[k]
        for i in range(m1):
            z1[o1 + i] = zJ[k] - (i + 0.5) * d1 * S1_arr[k]
        o2, m2 = n2_off[k], n2_len[k]
        z2_top = zJ[k] + z_sill_arr[k]
        z2_bot = zJ[k + 1] + z2_m_arr[k]
        for i in range(m2):
            frac = (i + 0.5) / m2
            z2[o2 + i] = z2_top * (1.0 - frac) + z2_bot * frac

    q0 = max(Q_in[0], 0.0)
    VJ = np.zeros(K + 1)
    yJ = np.zeros(K + 1)
    V1 = np.zeros(tot_m)
    y1 = np.zeros(tot_m)
    V2 = np.zeros(tot_a)
    y2 = np.zeros(tot_a)
    # Face fluxes: (m1+1) per loop for mainstem, (m2+1) per loop for anabranch
    f1_off = np.zeros(K, dtype=np.int64)
    f2_off = np.zeros(K, dtype=np.int64)
    tf1 = 0
    tf2 = 0
    for k in range(K):
        f1_off[k] = tf1
        tf1 += n1_len[k] + 1
        f2_off[k] = tf2
        tf2 += n2_len[k] + 1
    Q1_f = np.full(tf1, q0)
    Q2_f = np.zeros(tf2)

    for k in range(K + 1):
        yk = normal_depth_solve(q0, WJ[k], nJ[k], SJ[k], y_bf, W_fp, n_fp)
        yJ[k] = yk
        VJ[k] = area_from_y(yk, WJ[k], y_bf, W_fp) * dxJ[k]
    for k in range(K):
        o1 = n1_off[k]
        for i in range(n1_len[k]):
            yi = normal_depth_solve(q0, W1_arr[k], n1_flat[o1 + i], S1_arr[k], y_bf, W_fp, n_fp)
            y1[o1 + i] = yi
            V1[o1 + i] = area_from_y(yi, W1_arr[k], y_bf, W_fp) * dx1_arr[k]
        o2 = n2_off[k]
        for i in range(n2_len[k]):
            if enable_bif and backwater:
                yp = max(0.0, (zJ[k + 1] + yJ[k + 1]) - z2[o2 + i])
                y2[o2 + i] = yp
                V2[o2 + i] = W2_arr[k] * yp * dx2_arr[k]

    s_init = np.sum(VJ) + np.sum(V1) + (np.sum(V2) if enable_bif else 0.0)
    dts = dt / n_sub
    Q_out = np.zeros(nt)
    min_q2 = 1e9

    for it in range(nt):
        qi = Q_in[it]
        q_acc = 0.0
        for _ in range(n_sub):
            for k in range(K):
                W1, W2 = W1_arr[k], W2_arr[k]
                d1, d2 = dx1_arr[k], dx2_arr[k]
                o1, m1, fo1 = n1_off[k], n1_len[k], f1_off[k]
                o2, m2, fo2 = n2_off[k], n2_len[k], f2_off[k]

                # Mainstem faces (J_k -> 0, interior, last -> J_{k+1})
                for j in range(m1 + 1):
                    if j == 0:
                        zl, yl, nl = zJ[k], yJ[k], nJ[k]
                        zr, yr, nr = z1[o1], y1[o1], n1_flat[o1]
                    elif j == m1:
                        zl, yl, nl = z1[o1 + m1 - 1], y1[o1 + m1 - 1], n1_flat[o1 + m1 - 1]
                        zr, yr, nr = zJ[k + 1], yJ[k + 1], nJ[k + 1]
                    else:
                        zl, yl, nl = z1[o1 + j - 1], y1[o1 + j - 1], n1_flat[o1 + j - 1]
                        zr, yr, nr = z1[o1 + j], y1[o1 + j], n1_flat[o1 + j]
                    hl, hr = zl + yl, zr + yr
                    hf = max(hl, hr) - max(zl, zr)
                    if hf <= 1e-4:
                        Q1_f[fo1 + j] = 0.0
                    else:
                        Af = area_from_y(hf, W1, y_bf, W_fp)
                        Kf = conveyance_K(hf, W1, 0.5 * (nl + nr), y_bf, W_fp, n_fp)
                        qprev = Q1_f[fo1 + j]
                        Q1_f[fo1 + j] = (qprev - G_ACC * Af * dts * (hr - hl) / d1) / (
                            1.0 + G_ACC * Af * dts * abs(qprev) / max(Kf * Kf, 1e-12)
                        )

                if enable_bif:
                    for j in range(m2 + 1):
                        if j == 0:
                            z_ent = max(zJ[k] + z_sill_arr[k], z2[o2])
                            hl = max(zJ[k] + yJ[k], z_ent)
                            hr = max(z2[o2] + y2[o2], z_ent)
                            hf = max(hl, hr) - z_ent
                            nf = n2_flat[o2]
                        elif j == m2:
                            z_m = max(z2[o2 + m2 - 1], zJ[k + 1] + z2_m_arr[k])
                            hl = max(z2[o2 + m2 - 1] + y2[o2 + m2 - 1], z_m)
                            # Free-overfall lip cap hr >= z_m
                            hr = max(zJ[k + 1] + yJ[k + 1], z_m)
                            hf = max(hl, hr) - z_m
                            nf = n2_flat[o2 + m2 - 1]
                        else:
                            zl, yl = z2[o2 + j - 1], y2[o2 + j - 1]
                            zr, yr = z2[o2 + j], y2[o2 + j]
                            hl, hr = zl + yl, zr + yr
                            hf = max(hl, hr) - max(zl, zr)
                            nf = 0.5 * (n2_flat[o2 + j - 1] + n2_flat[o2 + j])
                        if hf <= 1e-4:
                            Q2_f[fo2 + j] = 0.0
                        else:
                            Af = W2 * hf
                            Kf = conveyance_K(hf, W2, nf, 1e6, 0.0, n_fp)
                            qprev = Q2_f[fo2 + j]
                            Q2_f[fo2 + j] = (qprev - G_ACC * Af * dts * (hr - hl) / d2) / (
                                1.0 + G_ACC * Af * dts * abs(qprev) / max(Kf * Kf, 1e-12)
                            )
                            # Critical velocity cap (Sridharan, Bates et al. 2021)
                            qcap = Af * np.sqrt(G_ACC * hf)
                            if Q2_f[fo2 + j] > qcap:
                                Q2_f[fo2 + j] = qcap
                            elif Q2_f[fo2 + j] < -qcap:
                                Q2_f[fo2 + j] = -qcap
                    if Q2_f[fo2 + m2] < min_q2:
                        min_q2 = Q2_f[fo2 + m2]

            # Update cell volumes
            for k in range(K):
                o1, m1, fo1 = n1_off[k], n1_len[k], f1_off[k]
                for i in range(m1):
                    V1[o1 + i] = max(0.0, V1[o1 + i] + dts * (Q1_f[fo1 + i] - Q1_f[fo1 + i + 1]))
                    y1[o1 + i] = y_from_area(V1[o1 + i] / dx1_arr[k], W1_arr[k], y_bf, W_fp)
                if enable_bif:
                    o2, m2, fo2 = n2_off[k], n2_len[k], f2_off[k]
                    for i in range(m2):
                        V2[o2 + i] = max(0.0, V2[o2 + i] + dts * (Q2_f[fo2 + i] - Q2_f[fo2 + i + 1]))
                        y2[o2 + i] = V2[o2 + i] / (W2_arr[k] * dx2_arr[k])

            q_dn = conveyance_K(yJ[K], WJ[K], nJ[K], y_bf, W_fp, n_fp) * np.sqrt(SJ[K])
            for k in range(K + 1):
                qin_k = qi if k == 0 else (Q1_f[f1_off[k - 1] + n1_len[k - 1]] + (Q2_f[f2_off[k - 1] + n2_len[k - 1]] if enable_bif else 0.0))
                qout_k = q_dn if k == K else (Q1_f[f1_off[k]] + (Q2_f[f2_off[k]] if enable_bif else 0.0))
                VJ[k] = max(0.0, VJ[k] + dts * (qin_k - qout_k))
                yJ[k] = y_from_area(VJ[k] / dxJ[k], WJ[k], y_bf, W_fp)
            q_acc += q_dn

        Q_out[it] = q_acc / n_sub

    s_end = np.sum(VJ) + np.sum(V1) + (np.sum(V2) if enable_bif else 0.0)
    return Q_out, (s_end - s_init), min_q2


# =============================================================================
# 4. HELPER PACKER + LAKE-AT-REST C-PROPERTY BENCHMARK
# =============================================================================
def pack_loop_specs(loop_specs):
    K = len(loop_specs)
    L1 = np.array([s[0] for s in loop_specs], dtype=np.float64)
    L2 = np.array([s[1] for s in loop_specs], dtype=np.float64)
    W1 = np.array([s[2] for s in loop_specs], dtype=np.float64)
    W2 = np.array([s[3] for s in loop_specs], dtype=np.float64)
    S1 = np.array([s[6] for s in loop_specs], dtype=np.float64)
    S2 = np.array([s[7] for s in loop_specs], dtype=np.float64)
    zs = np.array([s[8] for s in loop_specs], dtype=np.float64)
    zm = np.array([s[9] for s in loop_specs], dtype=np.float64)

    n1_len = np.array([len(s[4]) for s in loop_specs], dtype=np.int64)
    n2_len = np.array([len(s[5]) for s in loop_specs], dtype=np.int64)
    n1_off = np.zeros(K, dtype=np.int64)
    n2_off = np.zeros(K, dtype=np.int64)
    for k in range(1, K):
        n1_off[k] = n1_off[k - 1] + n1_len[k - 1]
        n2_off[k] = n2_off[k - 1] + n2_len[k - 1]
    n1_flat = np.concatenate([np.asarray(s[4], dtype=np.float64) for s in loop_specs])
    n2_flat = np.concatenate([np.asarray(s[5], dtype=np.float64) for s in loop_specs])
    return L1, L2, W1, W2, S1, S2, zs, zm, n1_flat, n1_off, n1_len, n2_flat, n2_off, n2_len


def test_c_property():
    """Verify lake-at-rest C-property over a perched sill and stepped bed."""
    # Closed basin with constant free surface eta0 = 12.0 m over bed z in [0, 10.5] m with 2.2 m perched anabranch
    eta0 = 12.0
    W1, W2 = 120.0, 75.0
    dx1, dx2 = 250.0, 250.0
    m1, m2 = 100, 240
    zJ0, zJ1 = 7.5, 0.0
    z1 = np.array([zJ0 - (i + 0.5) * dx1 * 3e-4 for i in range(m1)])
    z2 = np.array([(zJ0 + 2.2) * (1.0 - (i + 0.5) / m2) + (zJ1 + 2.2) * ((i + 0.5) / m2) for i in range(m2)])
    y1 = np.maximum(0.0, eta0 - z1)
    y2 = np.maximum(0.0, eta0 - z2)
    yJ0, yJ1 = eta0 - zJ0, eta0 - zJ1
    Q1 = np.zeros(m1)
    Q2 = np.zeros(m2)
    # Check max residual across all interior and perched interfaces in 1 step
    max_res = 0.0
    for i in range(1, m1):
        zs = max(z1[i - 1], z1[i])
        yLs = max(0.0, z1[i - 1] + y1[i - 1] - zs)
        yRs = max(0.0, z1[i] + y1[i] - zs)
        FA, FQ = hll_flux_face(yLs, 0.0, yRs, 0.0, W1, 1e6, 0.0)
        resL = abs(FQ + G_ACC * (hydrostatic_I1(y1[i - 1], W1, 1e6, 0.0) - hydrostatic_I1(yLs, W1, 1e6, 0.0)) - G_ACC * hydrostatic_I1(y1[i - 1], W1, 1e6, 0.0))
        max_res = max(max_res, abs(FA), resL)
    # Perched sill face
    z_ent = max(zJ0 + 2.2, z2[0])
    yLs = max(0.0, zJ0 + yJ0 - z_ent)
    yRs = max(0.0, z2[0] + y2[0] - z_ent)
    FA, FQ = hll_flux_face(yLs, 0.0, yRs, 0.0, W2, 1e6, 0.0)
    res_ent = abs(FQ - G_ACC * hydrostatic_I1(yRs, W2, 1e6, 0.0))
    max_res = max(max_res, abs(FA), res_ent)
    return float(max_res)


# =============================================================================
# 5. Reduced-order path-mixture and M1 confluence backwater closure
# =============================================================================
def exact_Bc(alpha):
    """Exact bimodality threshold B_c(alpha) for (1-alpha)*N(0,1) + alpha*N(B,1)."""
    if alpha <= 0.0 or alpha >= 1.0:
        return np.inf
    a = min(alpha, 1.0 - alpha)
    lo, hi = 2.0, 6.5
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        xs = np.linspace(0.0, mid, 1200)
        f = (1.0 - a) * np.exp(-0.5 * (xs ** 2)) + a * np.exp(-0.5 * ((xs - mid) ** 2))
        if np.any((f[1:-1] < f[:-2]) & (f[1:-1] < f[2:])):
            hi = mid
        else:
            lo = mid
    return float(hi)


def finite_width_split_eq(Q_tot, W1, n1, S1, W2, n2, S2, z_sill):
    """Equal water-surface elevation bifurcation split with exact finite-width Manning conveyance."""
    sqrtS1 = np.sqrt(S1)
    sqrtS2 = np.sqrt(S2)
    Q_crit = conveyance_K(z_sill, W1, n1, 1e6, 0.0, 0.08) * sqrtS1
    if Q_tot <= Q_crit:
        y1 = normal_depth_solve(Q_tot, W1, n1, S1)
        return Q_tot, 0.0, y1, Q_crit
    lo, hi = z_sill, 40.0
    while (conveyance_K(hi, W1, n1, 1e6, 0.0, 0.08) * sqrtS1 +
           conveyance_K(hi - z_sill, W2, n2, 1e6, 0.0, 0.08) * sqrtS2) < Q_tot:
        hi *= 2.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        q1m = conveyance_K(mid, W1, n1, 1e6, 0.0, 0.08) * sqrtS1
        q2m = conveyance_K(mid - z_sill, W2, n2, 1e6, 0.0, 0.08) * sqrtS2
        if q1m + q2m < Q_tot:
            lo = mid
        else:
            hi = mid
    y1 = 0.5 * (lo + hi)
    Q1 = conveyance_K(y1, W1, n1, 1e6, 0.0, 0.08) * sqrtS1
    return float(Q1), float(max(0.0, Q_tot - Q1)), float(y1), float(Q_crit)


def predict_loop_params(Qp_in, sigma_in_hr, Q_base, L1, L2, W1, W2, n1_eff, n2_eff, S1, S2, z_sill, z2_mouth,
                        enable_backwater=True):
    """
    Reduced-order analytical parameters for one bifurcation-confluence loop:
      - Finite-width Manning conveyance K(y) = (1/n) A R^(2/3)
      - Exact Gaussian excess-discharge-weighted mean Q_eff = Q_base + (Qp_in - Q_base)/sqrt(2)
      - Smooth asymptotic dry-to-wet celerity interpolation c2_eff
      - M1 backwater wedge normalization: alpha_eff = alpha + alpha_bw
      - Decoupled confluence backwater activation: allows backwater whenever y1 > z2_mouth even if alpha == 0
    """
    Q_eff = Q_base + (Qp_in - Q_base) / np.sqrt(2.0)
    q1, q2, y1, _ = finite_width_split_eq(Q_eff, W1, n1_eff, S1, W2, n2_eff, S2, z_sill)
    a_bif = q2 / max(Q_eff, 1e-9)

    # Mainstem kinematic celerity (exact dQ/dA numerically for finite-width channel)
    eps = 1e-4
    dQdy1 = (conveyance_K(y1 + eps, W1, n1_eff, 1e6, 0.0, 0.08) - conveyance_K(max(y1 - eps, H_DRY), W1, n1_eff, 1e6, 0.0, 0.08)) * np.sqrt(S1) / (2.0 * eps)
    ck1 = max(dQdy1 / W1, 1e-3)

    if a_bif > 1e-6:
        y2 = max(y1 - z_sill, H_DRY)
        v2 = q2 / (W2 * y2)
        dQdy2 = (conveyance_K(y2 + eps, W2, n2_eff, 1e6, 0.0, 0.08) - conveyance_K(max(y2 - eps, H_DRY), W2, n2_eff, 1e6, 0.0, 0.08)) * np.sqrt(S2) / (2.0 * eps)
        ck2 = max(dQdy2 / W2, v2)
        t2_kin_hr = (L2 / ck2) / 3600.0
        f_wet = 1.0 - np.exp(-sigma_in_hr / max(t2_kin_hr, 1e-6))
        c2_eff = v2 + (ck2 - v2) * f_wet
        dmu_kin_hr = max(((L2 / c2_eff) - (L1 / ck1)) / 3600.0, 0.0)
    else:
        dmu_kin_hr = 0.0

    # Downstream confluence M1 backwater wedge (activates when y1 > z2_mouth)
    y_bw = max(y1 - z2_mouth, 0.0)
    if enable_backwater and y_bw > 1e-4:
        L_bw = min(y_bw / S2, L2)
        V_bw = 0.5 * W2 * y_bw * L_bw
        Q_bw = conveyance_K(y_bw, W2, n2_eff, 1e6, 0.0, 0.08) * np.sqrt(y_bw / max(L_bw, 1.0))
        V_pulse = np.sqrt(2.0 * np.pi) * (sigma_in_hr * 3600.0) * max(Qp_in - Q_base, 1e-6)
        if a_bif > 1e-6:
            dt_avail_s = dmu_kin_hr * 3600.0
            # Exact L2 non-overlap fraction between two Gaussian pulses separated by dmu_kin:
            # 1 - <G(0), G(dmu)> / <G(0), G(0)> = 1 - exp(-dmu_kin^2 / (4 * sigma_in^2))
            phase_factor = 1.0 - np.exp(-0.25 * ((dmu_kin_hr / max(sigma_in_hr, 1e-6)) ** 2))
        else:
            # Dead-end anabranch mouth (z_sill > y1 > z2_mouth): storm duration governs filling
            dt_avail_s = sigma_in_hr * 3600.0
            phase_factor = 1.0
        V_rev = min(V_bw, Q_bw * dt_avail_s) * phase_factor
        # V_rev is removed directly from the arriving mainstem crest (1 - a_bif) * V_pulse
        # so total diverted share of original excess crest is alpha_eff = a_bif + V_rev / V_pulse
        alpha_bw = min(V_rev / max(V_pulse, 1.0), 0.5 * (1.0 - a_bif))
        alpha_eff = a_bif + alpha_bw
        tau_bw_hr = (V_rev / max(Q_bw + q2, 1.0)) / 3600.0
        dmu_eff_hr = dmu_kin_hr + tau_bw_hr
    else:
        alpha_bw = 0.0
        alpha_eff = a_bif
        tau_bw_hr = 0.0
        dmu_eff_hr = dmu_kin_hr

    return float(alpha_eff), float(dmu_eff_hr), float(a_bif), float(tau_bw_hr)


def predict_corridor_mixture(Qp_in, sigma_in_hr, loop_geom_list, Q_base=80.0, enable_backwater=True):
    """
    Evaluate discrete path-mixture peak ratio across K homogeneous or heterogeneous loops,
    accounting for loop-by-loop peak propagation if desired or standard uniform Qp_in.
    """
    paths = [(1.0, 0.0)]
    var_tot_hr2 = 0.0
    alphas_eff = []
    dmus_eff = []
    Q_cur_peak = Qp_in

    for (L1, L2, W1, W2, n1_eff, n2_eff, S1, S2, z_sill, z2_mouth) in loop_geom_list:
        ae, dmu, _, _ = predict_loop_params(
            Q_cur_peak, sigma_in_hr, Q_base, L1, L2, W1, W2, n1_eff, n2_eff, S1, S2, z_sill, z2_mouth, enable_backwater
        )
        alphas_eff.append(ae)
        dmus_eff.append(dmu)
        var_tot_hr2 += ae * (1.0 - ae) * (dmu ** 2)
        if ae > 1e-7 and dmu > 1e-7:
            new_paths = []
            for wt, lag in paths:
                new_paths.append((wt * (1.0 - ae), lag))
                new_paths.append((wt * ae, lag + dmu))
            new_paths.sort(key=lambda x: x[1])
            merged = []
            for wt, lag in new_paths:
                if merged and abs(lag - merged[-1][1]) < 1e-4:
                    merged[-1] = (merged[-1][0] + wt, merged[-1][1])
                else:
                    merged.append((wt, lag))
            paths = merged
            # Evaluate current cumulative peak ratio to propagate true attenuated peak into downstream loop k+1
            max_lag_k = max(l for _, l in paths)
            tg_k = np.linspace(-2.0 * sigma_in_hr, max_lag_k + 2.0 * sigma_in_hr, 500)
            wk = np.zeros_like(tg_k)
            for wt, lag in paths:
                wk += wt * np.exp(-0.5 * (((tg_k - lag) / sigma_in_hr) ** 2))
            Q_cur_peak = Q_base + (Qp_in - Q_base) * float(np.max(wk))

    tau_bif_hr = float(np.sqrt(var_tot_hr2))
    phi_bif = tau_bif_hr / sigma_in_hr
    mean_dmu = float(np.mean(dmus_eff))
    mean_alpha = float(np.mean(alphas_eff))
    B_bimod = mean_dmu / sigma_in_hr
    Bc_alpha = exact_Bc(mean_alpha) if mean_alpha > 1e-6 else np.inf

    if tau_bif_hr <= 1e-8:
        return mean_alpha, mean_dmu, 0.0, 0.0, 0.0, np.inf, False, 1.0, 1.0

    max_lag = max(l for _, l in paths)
    t_grid = np.linspace(-2.0 * sigma_in_hr, max_lag + 2.0 * sigma_in_hr, 1000)
    wave = np.zeros_like(t_grid)
    for wt, lag in paths:
        wave += wt * np.exp(-0.5 * (((t_grid - lag) / sigma_in_hr) ** 2))
    rp_pred = float(np.max(wave))
    rp_var = float(1.0 / np.sqrt(1.0 + (phi_bif ** 2)))
    return mean_alpha, mean_dmu, tau_bif_hr, phi_bif, B_bimod, Bc_alpha, bool(B_bimod >= Bc_alpha), rp_pred, rp_var


def make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_mouth, dx=250.0):
    nx1 = max(4, int(round(L1 / dx)))
    nx2 = max(4, int(round(L2 / dx)))
    return (L1, L2, W1, W2, np.full(nx1, n1), np.full(nx2, n2), S1, S2, z_sill, z2_mouth)


def make_noncancelling_roughness_spec(L1, L2, W1, W2, n1_mean, n2_mean, S1, S2, z_sill, z2_mouth, mode="up_rough", amp=0.30, dx=250.0):
    """
    Non-cancelling +/-30% spatially variable Manning roughness n(x):
      - 'up_rough': monotonic +30% at entrance decreasing to -30% at confluence (both branches)
      - 'dn_rough': monotonic -30% at entrance increasing to +30% at confluence (both branches)
      - 'correlated': seeded AR(1) spatially correlated random field with zero spatial mean
    """
    nx1 = max(4, int(round(L1 / dx)))
    nx2 = max(4, int(round(L2 / dx)))
    if mode == "up_rough":
        n1_arr = n1_mean * np.linspace(1.0 + amp, 1.0 - amp, nx1)
        n2_arr = n2_mean * np.linspace(1.0 + amp, 1.0 - amp, nx2)
    elif mode == "dn_rough":
        n1_arr = n1_mean * np.linspace(1.0 - amp, 1.0 + amp, nx1)
        n2_arr = n2_mean * np.linspace(1.0 - amp, 1.0 + amp, nx2)
    else:
        rng = np.random.default_rng(2026)
        r1 = np.cumsum(rng.normal(0.0, 1.0, nx1))
        r1 = (r1 - np.mean(r1)) / max(np.max(np.abs(r1 - np.mean(r1))), 1e-6)
        r2 = np.cumsum(rng.normal(0.0, 1.0, nx2))
        r2 = (r2 - np.mean(r2)) / max(np.max(np.abs(r2 - np.mean(r2))), 1e-6)
        n1_arr = n1_mean * (1.0 + amp * r1)
        n2_arr = n2_mean * (1.0 + amp * r2)
    return (L1, L2, W1, W2, n1_arr, n2_arr, S1, S2, z_sill, z2_mouth)


def run_swe(Q_in, dt, specs, enable_bif, dx=250.0, dry_bed=True, backwater=True,
            y_bf=1e6, W_fp=0.0, n_fp=0.08, K_J_conf=0.0, xi_ent=0.0, use_total_head_ent=False):
    packed = pack_loop_specs(specs)
    return solve_coupled_corridor_swe(
        Q_in, dt, *packed, dx, enable_bif, dry_bed, backwater,
        y_bf, W_fp, n_fp, K_J_conf, xi_ent, use_total_head_ent
    )


def run_lina(Q_in, dt, specs, enable_bif, dry_bed=True, backwater=True,
             y_bf=1e6, W_fp=0.0, n_fp=0.08, n_sub=240):
    packed = pack_loop_specs(specs)
    return solve_coupled_corridor_lina(
        Q_in, dt, *packed, enable_bif, dry_bed, backwater, y_bf, W_fp, n_fp, n_sub
    )


def main():
    print("=== Coupled 1D Saint-Venant (SWE) benchmark suite ===")
    c_err = test_c_property()
    print(f"Lake-at-rest C-property max residual over 2.2 m perched sill/bed steps: {c_err:.3e}")

    dt = 600.0
    Q_base = 80.0
    L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m = (
        25000.0, 60000.0, 120.0, 75.0, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2
    )
    _, _, _, Q_crit_b = finite_width_split_eq(Q_base, W1, n1, S1, W2, n2, S2, z_sill)
    print(f"Baseline finite-width corridor: L1=25 km, L2=60 km, z_sill=2.2 m -> Q_crit={Q_crit_b:.1f} m3/s")

    # -------------------------------------------------------------------------
    # SUITE A: 24 Baseline Coupled Full-1D-SWE Runs
    # -------------------------------------------------------------------------
    configs_A = [
        (200, 4, 3), (450, 4, 3), (800, 4, 3), (1400, 4, 3), (2200, 4, 3), (3200, 4, 3),
        (3200, 8, 3), (3200, 12, 3), (3200, 24, 3), (3200, 48, 3),
        (1400, 8, 3), (1400, 16, 3), (1400, 32, 3),
        (3200, 4, 1), (3200, 12, 1),
        (3200, 4, 6), (3200, 12, 6), (3200, 24, 6),
        (3200, 4, 10), (3200, 12, 10), (3200, 24, 10), (3200, 48, 10),
        (1400, 12, 10), (1400, 24, 10),
    ]
    base_spec = make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m)
    base_geom = (L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m)

    rows_A = []
    for Qp, sig, K in configs_A:
        t_end = max(160.0, 6.0 * sig + 28.0 * K)
        t_sec = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        t0 = max(24.0, 3.2 * sig) * 3600.0
        Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - t0) / (sig * 3600.0)) ** 2))
        Q_in[0] = Q_base

        specs = [base_spec] * K
        Q_tr, _, _, _, _, _, _, _, _ = run_swe(Q_in, dt, specs, enable_bif=False)
        Q_bf, dS_bf, a_pde, min_q2, max_y1, fr1, fr2, fr_rev, u2m = run_swe(Q_in, dt, specs, enable_bif=True)

        vol_in = np.sum(Q_in - Q_base) * dt
        mb_err = abs((np.sum(Q_bf - Q_base) * dt + dS_bf) - vol_in) / max(vol_in, 1e-6) * 100.0
        rp_pde = float((np.max(Q_bf) - Q_base) / max(np.max(Q_tr) - Q_base, 1e-6))

        a_eff, dmu_eff, tau_b, phi_b, B, Bc, is_bi, rp_pred, rp_var = predict_corridor_mixture(
            Qp, sig, [base_geom] * K, Q_base=Q_base, enable_backwater=True
        )
        _, _, _, _, _, _, _, rp_nobw, _ = predict_corridor_mixture(
            Qp, sig, [base_geom] * K, Q_base=Q_base, enable_backwater=False
        )
        rows_A.append({
            "suite": "Baseline", "case_label": f"Qp={Qp},sig={sig}h,K={K}",
            "Qp_in": Qp, "sigma_in_hr": sig, "K_loops": K,
            "mass_err_pct": mb_err, "max_y1_m": max_y1,
            "max_Fr1": fr1, "max_Fr2": fr2, "max_Fr_rev": fr_rev, "max_u2_ms": u2m,
            "alpha_pde": a_pde, "alpha_eff": a_eff,
            "min_Q2_backflow_m3s": min_q2 if min_q2 < 1e8 else 0.0,
            "dmu_eff_hr": dmu_eff, "tau_bif_hr": tau_b, "Phi_bif": phi_b,
            "B_bimod": B, "Bc_alpha": Bc, "is_bimodal": is_bi,
            "Rp_pde": rp_pde, "Rp_master": rp_pred, "Rp_nobw": rp_nobw, "Rp_disp": rp_var,
        })

    df_A = pd.DataFrame(rows_A)
    df_A.to_csv(BASE_DIR / "swe_1d_suite_a.csv", index=False)

    def metrics(sub, col):
        r2 = 1.0 - np.sum((sub["Rp_pde"] - sub[col]) ** 2) / np.sum((sub["Rp_pde"] - sub["Rp_pde"].mean()) ** 2)
        rmse = np.sqrt(np.mean((sub["Rp_pde"] - sub[col]) ** 2))
        bias = float(np.mean(sub[col] - sub["Rp_pde"]))
        return float(r2), float(rmse), bias

    print("\n--- SUITE A METRICS (24 Coupled Full 1D SWE Runs) ---")
    for lbl, sub in [("All 24", df_A), ("Bimodal (B>=Bc)", df_A[df_A["is_bimodal"]]), ("Unimodal (B<Bc)", df_A[~df_A["is_bimodal"]])]:
        r2m, rmsem, bm = metrics(sub, "Rp_master")
        r2nb, _, _ = metrics(sub, "Rp_nobw")
        r2v, rmsev, _ = metrics(sub, "Rp_disp")
        print(f"  {lbl:16s} (n={len(sub):2d}) | Mixture+BW: R2={r2m:+.4f}, RMSE={rmsem:.4f}, bias={bm:+.4f} | "
              f"No-BW: R2={r2nb:+.4f} | Naive Var: R2={r2v:+.4f}, RMSE={rmsev:.4f}")
    print(f"  Max Mass Balance Error = {df_A['mass_err_pct'].max():.8f}% | Max Fr1={df_A['max_Fr1'].max():.3f}, Max Fr2={df_A['max_Fr2'].max():.3f}, Max Fr_rev={df_A['max_Fr_rev'].max():.3f}")

    # -------------------------------------------------------------------------
    # SUITE B: Independent Multi-Geometry, Non-Cancelling +/-30% n(x), Heterogeneous Loops (15 runs)
    # -------------------------------------------------------------------------
    suite_B_defs = [
        ("Geom-WideAnab (4h)", 2400, 4,
         [make_uniform_spec(20000, 50000, 140, 110, 0.028, 0.042, 3.5e-4, 1.4e-4, 1.8, 1.8)] * 3,
         [(20000, 50000, 140, 110, 0.028, 0.042, 3.5e-4, 1.4e-4, 1.8, 1.8)] * 3),
        ("Geom-WideAnab (12h)", 2400, 12,
         [make_uniform_spec(20000, 50000, 140, 110, 0.028, 0.042, 3.5e-4, 1.4e-4, 1.8, 1.8)] * 3,
         [(20000, 50000, 140, 110, 0.028, 0.042, 3.5e-4, 1.4e-4, 1.8, 1.8)] * 3),
        ("Geom-LowlandFlat (6h)", 3500, 6,
         [make_uniform_spec(30000, 75000, 180, 100, 0.026, 0.045, 1.5e-4, 0.6e-4, 2.0, 2.0)] * 2,
         [(30000, 75000, 180, 100, 0.026, 0.045, 1.5e-4, 0.6e-4, 2.0, 2.0)] * 2),
        ("Geom-LowlandFlat (20h)", 3500, 20,
         [make_uniform_spec(30000, 75000, 180, 100, 0.026, 0.045, 1.5e-4, 0.6e-4, 2.0, 2.0)] * 2,
         [(30000, 75000, 180, 100, 0.026, 0.045, 1.5e-4, 0.6e-4, 2.0, 2.0)] * 2),
        ("Geom-SteepGravel (3h)", 1600, 3,
         [make_uniform_spec(18000, 42000, 90, 60, 0.035, 0.055, 6.0e-4, 2.57e-4, 1.6, 1.6)] * 3,
         [(18000, 42000, 90, 60, 0.035, 0.055, 6.0e-4, 2.57e-4, 1.6, 1.6)] * 3),
        ("Geom-SteepGravel (10h)", 1600, 10,
         [make_uniform_spec(18000, 42000, 90, 60, 0.035, 0.055, 6.0e-4, 2.57e-4, 1.6, 1.6)] * 3,
         [(18000, 42000, 90, 60, 0.035, 0.055, 6.0e-4, 2.57e-4, 1.6, 1.6)] * 3),
        ("Geom-HighSill (4h)", 2600, 4,
         [make_uniform_spec(25000, 55000, 120, 80, 0.030, 0.046, 3.0e-4, 1.36e-4, 3.2, 3.2)] * 3,
         [(25000, 55000, 120, 80, 0.030, 0.046, 3.0e-4, 1.36e-4, 3.2, 3.2)] * 3),
        ("Geom-HighSill (16h)", 2600, 16,
         [make_uniform_spec(25000, 55000, 120, 80, 0.030, 0.046, 3.0e-4, 1.36e-4, 3.2, 3.2)] * 3,
         [(25000, 55000, 120, 80, 0.030, 0.046, 3.0e-4, 1.36e-4, 3.2, 3.2)] * 3),
        # Non-cancelling +/-30% spatial roughness (up-rough, dn-rough, random correlated)
        ("VarRough-Up+30% (4h)", 3200, 4,
         [make_noncancelling_roughness_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, "up_rough", 0.30)] * 3,
         [base_geom] * 3),
        ("VarRough-Dn+30% (4h)", 3200, 4,
         [make_noncancelling_roughness_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, "dn_rough", 0.30)] * 3,
         [base_geom] * 3),
        ("VarRough-Corr (4h)", 3200, 4,
         [make_noncancelling_roughness_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, "correlated", 0.30)] * 3,
         [base_geom] * 3),
        ("VarRough-Corr (12h)", 3200, 12,
         [make_noncancelling_roughness_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, "correlated", 0.30)] * 3,
         [base_geom] * 3),
        # Asymmetric sill > mouth (decoupled confluence backwater)
        ("Geom-AsymSill (4h)", 2400, 4,
         [make_uniform_spec(25000, 60000, 120, 75, 0.030, 0.048, 3.0e-4, 1.45e-4, 3.2, 2.0)] * 3,
         [(25000, 60000, 120, 75, 0.030, 0.048, 3.0e-4, 1.45e-4, 3.2, 2.0)] * 3),
        # Heterogeneous 3-loop corridor
        ("Hetero-3Loop (4h)", 2800, 4,
         [
             make_uniform_spec(20000, 48000, 120, 85, 0.028, 0.044, 3.0e-4, 1.25e-4, 1.8, 1.8),
             make_uniform_spec(25000, 60000, 125, 75, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2),
             make_uniform_spec(30000, 72000, 130, 90, 0.032, 0.050, 2.5e-4, 1.04e-4, 2.5, 2.5),
         ],
         [
             (20000, 48000, 120, 85, 0.028, 0.044, 3.0e-4, 1.25e-4, 1.8, 1.8),
             (25000, 60000, 125, 75, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2),
             (30000, 72000, 130, 90, 0.032, 0.050, 2.5e-4, 1.04e-4, 2.5, 2.5),
         ]),
        ("Hetero-3Loop (14h)", 2800, 14,
         [
             make_uniform_spec(20000, 48000, 120, 85, 0.028, 0.044, 3.0e-4, 1.25e-4, 1.8, 1.8),
             make_uniform_spec(25000, 60000, 125, 75, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2),
             make_uniform_spec(30000, 72000, 130, 90, 0.032, 0.050, 2.5e-4, 1.04e-4, 2.5, 2.5),
         ],
         [
             (20000, 48000, 120, 85, 0.028, 0.044, 3.0e-4, 1.25e-4, 1.8, 1.8),
             (25000, 60000, 125, 75, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2),
             (30000, 72000, 130, 90, 0.032, 0.050, 2.5e-4, 1.04e-4, 2.5, 2.5),
         ]),
    ]

    rows_BC = []
    for label, Qp, sig, specs, geoms in suite_B_defs:
        K = len(specs)
        t_end = max(180.0, 6.0 * sig + 28.0 * K)
        t_sec = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        t0 = max(24.0, 3.2 * sig) * 3600.0
        Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - t0) / (sig * 3600.0)) ** 2))
        Q_in[0] = Q_base
        Q_tr, _, _, _, _, _, _, _, _ = run_swe(Q_in, dt, specs, enable_bif=False)
        Q_bf, dS_bf, _, min_q2, max_y1, fr1, fr2, fr_rev, u2m = run_swe(Q_in, dt, specs, enable_bif=True)
        vol_in = np.sum(Q_in - Q_base) * dt
        mb_err = abs((np.sum(Q_bf - Q_base) * dt + dS_bf) - vol_in) / max(vol_in, 1e-6) * 100.0
        rp_pde = float((np.max(Q_bf) - Q_base) / max(np.max(Q_tr) - Q_base, 1e-6))
        a_eff, dmu_eff, tau_b, phi_b, B, Bc, is_bi, rp_pred, rp_var = predict_corridor_mixture(
            Qp, sig, geoms, Q_base=Q_base, enable_backwater=True
        )
        rows_BC.append({
            "suite": "MultiGeom_VarRough", "case_label": label,
            "Qp_in": Qp, "sigma_in_hr": sig, "K_loops": K,
            "mass_err_pct": mb_err, "max_y1_m": max_y1, "max_Fr1": fr1, "max_Fr2": fr2,
            "min_Q2_backflow_m3s": min_q2 if min_q2 < 1e8 else 0.0,
            "B_bimod": B, "Bc_alpha": Bc, "is_bimodal": is_bi,
            "Rp_pde": rp_pde, "Rp_master": rp_pred, "Rp_disp": rp_var,
        })

    # -------------------------------------------------------------------------
    # SUITE C: Consistent Compound-Channel Overbank Floodplain Limit (6 runs)
    # Mainstem + junction cells share compound floodplain (W_fp=500m, y_bf=4.5m, n_fp=0.08);
    # secondary anabranch stays in-bank confined (consistent in continuity and momentum).
    # -------------------------------------------------------------------------
    y_bf = 4.5
    Q_bf_cap = float(conveyance_K(y_bf, W1, n1, 1e6, 0.0, 0.08) * np.sqrt(S1))
    print(f"\nSuite C Consistent Compound Floodplain: y_bf = {y_bf} m (Q_overbank = {Q_bf_cap:.0f} m3/s), W_fp = 500 m, n_fp = 0.08")
    for Qp, sig in [(600, 4), (1000, 4), (1600, 4), (2400, 4), (3200, 4), (3200, 12)]:
        K = 3
        t_end = max(180.0, 6.0 * sig + 28.0 * K)
        t_sec = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        t0 = max(24.0, 3.2 * sig) * 3600.0
        Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - t0) / (sig * 3600.0)) ** 2))
        Q_in[0] = Q_base
        specs = [base_spec] * K
        Q_tr_fp, _, _, _, my_tr, _, _, _, _ = run_swe(Q_in, dt, specs, enable_bif=False, y_bf=y_bf, W_fp=500.0, n_fp=0.08)
        Q_bf_fp, dS_fp, _, mq_fp, my_bf, fr1, fr2, _, _ = run_swe(Q_in, dt, specs, enable_bif=True, y_bf=y_bf, W_fp=500.0, n_fp=0.08)
        vol_in = np.sum(Q_in - Q_base) * dt
        mb_err = abs((np.sum(Q_bf_fp - Q_base) * dt + dS_fp) - vol_in) / max(vol_in, 1e-6) * 100.0
        rp_fp = float((np.max(Q_bf_fp) - Q_base) / max(np.max(Q_tr_fp) - Q_base, 1e-6))
        a_eff, dmu_eff, tau_b, phi_b, B, Bc, is_bi, rp_pred, rp_var = predict_corridor_mixture(
            Qp, sig, [base_geom] * K, Q_base=Q_base, enable_backwater=True
        )
        rows_BC.append({
            "suite": "Overbank_Floodplain", "case_label": f"FP Qp={Qp},sig={sig}h (Q/Qbf={Qp/Q_bf_cap:.2f})",
            "Qp_in": Qp, "sigma_in_hr": sig, "K_loops": K,
            "mass_err_pct": mb_err, "max_y1_m": my_tr, "max_Fr1": fr1, "max_Fr2": fr2,
            "min_Q2_backflow_m3s": mq_fp if mq_fp < 1e8 else 0.0,
            "B_bimod": B, "Bc_alpha": Bc, "is_bimodal": is_bi,
            "Rp_pde": rp_fp, "Rp_master": rp_pred, "Rp_disp": rp_var,
        })

    df_BC = pd.DataFrame(rows_BC)
    df_BC.to_csv(BASE_DIR / "swe_1d_suites_bc.csv", index=False)

    sub_B = df_BC[df_BC["suite"] == "MultiGeom_VarRough"]
    r2_B, rmse_B, b_B = metrics(sub_B, "Rp_master")
    r2_Bv, rmse_Bv, _ = metrics(sub_B, "Rp_disp")
    print(f"\n--- SUITE B METRICS ({len(sub_B)} Independent Multi-Geom / Non-Cancelling n(x) / Hetero Loops) ---")
    print(f"  Mixture+BW: R2={r2_B:+.4f}, RMSE={rmse_B:.4f}, bias={b_B:+.4f} | Naive Var: R2={r2_Bv:+.4f}, RMSE={rmse_Bv:.4f}")
    print(sub_B[["case_label", "B_bimod", "Bc_alpha", "is_bimodal", "Rp_pde", "Rp_master", "Rp_disp"]].to_string(index=False))

    df_AB = pd.concat([df_A[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]], sub_B[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]]], ignore_index=True)
    r2_AB, rmse_AB, b_AB = metrics(df_AB, "Rp_master")
    r2_ABv, rmse_ABv, _ = metrics(df_AB, "Rp_disp")
    r2_ABb, rmse_ABb, b_ABb = metrics(df_AB[df_AB["is_bimodal"]], "Rp_master")
    r2_ABbv, _, _ = metrics(df_AB[df_AB["is_bimodal"]], "Rp_disp")
    print(f"\n--- COMBINED {len(df_AB)} IN-BANK FULL 1D SWE RUNS (Suite A + Suite B) ---")
    print(f"  All {len(df_AB)}: Mixture+BW R2={r2_AB:+.4f}, RMSE={rmse_AB:.4f}, bias={b_AB:+.4f} | Naive Var R2={r2_ABv:+.4f}, RMSE={rmse_ABv:.4f}")
    print(f"  Bimodal (n={df_AB['is_bimodal'].sum()}): Mixture+BW R2={r2_ABb:+.4f}, RMSE={rmse_ABb:.4f}, bias={b_ABb:+.4f} | Naive Var R2={r2_ABbv:+.4f}")

    sub_C = df_BC[df_BC["suite"] == "Overbank_Floodplain"]
    print("\n--- SUITE C (Consistent Compound Overbank Floodplain Boundary) ---")
    print(sub_C[["case_label", "max_y1_m", "Rp_pde", "Rp_master"]].to_string(index=False))

    # -------------------------------------------------------------------------
    # Suite D: Solver and junction-loss sensitivity (Full SWE vs LInA, K_J, xi_ent, grid convergence)
    # -------------------------------------------------------------------------
    t_sec = np.arange(0.0, 200.0, dt / 3600.0) * 3600.0
    Q_in_3200 = Q_base + (3200.0 - Q_base) * np.exp(-0.5 * (((t_sec - 24.0 * 3600.0) / (4.0 * 3600.0)) ** 2))
    Q_in_3200[0] = Q_base
    specs3 = [base_spec] * 3
    Q_tr3, _, _, _, _, _, _, _, _ = run_swe(Q_in_3200, dt, specs3, enable_bif=False)
    Q_bf3_ref, _, _, mq3_ref, _, fr1_3, fr2_3, frr_3, _ = run_swe(Q_in_3200, dt, specs3, enable_bif=True)
    rp_ref3 = float((np.max(Q_bf3_ref) - Q_base) / (np.max(Q_tr3) - Q_base))

    # Process isolation (at nominal grid-converged dx = 250 m) + Grid Convergence (dx = 1000, 500, 250, 125 m)
    iso_defs = [
        ("1. Wetted zero-sill split (z_sill=0, pre-wetted, no backwater)",
         [make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, 0.0, 0.0, dx=250.0)] * 3, False, False, 250.0),
        ("2. + Perched entrance sill (z_sill=2.2m, pre-wetted, no backwater)",
         specs3, False, False, 250.0),
        ("3. + Dry-bed wetting front (no confluence backwater)",
         specs3, True, False, 250.0),
        ("4. + Bidirectional confluence backwater (Full 1D SWE, dx=250 m)",
         specs3, True, True, 250.0),
        ("5. Coarse-grid reference (Full 1D SWE, dx=1000 m)",
         [make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, dx=1000.0)] * 3, True, True, 1000.0),
        ("6. Intermediate grid (Full 1D SWE, dx=500 m)",
         [make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, dx=500.0)] * 3, True, True, 500.0),
        ("7. Fine-grid verification (Full 1D SWE, dx=125 m)",
         [make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, dx=125.0)] * 3, True, True, 125.0),
    ]
    iso_rows = []
    print(f"\n--- PROCESS-ISOLATION (dx=250 m) & GRID CONVERGENCE (1000 -> 125 m) ---")
    for desc, sp, db, bw, dx_c in iso_defs:
        Q_tr_c = Q_tr3 if dx_c == 250.0 else run_swe(Q_in_3200, dt, sp, enable_bif=False, dx=dx_c)[0]
        Q_bf_c, _, _, mq_c, _, _, _, _, _ = run_swe(Q_in_3200, dt, sp, enable_bif=True, dx=dx_c, dry_bed=db, backwater=bw)
        rp_c = float((np.max(Q_bf_c) - Q_base) / (np.max(Q_tr_c) - Q_base))
        ex_red = (1.0 - rp_c) * 100.0
        iso_rows.append({
            "stage": desc, "dx_m": dx_c, "peak_tree_m3s": float(np.max(Q_tr_c)),
            "peak_bif_m3s": float(np.max(Q_bf_c)), "Rp_pde": rp_c,
            "excess_reduction_pct": ex_red,
            "min_Q2_backflow_m3s": float(mq_c if (bw and mq_c < 1e8) else 0.0),
        })
        print(f"  {desc:66s} | Rp={rp_c:.4f} | Red={ex_red:5.2f}% | minQ2={mq_c if (bw and mq_c < 1e8) else 0.0:6.1f}")
    pd.DataFrame(iso_rows).to_csv(BASE_DIR / "swe_1d_process_isolation.csv", index=False)

    # Full SWE vs Bates LInA + Junction K_J (K=3 and K=10) + Entrance Head/Loss Sensitivity
    suite_d_rows = []
    # (a) Full SWE vs LInA on 6 representative cases
    lina_cases = [
        ("SWE_vs_LInA: Base Qp=450, 4h, K=3", 450, 4, [base_spec] * 3),
        ("SWE_vs_LInA: Base Qp=3200, 4h, K=3", 3200, 4, [base_spec] * 3),
        ("SWE_vs_LInA: Base Qp=3200, 24h, K=3", 3200, 24, [base_spec] * 3),
        ("SWE_vs_LInA: Base Qp=3200, 4h, K=10", 3200, 4, [base_spec] * 10),
        ("SWE_vs_LInA: SteepGravel 1600, 3h, K=3", 1600, 3,
         [make_uniform_spec(18000, 42000, 90, 60, 0.035, 0.055, 6.0e-4, 2.57e-4, 1.6, 1.6)] * 3),
        ("SWE_vs_LInA: HighSill 2600, 4h, K=3", 2600, 4,
         [make_uniform_spec(25000, 55000, 120, 80, 0.030, 0.046, 3.0e-4, 1.36e-4, 3.2, 3.2)] * 3),
    ]
    print("\n--- SUITE D1: FULL 1D SWE vs. COUPLED BATES (2010) LInA ---")
    for lbl, Qp, sig, sp in lina_cases:
        K = len(sp)
        t_end = max(180.0, 6.0 * sig + 28.0 * K)
        ts = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        t0 = max(24.0, 3.2 * sig) * 3600.0
        qin = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((ts - t0) / (sig * 3600.0)) ** 2))
        qin[0] = Q_base
        qt_s = run_swe(qin, dt, sp, False)[0]
        qb_s, _, _, mq_s, _, fr1, fr2, frr, _ = run_swe(qin, dt, sp, True)
        rp_s = float((np.max(qb_s) - Q_base) / (np.max(qt_s) - Q_base))

        qt_l = run_lina(qin, dt, sp, False)[0]
        qb_l, _, mq_l = run_lina(qin, dt, sp, True)
        rp_l = float((np.max(qb_l) - Q_base) / (np.max(qt_l) - Q_base))
        suite_d_rows.append({
            "category": "SWE_vs_LInA", "case": lbl, "K_loops": K,
            "Rp_swe": rp_s, "Rp_alt": rp_l, "delta_Rp": rp_l - rp_s,
            "min_Q2_swe": float(mq_s if mq_s < 1e8 else 0.0),
            "min_Q2_alt": float(mq_l if mq_l < 1e8 else 0.0),
            "max_Fr1": fr1, "max_Fr2": fr2, "max_Fr_rev": frr,
        })
        print(f"  {lbl:40s} | SWE Rp={rp_s:.4f} vs LInA Rp={rp_l:.4f} (dRp={rp_l-rp_s:+.4f}) | Fr1={fr1:.2f}, Fr2={fr2:.2f}")

    # (b) Confluence local head loss K_J (Luo et al. 2018; Jin et al. 2023) on K=3 and K=10
    print("\n--- SUITE D2: CONFLUENCE LOCAL HEAD LOSS K_J (K=3 & K=10) & ENTRANCE TOTAL HEAD/LOSS ---")
    for K_test in [3, 10]:
        t_end = max(180.0, 24.0 + 28.0 * K_test)
        ts = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        qin = Q_base + (3200.0 - Q_base) * np.exp(-0.5 * (((ts - 24.0 * 3600.0) / (4.0 * 3600.0)) ** 2))
        qin[0] = Q_base
        sp = [base_spec] * K_test
        qt = run_swe(qin, dt, sp, False)[0]
        qb0, _, _, mq0, _, fr1, fr2, frr, _ = run_swe(qin, dt, sp, True, K_J_conf=0.0)
        rp0 = float((np.max(qb0) - Q_base) / (np.max(qt) - Q_base))
        for KJ in [0.25, 0.50, 1.00]:
            qbk, _, _, mqk, _, _, _, _, _ = run_swe(qin, dt, sp, True, K_J_conf=KJ)
            rpk = float((np.max(qbk) - Q_base) / (np.max(qt) - Q_base))
            suite_d_rows.append({
                "category": "Junction_HeadLoss_KJ", "case": f"K={K_test}, K_J={KJ:.2f}", "K_loops": K_test,
                "Rp_swe": rp0, "Rp_alt": rpk, "delta_Rp": rpk - rp0,
                "min_Q2_swe": float(mq0), "min_Q2_alt": float(mqk),
                "max_Fr1": fr1, "max_Fr2": fr2, "max_Fr_rev": frr,
            })
            print(f"  Confluence loss K={K_test:2d}, K_J={KJ:.2f} | Ref Rp={rp0:.4f} -> Rp={rpk:.4f} (dRp={rpk-rp0:+.4f}, minQ2={mqk:.1f})")

    # (c) Entrance total-head & entrance form loss (de Ruijsscher et al. 2019) on K=3
    for desc_e, th_flag, xi_val in [
        ("Entrance Total-Head (xi=0.0)", True, 0.0),
        ("Entrance WSE + Loss (xi=0.25)", False, 0.25),
        ("Entrance WSE + Loss (xi=0.50)", False, 0.50),
        ("Entrance Total-Head + Loss (xi=0.50)", True, 0.50),
    ]:
        qbe, _, _, mqe, _, _, _, _, _ = run_swe(Q_in_3200, dt, specs3, True, xi_ent=xi_val, use_total_head_ent=th_flag)
        rpe = float((np.max(qbe) - Q_base) / (np.max(Q_tr3) - Q_base))
        suite_d_rows.append({
            "category": "Entrance_Head_Loss", "case": desc_e, "K_loops": 3,
            "Rp_swe": rp_ref3, "Rp_alt": rpe, "delta_Rp": rpe - rp_ref3,
            "min_Q2_swe": float(mq3_ref), "min_Q2_alt": float(mqe),
            "max_Fr1": fr1_3, "max_Fr2": fr2_3, "max_Fr_rev": frr_3,
        })
        print(f"  {desc_e:40s} | Ref Rp={rp_ref3:.4f} -> Rp={rpe:.4f} (dRp={rpe-rp_ref3:+.4f})")

    pd.DataFrame(suite_d_rows).to_csv(BASE_DIR / "swe_1d_suite_d.csv", index=False)
    print("\nSaved 1D SWE benchmark CSVs to", BASE_DIR)


if __name__ == "__main__":
    main()

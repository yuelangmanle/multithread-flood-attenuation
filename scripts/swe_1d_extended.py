#!/usr/bin/env python3
"""
Extended 1D Saint-Venant benchmarks at dx = 250 m:
  1. Right-skewed Gamma storm hydrographs (8 runs).
  2. Ultra-flat lowland slope regime (S0 = 0.020 m/km, 2 runs).
  3. Observed hourly USGS flood hydrographs routed through satellite-derived
     Amu Darya and baseline three-loop corridors (12 runs).
  4. Discharge-ladder broadening diagnostic across Suite A.

Outputs (written to data/):
  - swe_1d_skewed_gamma.csv
  - swe_1d_ultraflat.csv
  - swe_1d_usgs_grit.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swe_1d_benchmarks import (
    run_swe,
    make_uniform_spec,
    predict_corridor_mixture,
    finite_width_split_eq,
    conveyance_K,
    normal_depth_solve,
    H_DRY,
)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
BASE_DIR = ROOT_DIR / "data"
USGS_EVENT_DIR = BASE_DIR / "usgs_events"


def gamma_hydrograph(t_sec, t_start, Q_base, Qp, sigma_in_hr, m):
    """
    Right-skewed Gamma flood wave matched to peak Qp and second central moment sigma_in:
      shape k = m + 1, scale theta = sigma_in / sqrt(k), skewness gamma_1 = 2 / sqrt(k).
      Peak occurs at tau_pk = m * theta.
    """
    k = float(m + 1)
    theta_s = (sigma_in_hr * 3600.0) / np.sqrt(k)
    tau = np.maximum(t_sec - t_start, 0.0)
    tau_pk = m * theta_s
    # Normalize peak to 1 at tau = m * theta
    with np.errstate(divide="ignore", invalid="ignore"):
        shape_val = np.where(
            tau > 0.0,
            np.exp(m * (np.log(np.maximum(tau, 1e-12) / tau_pk) + 1.0) - tau / theta_s),
            0.0,
        )
    Q = Q_base + (Qp - Q_base) * shape_val
    Q[0] = Q_base
    return Q


def run_suite_gamma():
    print("\n=== SUITE E: 8 RIGHT-SKEWED GAMMA HYDROGRAPHS (dx = 250 m) ===")
    dt = 600.0
    Q_base = 80.0
    L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m = (
        25000.0, 60000.0, 120.0, 75.0, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2
    )
    base_spec = make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, dx=250.0)
    base_geom = (L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m)

    wa_geom = (20000.0, 50000.0, 140.0, 110.0, 0.028, 0.042, 3.5e-4, 1.4e-4, 1.8, 1.8)
    wa_spec = make_uniform_spec(*wa_geom, dx=250.0)

    df_A = pd.read_csv(BASE_DIR / "swe_1d_suite_a.csv")

    cases = [
        ("Gamma-Flash (m=1, γ1=1.41, 3200, 4h, K=3)", 3200, 4.0, 3, 1, base_spec, base_geom, True),
        ("Gamma-Natural (m=2, γ1=1.15, 3200, 4h, K=3)", 3200, 4.0, 3, 2, base_spec, base_geom, True),
        ("Gamma-Natural (m=2, γ1=1.15, 1400, 4h, K=3)", 1400, 4.0, 3, 2, base_spec, base_geom, True),
        ("Gamma-Natural (m=2, γ1=1.15, 3200, 12h, K=3)", 3200, 12.0, 3, 2, base_spec, base_geom, True),
        ("Gamma-Natural (m=2, γ1=1.15, 3200, 48h, K=3)", 3200, 48.0, 3, 2, base_spec, base_geom, True),
        ("Gamma-Natural (m=2, γ1=1.15, 3200, 4h, K=1)", 3200, 4.0, 1, 2, base_spec, base_geom, True),
        ("Gamma-Flash (m=1, γ1=1.41, 3200, 12h, K=3)", 3200, 12.0, 3, 1, base_spec, base_geom, True),
        ("Gamma-WideAnab (m=2, γ1=1.15, 2400, 4h, K=3)", 2400, 4.0, 3, 2, wa_spec, wa_geom, False),
    ]

    rows = []
    for label, Qp, sig, K, m, spec, geom, has_ref in cases:
        t_end = max(200.0, 10.0 * sig + 28.0 * K)
        t_sec = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        Q_in = gamma_hydrograph(t_sec, 12.0 * 3600.0, Q_base, Qp, sig, m)
        specs = [spec] * K
        Q_tr, _, _, _, _, _, _, _, _ = run_swe(Q_in, dt, specs, enable_bif=False, dx=250.0)
        Q_bf, dS_bf, _, min_q2, _, fr1, fr2, _, _ = run_swe(Q_in, dt, specs, enable_bif=True, dx=250.0)
        vol_in = np.sum(Q_in - Q_base) * dt
        mb_err = abs((np.sum(Q_bf - Q_base) * dt + dS_bf) - vol_in) / max(vol_in, 1e-6) * 100.0
        rp_pde = float((np.max(Q_bf) - Q_base) / max(np.max(Q_tr) - Q_base, 1e-6))

        _, _, _, _, B, Bc, is_bi, rp_pred, rp_var = predict_corridor_mixture(
            Qp, sig, [geom] * K, Q_base=Q_base, enable_backwater=True
        )
        rp_gauss = np.nan
        if has_ref:
            sub = df_A[(df_A["Qp_in"] == Qp) & (df_A["sigma_in_hr"] == sig) & (df_A["K_loops"] == K)]
            if len(sub) > 0:
                rp_gauss = float(sub["Rp_pde"].iloc[0])

        rows.append({
            "case_label": label, "Qp_in": Qp, "sigma_in_hr": sig, "K_loops": K,
            "gamma_m": m, "skewness": float(2.0 / np.sqrt(m + 1.0)),
            "mass_err_pct": mb_err, "max_Fr1": fr1, "max_Fr2": fr2,
            "min_Q2_backflow_m3s": min_q2 if min_q2 < 1e8 else 0.0,
            "B_bimod": B, "Bc_alpha": Bc, "is_bimodal": is_bi,
            "Rp_pde": rp_pde, "Rp_gauss_ref": rp_gauss,
            "Rp_master": rp_pred, "Rp_disp": rp_var,
        })

    df_sk = pd.DataFrame(rows)
    df_sk.to_csv(BASE_DIR / "swe_1d_skewed_gamma.csv", index=False)

    r2 = 1.0 - np.sum((df_sk["Rp_pde"] - df_sk["Rp_master"]) ** 2) / np.sum((df_sk["Rp_pde"] - df_sk["Rp_pde"].mean()) ** 2)
    rmse = float(np.sqrt(np.mean((df_sk["Rp_pde"] - df_sk["Rp_master"]) ** 2)))
    print(f"  All 8 Gamma runs: R2 = {r2:+.4f}, RMSE = {rmse:.4f}")
    print(df_sk[["case_label", "Rp_pde", "Rp_gauss_ref", "Rp_master", "Rp_disp"]].to_string(index=False))

    # Also print combined 47-run stats (39 Gaussian + 8 Gamma)
    df_BC = pd.read_csv(BASE_DIR / "swe_1d_suites_bc.csv")
    df_B = df_BC[df_BC["suite"] == "MultiGeom_VarRough"]
    df_47 = pd.concat([
        df_A[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]],
        df_B[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]],
        df_sk[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]],
    ], ignore_index=True)
    r2_47 = 1.0 - np.sum((df_47["Rp_pde"] - df_47["Rp_master"]) ** 2) / np.sum((df_47["Rp_pde"] - df_47["Rp_pde"].mean()) ** 2)
    rmse_47 = float(np.sqrt(np.mean((df_47["Rp_pde"] - df_47["Rp_master"]) ** 2)))
    bias_47 = float(np.mean(df_47["Rp_master"] - df_47["Rp_pde"]))
    r2_47v = 1.0 - np.sum((df_47["Rp_pde"] - df_47["Rp_disp"]) ** 2) / np.sum((df_47["Rp_pde"] - df_47["Rp_pde"].mean()) ** 2)
    rmse_47v = float(np.sqrt(np.mean((df_47["Rp_pde"] - df_47["Rp_disp"]) ** 2)))
    bi_47 = df_47[df_47["is_bimodal"].astype(bool)]
    r2_bi = 1.0 - np.sum((bi_47["Rp_pde"] - bi_47["Rp_master"]) ** 2) / np.sum((bi_47["Rp_pde"] - bi_47["Rp_pde"].mean()) ** 2)
    rmse_bi = float(np.sqrt(np.mean((bi_47["Rp_pde"] - bi_47["Rp_master"]) ** 2)))
    r2_biv = 1.0 - np.sum((bi_47["Rp_pde"] - bi_47["Rp_disp"]) ** 2) / np.sum((bi_47["Rp_pde"] - bi_47["Rp_pde"].mean()) ** 2)
    print(f"\n  >>> COMBINED 47 IN-BANK SWE RUNS (dx = 250 m): R2 = {r2_47:+.4f}, RMSE = {rmse_47:.4f}, bias = {bias_47:+.4f}")
    print(f"      Variance scaling (all 47): R2 = {r2_47v:+.4f}, RMSE = {rmse_47v:.4f}")
    print(f"      Bimodal subset (n={len(bi_47)}): Closure R2 = {r2_bi:+.4f}, RMSE = {rmse_bi:.4f} | Var scaling R2 = {r2_biv:+.4f}")
    return df_sk


def run_suite_ultraflat():
    print("\n=== SUITE F: 2 ULTRA-FLAT LOWLAND RUNS (S0 = 0.020 m/km, dx = 250 m) ===")
    dt = 600.0
    Q_base = 200.0
    Qp = 6000.0
    K = 3
    L1, L2 = 25000.0, 60000.0
    W1, W2 = 300.0, 150.0
    n1, n2 = 0.030, 0.045
    S1 = 2.0e-5
    S2 = S1 * (L1 / L2)
    z_sill, z2_m = 2.0, 2.0

    spec = make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, dx=250.0)
    geom = (L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m)

    # Linear hydraulic dispersion & bifurcation variance reference at Q_eff
    Q_eff = Q_base + (Qp - Q_base) / np.sqrt(2.0)
    q1, q2, y1, _ = finite_width_split_eq(Q_eff, W1, n1, S1, W2, n2, S2, z_sill)
    alpha_lin = q2 / Q_eff
    eps = 1e-4
    c1 = (conveyance_K(y1 + eps, W1, n1, 1e6, 0.0, 0.08) - conveyance_K(y1 - eps, W1, n1, 1e6, 0.0, 0.08)) * np.sqrt(S1) / (2 * eps * W1)
    y2 = max(y1 - z_sill, H_DRY)
    c2 = (conveyance_K(y2 + eps, W2, n2, 1e6, 0.0, 0.08) - conveyance_K(max(y2 - eps, H_DRY), W2, n2, 1e6, 0.0, 0.08)) * np.sqrt(S2) / (2 * eps * W2)
    D1 = q1 / (2.0 * W1 * S1)
    vhydro_hr2 = (2.0 * D1 * (K * L1) / (c1 ** 3)) / (3600.0 ** 2)
    dmu_lin_hr = (L2 / c2 - L1 / c1) / 3600.0
    tau_bif_lin_hr = np.sqrt(K * alpha_lin * (1.0 - alpha_lin) * (dmu_lin_hr ** 2))
    Pi_lin = (tau_bif_lin_hr ** 2) / vhydro_hr2
    Lbw_over_L2 = ((y1 - z2_m) / S2) / L2

    rows = []
    for label, sig in [
        ("UltraFlat-Synoptic (S0=0.020 m/km, σ=12h, K=3)", 12.0),
        ("UltraFlat-Prolonged (S0=0.020 m/km, σ=48h, K=3)", 48.0),
    ]:
        t_end = max(500.0, 10.0 * sig + 180.0)
        t_sec = np.arange(0.0, t_end, dt / 3600.0) * 3600.0
        t0 = max(48.0, 3.5 * sig) * 3600.0
        Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - t0) / (sig * 3600.0)) ** 2))
        Q_in[0] = Q_base

        Q_tr, _, _, _, _, _, _, _, _ = run_swe(Q_in, dt, [spec] * K, enable_bif=False, dx=250.0)
        Q_bf, dS_bf, _, min_q2, max_y1, fr1, fr2, _, _ = run_swe(Q_in, dt, [spec] * K, enable_bif=True, dx=250.0)

        vol_in = np.sum(Q_in - Q_base) * dt
        mb_err = abs((np.sum(Q_bf - Q_base) * dt + dS_bf) - vol_in) / max(vol_in, 1e-6) * 100.0
        rp_swe = float((np.max(Q_bf) - Q_base) / max(np.max(Q_tr) - Q_base, 1e-6))
        tree_drop = (1.0 - (np.max(Q_tr) - Q_base) / (Qp - Q_base)) * 100.0

        def wave_std_hr(q_arr):
            exc = np.maximum(q_arr - Q_base, 0.0)
            w = exc / max(np.sum(exc), 1e-12)
            mu = np.sum(w * t_sec)
            return float(np.sqrt(np.sum(w * ((t_sec - mu) ** 2))) / 3600.0)

        # Count distinct outlet peaks above 10% of max excess
        exc_bf = np.maximum(Q_bf - Q_base, 0.0)
        thresh = 0.10 * np.max(exc_bf)
        n_pks = int(np.sum((exc_bf[1:-1] > exc_bf[:-2]) & (exc_bf[1:-1] > exc_bf[2:]) & (exc_bf[1:-1] > thresh)))

        _, _, _, _, _, _, _, rp_pred, _ = predict_corridor_mixture(Qp, sig, [geom] * K, Q_base=Q_base, enable_backwater=True)

        rows.append({
            "case_label": label, "S0_m_per_km": 0.020, "Qp_in": Qp, "sigma_in_hr": sig, "K_loops": K,
            "Lbw_over_L2": float(Lbw_over_L2), "sqrt_vhydro_hr": float(np.sqrt(vhydro_hr2)),
            "tau_bif_lin_hr": float(tau_bif_lin_hr), "Pi_topo_lin": float(Pi_lin),
            "tree_diffusive_drop_pct": float(tree_drop),
            "sig_tree_out_hr": wave_std_hr(Q_tr), "sig_bif_out_hr": wave_std_hr(Q_bf),
            "n_outlet_peaks": n_pks, "Rp_swe": rp_swe, "Rp_pred": rp_pred,
            "min_Q2_backflow_m3s": float(min_q2), "max_y1_m": float(max_y1),
            "max_Fr1": float(fr1), "max_Fr2": float(fr2), "mass_err_pct": float(mb_err),
        })

    df_uf = pd.DataFrame(rows)
    df_uf.to_csv(BASE_DIR / "swe_1d_ultraflat.csv", index=False)
    print(df_uf[["case_label", "tree_diffusive_drop_pct", "sig_tree_out_hr", "sig_bif_out_hr", "Rp_swe", "Rp_pred", "min_Q2_backflow_m3s"]].to_string(index=False))
    return df_uf


def run_suite_real_usgs_grit():
    print("\n=== SUITE G: REAL OBSERVED USGS FLOOD HYDROGRAPHS ON REAL GRIT AMU DARYA & BASELINE CORRIDORS (dx = 250 m) ===")
    dt = 600.0  # 10 min output/forcing step interpolated cleanly from 1-hr USGS records

    # 6 complete, zero-NaN single-pulse observed USGS hourly flood hydrographs (4.4 hr -> 37.4 hr)
    storms = [
        ("James_VA_2023-07",   "02026000", "2023-07-16 06:00:00+00:00", "James (VA, 2023-07)"),
        ("Niobrara_NE_2010-07","06465500", "2010-07-22 05:00:00+00:00", "Niobrara (NE, 2010-07)"),
        ("Potomac_WV_2021-09", "01610000", "2021-09-02 07:00:00+00:00", "Potomac-Ida (WV, 2021-09)"),
        ("Delaware_NY_2021-10","01438500", "2021-10-27 07:00:00+00:00", "Delaware (NY, 2021-10)"),
        ("Potomac_MD_2018-06", "01613000", "2018-06-04 01:00:00+00:00", "Potomac (MD, 2018-06)"),
        ("Tanana_AK_2008-07",  "15485500", "2008-07-30 16:00:00+00:00", "Tanana (AK, 2008-07)"),
    ]

    # Real GRIT v0.6 + Copernicus GLO-90 Amu Darya representative 3-loop corridor
    amu_L1, amu_L2 = 7919.0, 13447.0
    amu_W1, amu_W2 = 209.5, 82.3
    amu_S1 = 0.17302e-3
    amu_S2 = amu_S1 * (amu_L1 / amu_L2)
    amu_geom = (amu_L1, amu_L2, amu_W1, amu_W2, 0.032, 0.048, amu_S1, amu_S2, 2.4, 2.4)
    amu_spec = make_uniform_spec(*amu_geom, dx=250.0)

    # Baseline 3-loop corridor
    base_geom = (25000.0, 60000.0, 120.0, 75.0, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2)
    base_spec = make_uniform_spec(*base_geom, dx=250.0)

    corridors = [
        ("AmuDarya_GRIT_3Loop", amu_spec, amu_geom, 3),
        ("Baseline_3Loop", base_spec, base_geom, 3),
    ]

    rows = []
    for sid, gid, peak_ts_str, display_name in storms:
        ev_path = USGS_EVENT_DIR / f"usgs_event_{sid}_{gid}.csv"
        df_u = pd.read_csv(ev_path)
        df_u["dt"] = pd.to_datetime(df_u.iloc[:, 0], utc=True)
        tp = pd.Timestamp(peak_ts_str)
        sub = df_u[(df_u["dt"] >= tp - pd.Timedelta(hours=36)) & (df_u["dt"] <= tp + pd.Timedelta(hours=120))].copy()
        q_hr = pd.to_numeric(sub["Q_m3s"], errors="coerce").values.astype(np.float64)
        assert len(q_hr) == 157 and not np.isnan(q_hr).any(), f"Incomplete window for {sid}: {len(q_hr)}"

        # Pre-storm steady baseline from raw pre-event low flow (20th percentile of first 24 hr)
        Q_base = float(np.percentile(q_hr[:24], 20))
        Qp_obs = float(np.max(q_hr))

        # Observed pulse width derived directly from FWHM
        exc_hr = np.maximum(q_hr - Q_base, 0.0)
        pk_exc = float(np.max(exc_hr))
        above = np.where(exc_hr >= 0.5 * pk_exc)[0]
        # Interpolate half-maximum crossings for sub-hourly precision
        iL, iR = int(above[0]), int(above[-1])
        tL = iL - (exc_hr[iL] - 0.5 * pk_exc) / max(exc_hr[iL] - exc_hr[max(iL - 1, 0)], 1e-9) if iL > 0 else float(iL)
        tR = iR + (exc_hr[iR] - 0.5 * pk_exc) / max(exc_hr[iR] - exc_hr[min(iR + 1, len(exc_hr) - 1)], 1e-9) if iR < len(exc_hr) - 1 else float(iR)
        fwhm_hr = max(tR - tL, 1.0)
        sig_obs_hr = fwhm_hr / 2.354820045

        # Construct continuous 10-min hydrograph: 24 hr steady spin-up -> 156 hr raw USGS obs -> 96 hr linear taper + steady tail
        t_obs_hr = np.arange(len(q_hr), dtype=np.float64)
        # Smooth ramp from Q_base to q_hr[0] over 6 hr inside spin-up so initial state is exactly steady at Q_base
        t_full_hr = np.arange(0.0, 24.0 + 156.0 + 120.0, dt / 3600.0)
        Q_in = np.full_like(t_full_hr, Q_base)
        for idx_t, th in enumerate(t_full_hr):
            if th < 18.0:
                Q_in[idx_t] = Q_base
            elif th < 24.0:
                frac = (th - 18.0) / 6.0
                Q_in[idx_t] = Q_base + frac * (q_hr[0] - Q_base)
            elif th <= 24.0 + 156.0:
                Q_in[idx_t] = float(np.interp(th - 24.0, t_obs_hr, q_hr))
            elif th <= 24.0 + 156.0 + 12.0:
                frac = (th - (24.0 + 156.0)) / 12.0
                Q_in[idx_t] = q_hr[-1] + frac * (Q_base - q_hr[-1])
            else:
                Q_in[idx_t] = Q_base
        Q_in[0] = Q_base

        for cname, spec, geom, K in corridors:
            Q_tr, _, _, _, _, _, _, _, _ = run_swe(Q_in, dt, [spec] * K, enable_bif=False, dx=250.0)
            Q_bf, dS_bf, _, min_q2, max_y1, fr1, fr2, _, _ = run_swe(Q_in, dt, [spec] * K, enable_bif=True, dx=250.0)
            vol_in = np.sum(Q_in - Q_base) * dt
            mb_err = abs((np.sum(Q_bf - Q_base) * dt + dS_bf) - vol_in) / max(vol_in, 1e-6) * 100.0
            rp_swe = float((np.max(Q_bf) - Q_base) / max(np.max(Q_tr) - Q_base, 1e-6))

            a_eff, dmu_eff, tau_b, phi_b, B, Bc, is_bi, rp_pred, rp_disp = predict_corridor_mixture(
                Qp_obs, sig_obs_hr, [geom] * K, Q_base=Q_base, enable_backwater=True
            )
            rows.append({
                "corridor": cname, "storm_id": sid, "usgs_gauge": gid, "storm_label": display_name,
                "Qp_obs_m3s": Qp_obs, "Q_base_m3s": Q_base, "FWHM_hr": fwhm_hr, "sigma_obs_hr": sig_obs_hr,
                "K_loops": K, "mass_err_pct": mb_err, "max_Fr1": fr1, "max_Fr2": fr2,
                "min_Q2_backflow_m3s": min_q2 if min_q2 < 1e8 else 0.0,
                "alpha_eff": a_eff, "dmu_eff_hr": dmu_eff, "B_bimod": B, "Bc_alpha": Bc, "is_bimodal": is_bi,
                "Rp_swe": rp_swe, "Rp_pred": rp_pred, "Rp_disp": rp_disp,
                "err_pred": rp_pred - rp_swe,
            })

    df_real = pd.DataFrame(rows)
    df_real.to_csv(BASE_DIR / "swe_1d_usgs_grit.csv", index=False)

    for label, sub in [
        ("ALL 12 real-USGS runs", df_real),
        ("Amu Darya real GRIT (6 storms)", df_real[df_real["corridor"] == "AmuDarya_GRIT_3Loop"]),
        ("Baseline corridor (6 storms)", df_real[df_real["corridor"] == "Baseline_3Loop"]),
    ]:
        r2 = 1.0 - np.sum((sub["Rp_swe"] - sub["Rp_pred"]) ** 2) / np.sum((sub["Rp_swe"] - sub["Rp_swe"].mean()) ** 2)
        rmse = float(np.sqrt(np.mean((sub["Rp_swe"] - sub["Rp_pred"]) ** 2)))
        r2v = 1.0 - np.sum((sub["Rp_swe"] - sub["Rp_disp"]) ** 2) / np.sum((sub["Rp_swe"] - sub["Rp_swe"].mean()) ** 2)
        rmsev = float(np.sqrt(np.mean((sub["Rp_swe"] - sub["Rp_disp"]) ** 2)))
        print(f"  {label:32s} | Closure: R2={r2:+.4f}, RMSE={rmse:.4f} | Var scaling: R2={r2v:+.4f}, RMSE={rmsev:.4f}")
    print(df_real[["corridor", "storm_label", "Qp_obs_m3s", "sigma_obs_hr", "B_bimod", "is_bimodal", "Rp_swe", "Rp_pred", "Rp_disp", "min_Q2_backflow_m3s"]].to_string(index=False))
    return df_real


def check_broadening_reversal_250m():
    print("\n=== Suite A discharge-ladder broadening diagnostic (Qp = 200 to 3,200 m3/s, 4 hr, K = 3) ===")
    dt = 600.0
    Q_base = 80.0
    L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m = (
        25000.0, 60000.0, 120.0, 75.0, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2
    )
    base_spec = make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, dx=250.0)
    t_sec = np.arange(0.0, 200.0, dt / 3600.0) * 3600.0
    for Qp in [200, 450, 800, 1400, 2200, 3200]:
        Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - 24.0 * 3600.0) / (4.0 * 3600.0)) ** 2))
        Q_in[0] = Q_base
        Q_tr = run_swe(Q_in, dt, [base_spec] * 3, enable_bif=False, dx=250.0)[0]
        Q_bf = run_swe(Q_in, dt, [base_spec] * 3, enable_bif=True, dx=250.0)[0]
        def std_hr(q):
            e = np.maximum(q - Q_base, 0.0)
            w = e / np.sum(e)
            mu = np.sum(w * t_sec)
            return float(np.sqrt(np.sum(w * ((t_sec - mu) ** 2))) / 3600.0)
        print(f"  Qp={Qp:4d} m3/s | sigma_tree={std_hr(Q_tr):5.2f} hr | sigma_bif={std_hr(Q_bf):5.2f} hr | ratio={std_hr(Q_bf)/std_hr(Q_tr):.2f}x")


if __name__ == "__main__":
    run_suite_gamma()
    run_suite_ultraflat()
    run_suite_real_usgs_grit()
    check_broadening_reversal_250m()

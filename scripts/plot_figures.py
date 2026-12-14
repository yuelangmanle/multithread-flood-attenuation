"""
Generate data-driven publication figures (Figs. 3, 4, 6, S1, and Graphical Abstract)
from the verified CSV outputs in data/.

Fig. 5 is generated directly by scripts/swe_2d_planar_loop.py.
Figs. 1 and 2 are conceptual schematics stored in figures/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
BASE_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.4,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#1E242B",
    "axes.labelsize": 9.2,
    "axes.labelcolor": "#2C3038",
    "axes.edgecolor": "#4A525D",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "xtick.color": "#3A414A",
    "ytick.color": "#3A414A",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#DCE2E8",
    "grid.linewidth": 0.6,
})

C_NAVY = "#1F4E79"
C_RUST = "#C84B31"
C_TEAL = "#2A7B76"
C_PLUM = "#6C4A7E"
C_OCHR = "#D49A3A"
C_CHAR = "#2C3038"
C_MUTE = "#8C96A0"



def make_fig3():
    from network_dispersion import build_nested_dag, solve_dag_dispersion_exact, route_dag_pde_exact

    dt = 150.0
    t = np.arange(1, 3500) * dt
    N_t, edges_t, P_t, mu_t, var_t, w_t = build_nested_dag(0.0, 0.0)
    res_tree = solve_dag_dispersion_exact(P_t, mu_t, var_t, w_t)
    h_tree, _, _ = route_dag_pde_exact(edges_t, N_t, w_t, t)

    N_d, edges_d, P_d, mu_d, var_d, w_d = build_nested_dag(0.35, 0.40)
    res_dag = solve_dag_dispersion_exact(P_d, mu_d, var_d, w_d)
    h_dag, _, _ = route_dag_pde_exact(edges_d, N_d, w_d, t)
    t_fine = np.arange(1, 52000) * 10.0
    _, _, var_pde_d = route_dag_pde_exact(edges_d, N_d, w_d, t_fine)

    fig = plt.figure(figsize=(15.0, 4.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.20, 0.98], wspace=0.28)

    # Panel (a)
    ax = fig.add_subplot(gs[0])
    pos = {
        0: (0.5, 4.2), 1: (0.5, 1.2), 2: (2.0, 2.7),
        3: (3.8, 3.9), 4: (3.8, 1.5),
        5: (5.8, 3.9), 6: (5.5, 0.7), 7: (7.1, 1.8),
        8: (8.4, 2.8), 9: (9.6, 2.8)
    }
    bifs = {2, 3, 4}
    for (u, v, p, L, vv, D) in edges_d:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        is_sec = (u in bifs and v in {4, 6, 7})
        col = C_RUST if is_sec else C_NAVY
        lw = 1.0 + 2.5 * p
        rad = 0.14 if is_sec else -0.06
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=11, shrinkB=11,
                                    alpha=0.88, connectionstyle=f"arc3,rad={rad}", mutation_scale=11))
        if u in bifs:
            xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2) + (0.34 if y2 >= y1 else -0.40)
            if (u, v) == (4, 5):
                xm, ym = 0.5 * (x1 + x2) - 0.52, 0.5 * (y1 + y2) + 0.16
            elif (u, v) == (3, 7):
                xm, ym = 0.5 * (x1 + x2) + 0.42, 0.5 * (y1 + y2) - 0.08
            ax.text(xm, ym, f"{p:.2f}", fontsize=7.2, ha="center", color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82))
    for n_id, (x, y) in pos.items():
        fc = C_RUST if n_id in bifs else (C_CHAR if n_id == 9 else "white")
        ec = C_RUST if n_id in bifs else (C_CHAR if n_id == 9 else C_NAVY)
        tc = "white" if (n_id in bifs or n_id == 9) else C_CHAR
        ax.scatter([x], [y], s=235, fc=fc, ec=ec, lw=1.6, zorder=5)
        ax.text(x, y, str(n_id), ha="center", va="center", fontsize=8.0, color=tc, fontweight="bold", zorder=6)
    ax.text(0.5, 4.78, "Headwaters", fontsize=7.6, color=C_MUTE, ha="center")
    ax.text(9.6, 3.48, "Outlet", fontsize=7.6, color=C_CHAR, ha="center", fontweight="bold")
    ax.scatter([], [], s=75, fc=C_RUST, ec=C_RUST, label="Bifurcation ($d_{\\mathrm{out}} \\geq 2$)")
    ax.scatter([], [], s=75, fc="white", ec=C_NAVY, lw=1.4, label="Single-path / confluence")
    ax.set_xlim(-0.2, 10.3)
    ax.set_ylim(0.0, 5.25)
    ax.axis("off")
    ax.set_title("a   10-node nested bifurcated network", loc="left", pad=10)
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel (b)
    ax = fig.add_subplot(gs[1])
    t_hr = t / 3600.0
    ax.plot(t_hr, h_tree * 3600.0, "--", color=C_NAVY, lw=2.1,
            label=f"Single-threaded tree ($\\sigma^2 = {res_tree['var_total']/3600**2:.1f}$ hr$^2$)")
    ax.plot(t_hr, h_dag * 3600.0, "-", color=C_RUST, lw=2.4,
            label=f"Bifurcated network ($\\sigma^2 = {res_dag['var_total']/3600**2:.1f}$ hr$^2$)")
    ax.fill_between(t_hr, h_dag * 3600.0, color=C_RUST, alpha=0.12)
    pk_t_x = t_hr[np.argmax(h_tree)]
    pk_t_y = np.max(h_tree) * 3600.0
    pk_d_y = np.max(h_dag) * 3600.0
    ax.annotate("", xy=(pk_t_x, pk_d_y), xytext=(pk_t_x, pk_t_y),
                arrowprops=dict(arrowstyle="<->", color=C_RUST, lw=1.5))
    ax.annotate("$-35.3\\%$ peak\nattenuation",
                xy=(pk_t_x + 0.3, 0.5 * (pk_t_y + pk_d_y)),
                xytext=(pk_t_x + 9.2, 0.72 * pk_t_y),
                arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.0),
                fontsize=7.9, color=C_RUST, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))
    ax.annotate("Delayed anabranch tail", xy=(33.5, 0.012), xytext=(29.5, 0.036),
                arrowprops=dict(arrowstyle="->", color=C_CHAR, lw=1.0), fontsize=7.6, color=C_CHAR, ha="center")
    ax.set_xlim(0, 48)
    ax.set_ylim(0, 0.118)
    ax.set_xlabel("Travel time $t$ (hr)")
    ax.set_ylabel("Unit hydrograph $h(t)$ (hr$^{-1}$)")
    ax.set_title("b   Impulse response & delayed recession", loc="left", pad=10)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel (c)
    ax = fig.add_subplot(gs[2])
    labels = ["Tree\n($\\alpha=0$)", "Analytical\n(Eq. 5)", "1D Conv.\n($\\Delta t=10$ s)"]
    vh = [res_tree["var_hydro"] / 3600**2, res_dag["var_hydro"] / 3600**2, 0.0]
    vt = [res_tree["var_tree"] / 3600**2, res_dag["var_tree"] / 3600**2, 0.0]
    vb = [0.0, res_dag["var_bif_loop"] / 3600**2, 0.0]
    x = np.arange(3)
    w = 0.48
    ax.bar(x[:2], vh[:2], width=w, color=C_TEAL, edgecolor="white", lw=1.0, label=r"$\sigma^2_{\mathrm{hydro}}$ (9.5%)")
    ax.bar(x[:2], vt[:2], width=w, bottom=vh[:2], color=C_NAVY, edgecolor="white", lw=1.0, label=r"$\sigma^2_{\mathrm{tree}}$ (41.9%)")
    ax.bar(x[:2], vb[:2], width=w, bottom=np.array(vh[:2]) + np.array(vt[:2]), color=C_RUST, edgecolor="white", lw=1.0, label=r"$\sigma^2_{\mathrm{bif}}$ (48.6%)")
    ax.bar(x[2], var_pde_d / 3600**2, width=w, color=C_CHAR, edgecolor="white", lw=1.0, label="Green's conv. (0.06% diff.)")
    ax.text(0, res_tree["var_total"] / 3600**2 + 1.8, f"{res_tree['var_total']/3600**2:.1f}", ha="center", fontsize=8.4, fontweight="bold", color=C_CHAR)
    ax.text(1, res_dag["var_total"] / 3600**2 + 1.8, f"{res_dag['var_total']/3600**2:.1f}", ha="center", fontsize=8.4, fontweight="bold", color=C_RUST)
    ax.text(2, var_pde_d / 3600**2 + 1.8, f"{var_pde_d/3600**2:.1f}", ha="center", fontsize=8.4, fontweight="bold", color=C_CHAR)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 92)
    ax.set_ylabel(r"Travel-time variance $\sigma^2$ (hr$^2$)")
    ax.set_title("c   Three-way variance decomposition", loc="left", pad=10)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.2)

    plt.tight_layout()
    out = OUT_DIR / "fig3_variance_decomposition.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)


def make_fig4():
    """Four-panel 1D SWE summary: hydrograph, sill/backwater split, process isolation, and 47-run closure skill."""
    from swe_1d_benchmarks import (
        run_swe, make_uniform_spec, finite_width_split_eq, predict_loop_params
    )

    df_A = pd.read_csv(BASE_DIR / "swe_1d_suite_a.csv")
    df_BC = pd.read_csv(BASE_DIR / "swe_1d_suites_bc.csv")
    df_iso = pd.read_csv(BASE_DIR / "swe_1d_process_isolation.csv")
    df_B = df_BC[df_BC["suite"] == "MultiGeom_VarRough"]
    df_C = df_BC[df_BC["suite"] == "Overbank_Floodplain"]

    L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m = (
        25000.0, 60000.0, 120.0, 75.0, 0.030, 0.048, 3.0e-4, 1.25e-4, 2.2, 2.2
    )
    base_spec = make_uniform_spec(L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m)
    _, _, _, Q_crit = finite_width_split_eq(80.0, W1, n1, S1, W2, n2, S2, z_sill)

    dt = 600.0
    t_hr = np.arange(0.0, 150.0, dt / 3600.0)
    t_sec = t_hr * 3600.0
    Q_base = 80.0

    hyd = {}
    for Qp in (200.0, 3200.0):
        Q_in = Q_base + (Qp - Q_base) * np.exp(-0.5 * (((t_sec - 24.0 * 3600.0) / (4.0 * 3600.0)) ** 2))
        Q_in[0] = Q_base
        Q_tr = run_swe(Q_in, dt, [base_spec] * 3, enable_bif=False)[0]
        Q_bf, _, _, mq, _, _, _, _, _ = run_swe(Q_in, dt, [base_spec] * 3, enable_bif=True)
        hyd[Qp] = (Q_tr, Q_bf, mq)

    Qs = np.linspace(80.0, 3400.0, 150)
    alpha_sill = np.array([
        finite_width_split_eq(Q_base + (q - Q_base) / np.sqrt(2.0), W1, n1, S1, W2, n2, S2, z_sill)[1]
        / max(Q_base + (q - Q_base) / np.sqrt(2.0), 1e-9)
        for q in Qs
    ])
    alpha_eff_4h = np.array([
        predict_loop_params(q, 4.0, Q_base, L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, True)[0]
        for q in Qs
    ])
    alpha_eff_24h = np.array([
        predict_loop_params(q, 24.0, Q_base, L1, L2, W1, W2, n1, n2, S1, S2, z_sill, z2_m, True)[0]
        for q in Qs
    ])

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0), dpi=300, facecolor="white")

    # Panel (a): Coupled Full 1D SWE Outlet Hydrograph
    ax = axes[0, 0]
    Q_tr, Q_bf, mq = hyd[3200.0]
    ex_red = (1.0 - (np.max(Q_bf) - Q_base) / (np.max(Q_tr) - Q_base)) * 100.0
    row_3200 = df_A[(df_A["Qp_in"] == 3200) & (df_A["sigma_in_hr"] == 4) & (df_A["K_loops"] == 3)].iloc[0]
    ax.plot(t_hr, Q_tr, "--", color=C_NAVY, lw=2.2, label=f"Single-threaded SWE ({np.max(Q_tr):.0f} m$^3$ s$^{{-1}}$)")
    ax.plot(t_hr, Q_bf, "-", color=C_RUST, lw=2.6, label=f"Bifurcated Full SWE ({np.max(Q_bf):.0f} m$^3$ s$^{{-1}}$)")
    ax.fill_between(t_hr, Q_bf, Q_base, color=C_RUST, alpha=0.11)
    pk_i = np.argmax(Q_bf)
    y_sh = Q_bf[np.argmin(np.abs(t_hr - 57.5))]
    ax.plot([57.5, 57.5], [0, y_sh + 260], color=C_CHAR, ls=":", lw=1.0, alpha=0.65)
    ax.annotate(
        f"Shaved mainstem crest\n($-{ex_red:.1f}\\%$ excess; $B = {row_3200['B_bimod']:.1f} > B_c$)",
        xy=(t_hr[pk_i], Q_bf[pk_i]), xytext=(37.5, 1740),
        arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.1), fontsize=7.5, color=C_RUST, fontweight="bold"
    )
    ax.annotate(
        f"Detached anabranch shoulder\n& backwater release ({mq:.0f} m$^3$ s$^{{-1}}$)",
        xy=(57.5, y_sh), xytext=(60.0, 980),
        arrowprops=dict(arrowstyle="->", color=C_CHAR, lw=1.0), fontsize=7.3, color=C_CHAR
    )
    ax.set_xlim(20, 102)
    ax.set_ylim(0, 3150)
    ax.set_xlabel("Time $t$ (hr)")
    ax.set_ylabel("Outlet discharge $Q$ (m$^3$ s$^{-1}$)")
    ax.set_title("a   Coupled Full 1D SWE ($Q_{p,\\mathrm{in}} = 3{,}200$, $K=3$)", loc="left", pad=10)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.5)

    ins = ax.inset_axes([0.62, 0.56, 0.35, 0.24])
    Qt2, Qb2, _ = hyd[200.0]
    ins.plot(t_hr, Qt2, "--", color=C_NAVY, lw=1.5)
    ins.plot(t_hr, Qb2, "-", color=C_RUST, lw=1.3)
    ins.set_xlim(22, 68)
    ins.set_title("Sub-sill ($Q_{p,\\mathrm{in}} = 200 < Q_{\\mathrm{crit}}$)", fontsize=6.6, pad=2, color=C_CHAR)
    ins.tick_params(labelsize=6.2)
    ins.grid(True, alpha=0.4)

    # Panel (b): Sill Activation + Storm-Duration-Dependent Backwater Diversion
    ax = axes[0, 1]
    ax.axvspan(0, Q_crit, color="#EDF3F8", alpha=0.85, label="Single-path regime ($Q \\leq Q_{\\mathrm{crit}}$)")
    ax.axvspan(Q_crit, 3500, color="#FDF3EE", alpha=0.65)
    ax.axvline(Q_crit, color=C_RUST, ls=":", lw=1.4)
    ax.plot(Qs, alpha_sill * 100.0, "--", color=C_NAVY, lw=2.1, label=r"Upstream sill split $\alpha(Q_{\mathrm{eff}})$")
    ax.plot(Qs, alpha_eff_24h * 100.0, ":", color=C_TEAL, lw=2.1, label=r"Effective $\alpha_{\mathrm{eff}}$ ($\sigma_{\mathrm{in}} = 24$ hr)")
    ax.plot(Qs, alpha_eff_4h * 100.0, "-", color=C_RUST, lw=2.6, label=r"Effective $\alpha_{\mathrm{eff}}$ ($\sigma_{\mathrm{in}} = 4$ hr, +BW)")
    ax.fill_between(Qs, alpha_sill * 100.0, alpha_eff_4h * 100.0, color=C_RUST, alpha=0.14)
    ax.annotate(f"$Q_{{\\mathrm{{crit}}}} = {Q_crit:.0f}$ m$^3$ s$^{{-1}}$", xy=(Q_crit, 2.2), xytext=(780, 2.2),
                arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.1), fontsize=8.0, color=C_RUST, fontweight="bold", va="center")
    ax.set_xlim(0, 3400)
    ax.set_ylim(-0.5, 29)
    ax.set_xlabel("Peak discharge $Q_{p,\\mathrm{in}}$ (m$^3$ s$^{-1}$)")
    ax.set_ylabel("Effective crest-diverted fraction (%)")
    ax.set_title("b   Sill activation & backwater diversion", loc="left", pad=10)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.5)

    # Panel (c): Physical process-isolation breakdown
    ax = axes[1, 0]
    phys_rows = df_iso.iloc[:4]
    st_labels = [
        "Zero-sill wet split\n(unperched)",
        "Perched sill split\n($z_{\\mathrm{sill}} = 2.2$ m)",
        "+ Dry-bed wetting\nfront detention",
        "+ Bidirectional\nconfluence backwater",
    ]
    reds = phys_rows["excess_reduction_pct"].values
    cols_c = [C_MUTE, C_NAVY, C_OCHR, C_RUST]
    yc = np.arange(len(st_labels))[::-1]
    ax.barh(yc, reds, height=0.56, color=cols_c, alpha=0.90, edgecolor="white", lw=0.9)
    red_an = (1.0 - row_3200["Rp_master"]) * 100.0
    ax.axvline(red_an, color=C_CHAR, ls="--", lw=1.45)
    ax.text(red_an, 3.55, f"Reduced-order closure ({red_an:.1f}%)", ha="center", va="bottom",
            fontsize=7.6, fontweight="bold", color=C_CHAR,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D5DCE2", lw=0.85))
    deltas = ["", "", f" (+{reds[2]-reds[1]:.1f}%)", f" (+{reds[3]-reds[2]:.1f}%)"]
    for y_i, v_i, d_txt in zip(yc, reds, deltas):
        ax.text(v_i + 0.9, y_i, f"{v_i:.1f}%{d_txt}", va="center", ha="left", fontsize=7.9, fontweight="bold", color=C_CHAR)
    ax.set_yticks(yc)
    ax.set_yticklabels(st_labels, fontsize=8.0)
    ax.set_xlim(0, 64)
    ax.set_ylim(-0.6, 4.1)
    ax.set_xlabel("Excess peak reduction $(1 - R_p)$ (%)")
    ax.set_title("c   Physical mechanism attribution ($Q_{p,\\mathrm{in}}=3{,}200$, 4 hr)", loc="left", pad=10)
    ax.grid(True, axis="x", alpha=0.55)

    # Panel (d): 47 Coupled In-Bank Full 1D SWE Runs + 12 Real-USGS Hybrid Runs + 6 Overbank Runs
    ax = axes[1, 1]
    df_Sk = pd.read_csv(BASE_DIR / "swe_1d_skewed_gamma.csv")
    df_Real = pd.read_csv(BASE_DIR / "swe_1d_usgs_grit.csv")
    x_line = np.linspace(0.12, 1.05, 100)
    ax.fill_between(x_line, np.clip(x_line - 0.10, 0.12, 1.05), np.clip(x_line + 0.10, 0.12, 1.05),
                    color="#E6ECEF", alpha=0.75, label="±0.10 reference band")
    ax.plot(x_line, x_line, "--", color=C_CHAR, lw=1.3, label="1:1 agreement")

    df_AB = pd.concat([
        df_A[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]],
        df_B[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]],
    ], ignore_index=True)
    df_ALL = pd.concat([
        df_AB,
        df_Sk[["Rp_pde", "Rp_master", "Rp_disp", "is_bimodal"]],
    ], ignore_index=True)

    m_uni = (~df_A["is_bimodal"].astype(bool))
    m_bi = df_A["is_bimodal"].astype(bool)
    ax.scatter(df_A.loc[m_uni, "Rp_master"], df_A.loc[m_uni, "Rp_pde"],
               s=50, c=C_NAVY, marker="o", edgecolors="white", lw=0.7, zorder=4,
               label=f"Baseline unimodal ($B < B_c$, n = {m_uni.sum()})")
    ax.scatter(df_A.loc[m_bi, "Rp_master"], df_A.loc[m_bi, "Rp_pde"],
               s=56, c=C_RUST, marker="D", edgecolors="white", lw=0.7, zorder=4,
               label=f"Baseline bimodal ($B \\geq B_c$, n = {m_bi.sum()})")
    ax.scatter(df_B["Rp_master"], df_B["Rp_pde"],
               s=50, c=C_OCHR, marker="s", edgecolors=C_CHAR, lw=0.60, zorder=5,
               label=f"Varied geom / $n(x)$ / hetero (n = {len(df_B)})")
    ax.scatter(df_Sk["Rp_master"], df_Sk["Rp_pde"],
               s=58, c=C_PLUM, marker="P", edgecolors="white", lw=0.60, zorder=6,
               label=f"Skewed Gamma waves (n = {len(df_Sk)})")
    ax.scatter(df_Real["Rp_pred"], df_Real["Rp_swe"],
               s=82, c=C_TEAL, marker="*", edgecolors="#153B38", lw=0.45, zorder=7,
               label=f"Observed USGS + GRIT storms (n = {len(df_Real)})")
    ax.scatter(df_C["Rp_master"], df_C["Rp_pde"],
               s=54, fc="none", edgecolors=C_TEAL, marker="^", lw=1.45, zorder=5,
               label=f"Overbank floodplain limit (n = {len(df_C)})")
    r2_var = 1.0 - np.sum((df_ALL["Rp_pde"] - df_ALL["Rp_disp"]) ** 2) / np.sum((df_ALL["Rp_pde"] - df_ALL["Rp_pde"].mean()) ** 2)
    ax.scatter(df_ALL["Rp_disp"], df_ALL["Rp_pde"], s=20, c=C_MUTE, marker="x", alpha=0.58, zorder=2,
               label=f"Variance scaling ($R^2 = {r2_var:.2f}$)")

    r2_47 = 1.0 - np.sum((df_ALL["Rp_pde"] - df_ALL["Rp_master"]) ** 2) / np.sum((df_ALL["Rp_pde"] - df_ALL["Rp_pde"].mean()) ** 2)
    rmse_47 = np.sqrt(np.mean((df_ALL["Rp_pde"] - df_ALL["Rp_master"]) ** 2))
    r2_real = 1.0 - np.sum((df_Real["Rp_swe"] - df_Real["Rp_pred"]) ** 2) / np.sum((df_Real["Rp_swe"] - df_Real["Rp_swe"].mean()) ** 2)
    rmse_real = np.sqrt(np.mean((df_Real["Rp_swe"] - df_Real["Rp_pred"]) ** 2))
    ax.text(0.145, 0.84,
            f"47 in-bank SWE ($\\Delta x=250$ m):\n$R^2 = {r2_47:.3f}$, RMSE $= {rmse_47:.3f}$\n"
            f"12 real-USGS runs: $R^2 = {r2_real:.3f}$, RMSE $= {rmse_real:.3f}$",
            fontsize=6.9, fontweight="bold", color=C_CHAR,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D5DCE2", lw=0.9))
    ax.set_xlim(0.12, 1.05)
    ax.set_ylim(0.12, 1.05)
    ax.set_xlabel("Reduced-order closure $R_{p,\\mathrm{pred}}$")
    ax.set_ylabel("Coupled Full 1D SWE $R_{p,\\mathrm{SWE}}$")
    ax.set_title("d   Predictive skill & overbank limit", loc="left", pad=10)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower right", fontsize=6.05)

    plt.tight_layout(h_pad=2.0, w_pad=2.0)
    out = OUT_DIR / "fig4_nonlinear_backwater_phase.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)
    return t_hr, Q_tr, Q_bf, ex_red, r2_47, len(df_ALL)


def make_figS1_sensitivity():
    """Supporting Information Figure S1: Full 1D SWE vs LInA, Junction Head Losses, and Spatial Mesh Convergence."""
    df_rig = pd.read_csv(BASE_DIR / "swe_1d_suite_d.csv")
    df_iso = pd.read_csv(BASE_DIR / "swe_1d_process_isolation.csv")
    df_A = pd.read_csv(BASE_DIR / "swe_1d_suite_a.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=300, facecolor="white")

    # Panel (a): Full 1D SWE vs Coupled Bates (2010) LInA
    ax = axes[0]
    sub_l = df_rig[df_rig["category"] == "SWE_vs_LInA"].reset_index(drop=True)
    short_names = [
        "Base 450\n(4h, K=3)",
        "Base 3200\n(4h, K=3)",
        "Base 3200\n(24h, K=3)",
        "Base 3200\n(4h, K=10)",
        "SteepGravel\n(3h, K=3)",
        "HighSill\n(4h, K=3)",
    ]
    x = np.arange(len(sub_l))
    w = 0.35
    ax.bar(x - w / 2, sub_l["Rp_swe"], width=w, color=C_NAVY, edgecolor="white", lw=0.8, label="Full 1D SWE (HLL + convective)")
    ax.bar(x + w / 2, sub_l["Rp_alt"], width=w, color=C_RUST, alpha=0.86, edgecolor="white", lw=0.8, label="Coupled Bates LInA")
    for i, row in sub_l.iterrows():
        top = max(row["Rp_swe"], row["Rp_alt"])
        ax.text(i, top + 0.022, f"$\\Delta = {row['delta_Rp']:+.3f}$", ha="center", fontsize=6.8, fontweight="bold", color=C_CHAR)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.0)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Excess peak discharge ratio $R_p$")
    ax.set_title("a   Full 1D SWE vs. local-inertial (LInA)", loc="left", pad=10)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.2)

    # Panel (b): Junction Local Head-Loss K_J (K=3 & K=10) & Entrance Total-Head / Loss Sensitivity
    ax = axes[1]
    sub_kj = df_rig[df_rig["category"] == "Junction_HeadLoss_KJ"]
    sub_en = df_rig[df_rig["category"] == "Entrance_Head_Loss"]

    bar_labels = [
        "Conf. $K_J=0.25$ ($K=3$)",
        "Conf. $K_J=0.50$ ($K=3$)",
        "Conf. $K_J=1.00$ ($K=3$)",
        "Conf. $K_J=0.25$ ($K=10$)",
        "Conf. $K_J=0.50$ ($K=10$)",
        "Conf. $K_J=1.00$ ($K=10$)",
        "Ent. Total Head ($\\xi=0$)",
        "Ent. Loss ($\\xi=0.50$)",
        "Ent. Total Head + $\\xi=0.50$",
    ]
    vals = [
        sub_kj[(sub_kj["K_loops"] == 3) & (sub_kj["case"].str.contains("0.25"))]["delta_Rp"].iloc[0] * 100,
        sub_kj[(sub_kj["K_loops"] == 3) & (sub_kj["case"].str.contains("0.50"))]["delta_Rp"].iloc[0] * 100,
        sub_kj[(sub_kj["K_loops"] == 3) & (sub_kj["case"].str.contains("1.00"))]["delta_Rp"].iloc[0] * 100,
        sub_kj[(sub_kj["K_loops"] == 10) & (sub_kj["case"].str.contains("0.25"))]["delta_Rp"].iloc[0] * 100,
        sub_kj[(sub_kj["K_loops"] == 10) & (sub_kj["case"].str.contains("0.50"))]["delta_Rp"].iloc[0] * 100,
        sub_kj[(sub_kj["K_loops"] == 10) & (sub_kj["case"].str.contains("1.00"))]["delta_Rp"].iloc[0] * 100,
        sub_en[sub_en["case"].str.contains("Total-Head \\(xi=0.0\\)")]["delta_Rp"].iloc[0] * 100,
        sub_en[sub_en["case"].str.contains("WSE \\+ Loss \\(xi=0.50\\)")]["delta_Rp"].iloc[0] * 100,
        sub_en[sub_en["case"].str.contains("Total-Head \\+ Loss")]["delta_Rp"].iloc[0] * 100,
    ]
    cols_b = [C_NAVY] * 3 + [C_TEAL] * 3 + [C_OCHR] * 3
    yb = np.arange(len(bar_labels))[::-1]
    ax.barh(yb, vals, height=0.58, color=cols_b, alpha=0.88, edgecolor="white", lw=0.7)
    ax.axvline(0.0, color=C_CHAR, lw=0.95)
    ax.axvspan(-2.0, 2.0, color="#E6ECEF", alpha=0.45, zorder=0)
    for y_i, v_i in zip(yb, vals):
        ha = "right" if v_i < 0 else "left"
        dx = -0.08 if v_i < 0 else 0.08
        ax.text(v_i + dx, y_i, f"{v_i:+.2f}", va="center", ha=ha, fontsize=7.2, fontweight="bold", color=C_CHAR)
    ax.set_yticks(yb)
    ax.set_yticklabels(bar_labels, fontsize=7.4)
    ax.set_xlim(-2.0, 1.0)
    ax.set_xlabel(r"Peak-ratio shift $\Delta R_p$ (percentage points)")
    ax.set_title("b   Junction & entrance head-loss sensitivity", loc="left", pad=10)
    ax.grid(True, axis="x", alpha=0.55)

    # Panel (c): Spatial Mesh Convergence (dx = 1000, 500, 250 [nominal], 125 m)
    ax = axes[2]
    mesh_sub = df_iso.iloc[3:].copy()
    mesh_rows = pd.concat([
        mesh_sub[mesh_sub["dx_m"] == 1000.0],
        mesh_sub[mesh_sub["dx_m"] == 500.0],
        mesh_sub[mesh_sub["dx_m"] == 250.0],
        mesh_sub[mesh_sub["dx_m"] == 125.0],
    ], ignore_index=True)
    m_labels = ["1,000 m\n(coarse)", "500 m\n(medium)", "250 m\n(nominal)", "125 m\n(2× refined)"]
    reds_m = mesh_rows["excess_reduction_pct"].values
    cols_m = [C_MUTE, C_OCHR, C_RUST, C_TEAL]
    xm = np.arange(len(m_labels))
    ax.bar(xm, reds_m, width=0.52, color=cols_m, alpha=0.90, edgecolor="white", lw=0.9)
    rp_an = df_A[(df_A["Qp_in"] == 3200) & (df_A["sigma_in_hr"] == 4) & (df_A["K_loops"] == 3)]["Rp_master"].iloc[0]
    red_an = (1.0 - rp_an) * 100.0
    ax.axhline(red_an, color=C_CHAR, ls="--", lw=1.45, label=f"Reduced-order closure ({red_an:.1f}%)")
    for x_i, v_i, mq_i in zip(xm, reds_m, mesh_rows["min_Q2_backflow_m3s"].values):
        ax.text(x_i, max(v_i, red_an) + 1.6, f"{v_i:.1f}%\n({mq_i:.0f} m$^3$/s)", ha="center", va="bottom",
                fontsize=6.9, fontweight="bold", color=C_CHAR)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels, fontsize=7.5)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Excess peak reduction $(1 - R_p)$ (%)")
    ax.set_title("c   Spatial mesh convergence ($Q_{p,\\mathrm{in}}=3{,}200$, 4 hr)", loc="left", pad=10)
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.95)

    plt.tight_layout()
    out = OUT_DIR / "figS1_model_sensitivity_and_mesh.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)


def make_fig6_global_grit():
    df = pd.read_csv(BASE_DIR / "grit_inland_corridors.csv")
    df_dem = pd.read_csv(BASE_DIR / "dem_21river_spectrum.csv")

    fig = plt.figure(figsize=(15.8, 5.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 0.95, 1.25], wspace=0.36)

    # Panel (a): Global Map
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor("#EEF4F8")
    land_path = BASE_DIR / "ne_110m_land.geojson"
    if land_path.exists():
        import json
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection
        gj = json.loads(land_path.read_text(encoding="utf-8"))
        patches = []
        for feat in gj.get("features", []):
            geom = feat.get("geometry", {})
            gtype = geom.get("type")
            coords = geom.get("coordinates", [])
            if gtype == "Polygon":
                patches.append(Polygon(coords[0], closed=True))
            elif gtype == "MultiPolygon":
                for poly in coords:
                    patches.append(Polygon(poly[0], closed=True))
        if patches:
            pc = PatchCollection(patches, facecolor="#EAE7E1", edgecolor="#C4C0B8", linewidths=0.45, zorder=1)
            ax.add_collection(pc)
    bg = df[(df["pi_p95_base"] <= 1.0) & np.isfinite(df["lon"])]
    hi = df[(df["pi_p95_base"] > 1.0) & np.isfinite(df["lon"])].sort_values("pi_p95_base")
    ax.scatter(bg["lon"], bg["lat"], s=6, c="#9AA3AC", alpha=0.45, edgecolors="none", zorder=2,
               label=f"Inland basins $\\Pi_{{p95}} \\leq 1$ (n = {len(bg):,})")
    sc = ax.scatter(
        hi["lon"], hi["lat"],
        c=np.log10(hi["pi_p95_base"]),
        s=np.clip(np.sqrt(hi["n_inland_bifs"]) * 6.2, 24, 195),
        cmap="magma_r", alpha=0.90, edgecolors="#1E242B", linewidths=0.45,
        vmin=0.0, vmax=1.4, zorder=3,
        label=f"Inland basins $\\Pi_{{p95}} > 1$ (n = {len(hi):,})"
    )
    cbar = plt.colorbar(sc, ax=ax, fraction=0.028, pad=0.02, extend="max")
    cbar.set_ticks([0.0, 0.4, 0.8, 1.2, 1.4])
    cbar.set_ticklabels(["0.0", "0.4", "0.8", "1.2", "≥1.4"])
    cbar.set_label(r"$\log_{10}(\Pi_{\mathrm{topo,p95}})$ (slope-free)", fontsize=8.0, color=C_CHAR)
    cbar.outline.set_linewidth(0.6)

    label_specs = [
        (109,       "Amazon",             (-30, -15)),
        (170000125, "Ganges–\nBrahmaputra", (54, 4)),
        (570003875, "Yangtze",            (134, 18)),
        (430002096, "Ob",                 (30, 68)),
        (580005302, "Yenisei",            (74, 56)),
        (280000258, "Lena",               (103, 50)),
        (110001033, "Kolyma",             (146, 72)),
        (460000011, "Paraguay–\nParaná",  (-20, -34)),
        (300002629, "Yukon",              (-154, 45)),
        (10000045,  "Amur",               (146, 38)),
        (100000001, "Niger",              (-20, 12)),
        (550003022, "Volga",              (26, 36)),
    ]
    for cid, txt, xytext in label_specs:
        sub = hi[hi["catchment_id"] == cid]
        if len(sub) > 0:
            row = sub.iloc[0]
            ax.annotate(txt, xy=(row["lon"], row["lat"]), xytext=xytext,
                        arrowprops=dict(arrowstyle="-", color="#4A525D", lw=0.75),
                        fontsize=6.9, fontweight="bold", color=C_CHAR,
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

    # Overlay the 10 piedmont / mid-slope / braided corridors in Table 4 with teal diamonds
    pied_df = df_dem[df_dem["regime_group"] == "Piedmont / braided"]
    p_cids = set(pied_df["catchment_id"].astype(int))
    p_rows = df[df["catchment_id"].isin(p_cids)]
    ax.scatter(p_rows["lon"], p_rows["lat"], s=56, c=C_TEAL, marker="D", edgecolors="white", lw=0.75, zorder=5,
               label=f"Mid-slope / braided sample (n = {len(p_rows)})")
    pied_labels = [
        (170000046, "Indus",         (58, 22)),
        (30000300,  "Amu Darya",     (66, 44)),
        (440000393, "Magdalena",     (-108, 12)),
        (590000017, "Zambezi",       (46, -24)),
        (160003475, "Loire /\nRhône", (-28, 44)),
        (130001942, "Fraser",        (-152, 34)),
        (300000854, "Sagavanirktok", (-128, 70)),
        (300006838, "Copper /\nSusitna", (-122, 52)),
    ]
    for cid, txt, xytext in pied_labels:
        sub = p_rows[p_rows["catchment_id"] == cid]
        if len(sub) > 0:
            row = sub.iloc[0]
            ax.annotate(txt, xy=(row["lon"], row["lat"]), xytext=xytext,
                        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.8),
                        fontsize=6.6, fontweight="bold", color=C_TEAL,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    ax.set_xlim(-175, 180)
    ax.set_ylim(-55, 78)
    ax.set_aspect("auto")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(f"a   Global inland corridors ({len(df):,} basins, {df['n_inland_bifs'].sum():,} loops)", loc="left", pad=10)
    ax.grid(True, alpha=0.35, ls=":")
    ax.legend(loc="lower left", fontsize=7.1)

    # Panel (b): Hydraulic Sensitivity Band
    ax = fig.add_subplot(gs[1])
    big = df[df["max_area_km2"] > 50000.0]
    exc = (1.0 - np.arange(1, len(big) + 1) / len(big)) * 100.0
    v_cons = np.maximum(np.sort(big["pi_p95_cons"].values), 1e-3)
    v_base = np.maximum(np.sort(big["pi_p95_base"].values), 1e-3)
    v_steep = np.maximum(np.sort(big["pi_p95_steep"].values), 1e-3)
    ax.fill_betweenx(exc, v_cons, v_steep, color=C_OCHR, alpha=0.20, label="Hydraulic envelope")
    ax.semilogx(v_cons, exc, "--", color=C_NAVY, lw=1.7, label=f"High-D (>1: {(v_cons>1).mean()*100:.1f}%)")
    ax.semilogx(v_base, exc, "-", color=C_RUST, lw=2.4, label=f"Baseline (>1: {(v_base>1).mean()*100:.1f}%)")
    ax.semilogx(v_steep, exc, ":", color=C_TEAL, lw=2.0, label=f"Low-D (>1: {(v_steep>1).mean()*100:.1f}%)")
    ax.axvline(1.0, color="#9AA5B1", ls=":", lw=1.0, alpha=0.75)
    ax.set_xlim(1e-2, 40)
    ax.set_ylim(0, 100)
    ax.set_xlabel(r"Slope-free $\Pi_{\mathrm{topo}}$ (bounded $D$)")
    ax.set_ylabel("Exceedance across large basins (%)")
    ax.set_title(f"b   Slope-free planform screen (n = {len(big)})", loc="left", pad=10)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.9)

    # Panel (c): Log-log Valley-Slope Regime Spectrum across all 21 Real Rivers (S0_DEM vs Unclipped Pi_p95_DEM)
    ax = fig.add_subplot(gs[2])
    uf_m = df_dem["regime_group"] == "Ultra-flat continental"
    pd_m = df_dem["regime_group"] == "Piedmont / braided"

    ax.axvspan(0.01, 0.07, color="#FDF3EE", alpha=0.78, zorder=0)
    ax.axvspan(0.07, 0.70, color="#F4F5F7", alpha=0.72, zorder=0)
    ax.axvspan(0.70, 3.2, color="#EDF6F5", alpha=0.78, zorder=0)
    # Subtle shaded anchor showing Suites A & B 1D SWE verification slope band (0.15–0.60 m/km)
    ax.axvspan(0.15, 0.60, color="#E6EEF5", alpha=0.65, zorder=0)
    ax.axvline(0.07, color="#9AA5B1", ls=":", lw=0.85, zorder=1)
    ax.axvline(0.70, color="#9AA5B1", ls=":", lw=0.85, zorder=1)

    # Empirical log-log slope trend line across all 21 rivers
    lx = np.log10(df_dem["S0_DEM_m_per_km"].values)
    ly = np.log10(df_dem["Pi_p95_DEM_unclipped"].values)
    m_sl, b_ic = np.polyfit(lx, ly, 1)
    r2_tr = float(np.corrcoef(lx, ly)[0, 1] ** 2)
    xs_tr = np.logspace(-1.9, 0.35, 100)
    ax.loglog(xs_tr, 10 ** (m_sl * np.log10(xs_tr) + b_ic), ":", color=C_CHAR, lw=1.25, alpha=0.78,
              label=f"Trend $\\Pi_{{p95}} \\propto S_0^{{{m_sl:.2f}}}$ ($R^2={r2_tr:.2f}$)")

    sizes_uf = 32 + 32 * np.log10(1.0 + df_dem.loc[uf_m, "tau_bif_max_DEM_n032_hr"].values)
    sizes_pd = 42 + 28 * np.log10(1.0 + df_dem.loc[pd_m, "tau_bif_max_DEM_n032_hr"].values)
    ax.scatter(df_dem.loc[uf_m, "S0_DEM_m_per_km"], df_dem.loc[uf_m, "Pi_p95_DEM_unclipped"],
               s=sizes_uf, c=C_RUST, marker="o", edgecolors="white", lw=0.7, zorder=4,
               label="Continental mega-rivers (n = 11)")
    ax.scatter(df_dem.loc[pd_m, "S0_DEM_m_per_km"], df_dem.loc[pd_m, "Pi_p95_DEM_unclipped"],
               s=sizes_pd, c=C_TEAL, marker="D", edgecolors="white", lw=0.7, zorder=5,
               label="Mid-slope / braided (n = 10)")

    # Direct clean labels (river + hotspot tau_max)
    ann_specs = {
        "Amazon":             (0.0161, 0.0038, (0.015, 0.0016), "Amazon (129h)"),
        "Ob":                 (0.0195, 0.0084, (0.0112, 0.0155), "Ob (64h)"),
        "Yangtze":            (0.0245, 0.0073, (0.036, 0.0033), "Yangtze (51h)"),
        "Kolyma":             (0.0256, 0.0229, (0.0115, 0.040), "Kolyma (50h)"),
        "Ganges-Brahmaputra": (0.0625, 0.0297, (0.017, 0.105), "Ganges–Brah. (37h)"),
        "Niger":              (0.1022, 0.0437, (0.088, 0.140), "Niger (12h)"),
        "Magdalena":          (0.0813, 0.0314, (0.115, 0.072), "Magdalena (6h)"),
        "Amu Darya":          (0.1730, 0.0174, (0.125, 0.052), "Amu Darya (3h)"),
        "Loire":              (0.3410, 0.0101, (0.28, 0.0052), "Loire (0.5h)"),
        "Zambezi":            (0.4763, 0.0349, (0.39, 0.0175), "Zambezi (1.2h)"),
        "Rhone":              (0.7890, 0.0612, (0.64, 0.030), "Rhône (0.8h)"),
        "Fraser":             (1.1286, 0.0791, (0.72, 0.155), "Fraser (0.3h)"),
        "Susitna":            (1.5717, 0.1806, (0.42, 0.255), "Susitna (0.6h)"),
        "Sagavanirktok":      (1.8813, 0.2828, (0.42, 0.42), "Sagavanirktok (0.4h)"),
    }
    pied_names = {"Magdalena", "Indus", "Amu Darya", "Loire", "Zambezi", "Rhone", "Fraser", "Copper", "Susitna", "Sagavanirktok"}
    for bname, (x0, y0, (xt, yt), lbl) in ann_specs.items():
        col = C_TEAL if bname in pied_names else C_CHAR
        ax.annotate(lbl, xy=(x0, y0), xytext=(xt, yt),
                    arrowprops=dict(arrowstyle="-", color="#7A8692", lw=0.60),
                    fontsize=5.9, fontweight="bold", color=col)

    ax.text(0.0115, 0.56, "Ultra-flat plains:\ndiffusion + full-loop\nbackwater ($\\tau$: 6–129h)",
            fontsize=5.9, color="#8F2D19", fontweight="bold")
    ax.text(0.28, 0.72, "Mid-slope / SWE band\n($S_0$: 0.15–0.60)",
            fontsize=5.7, color=C_NAVY, fontweight="bold", ha="center")
    ax.text(0.76, 0.58, "Steep braided:\n74× higher $\\Pi_{\\mathrm{topo}}$\n($\\tau$: 0.2–0.8h)",
            fontsize=5.9, color="#1D5C58", fontweight="bold")
    ax.set_xlim(0.010, 3.0)
    ax.set_ylim(0.0012, 1.0)
    ax.set_xlabel(r"First-order DEM valley slope $S_{0,\mathrm{DEM}}$ (m km$^{-1}$)")
    ax.set_ylabel(r"Unclipped loop-closed $\Pi_{\mathrm{topo,p95}}^{\mathrm{DEM}}$")
    ax.set_title("c   21-river continuous slope–dispersion spectrum", loc="left", pad=10)
    ax.grid(True, which="both", alpha=0.40)
    ax.legend(loc="lower right", fontsize=6.0)

    plt.tight_layout()
    out = OUT_DIR / "fig6_global_grit_corridors.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)


def make_graphical_abstract(t_hr, Q_tr, Q_bf, ex_red, r2_inbank, n_inbank):
    """Generate three-panel graphical abstract summarizing mechanism, verification, and global scope."""
    fig = plt.figure(figsize=(13.2, 5.28), dpi=300, facecolor="white")
    fig.text(0.035, 0.90, "Wave splitting and confluence backwater govern flood attenuation in bifurcated rivers",
             fontsize=16.5, fontweight="bold", color="#183245")
    fig.add_artist(plt.Line2D([0.035, 0.965], [0.855, 0.855], color="#D4DFE4", lw=1.4))

    # Left panel: schematic flow loop
    ax1 = fig.add_axes([0.03, 0.08, 0.28, 0.72])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1.text(0.2, 9.2, "Physical mechanism", fontsize=13, fontweight="bold", color="#183245")
    x_in = np.linspace(0.5, 2.2, 30)
    ax1.plot(x_in, np.full_like(x_in, 5.2), color=C_NAVY, lw=9, solid_capstyle="round")
    x_mid = np.linspace(2.2, 7.8, 80)
    y_top = 5.2 + 2.0 * np.sin(np.pi * (x_mid - 2.2) / 5.6)
    y_bot = 5.2 - 1.8 * np.sin(np.pi * (x_mid - 2.2) / 5.6)
    ax1.plot(x_mid, y_top, color=C_NAVY, lw=8.5, solid_capstyle="round")
    ax1.plot(x_mid, y_bot, color=C_RUST, lw=6.0, solid_capstyle="round")
    bw_m = x_mid >= 5.7
    ax1.plot(x_mid[bw_m], y_bot[bw_m], color="#F2C8A2", lw=13.5, alpha=0.72, solid_capstyle="round", zorder=1)
    ax1.plot(x_mid[bw_m], y_bot[bw_m], color=C_RUST, lw=5.5, solid_capstyle="round", zorder=2)
    x_out = np.linspace(7.8, 9.5, 30)
    ax1.plot(x_out, np.full_like(x_out, 5.2), color=C_NAVY, lw=9, solid_capstyle="round")
    ax1.text(1.1, 6.0, "Inflow", fontsize=9.5, color="#4A5A67", ha="center")
    ax1.text(8.8, 6.0, "Outlet", fontsize=9.5, color="#4A5A67", ha="center")
    ax1.text(5.0, 7.8, "Fast mainstem", fontsize=10.5, fontweight="bold", color=C_NAVY, ha="center")
    ax1.text(5.0, 2.5, "Slower anabranch", fontsize=10.5, fontweight="bold", color=C_RUST, ha="center")
    ax1.annotate("Reverse backwater\ndiversion", xy=(6.8, 4.1), xytext=(6.6, 1.65),
                 arrowprops=dict(arrowstyle="->", color="#4A5A67", lw=1.0), fontsize=8.8, color="#4A5A67", ha="center")
    ax1.text(0.2, 0.25, "When lag/duration exceeds $B_c(\\alpha) \\geq 2$,\nwaves split and reverse backwater\nshaves the primary crest.",
             fontsize=8.8, color="#2C3E4C")

    fig.add_artist(plt.Line2D([0.325, 0.325], [0.09, 0.80], color="#D4DFE4", lw=1.2))
    fig.add_artist(plt.Line2D([0.725, 0.725], [0.09, 0.80], color="#D4DFE4", lw=1.2))

    # Middle panel: Coupled Full 1D SWE hydrograph
    ax2 = fig.add_axes([0.38, 0.20, 0.32, 0.50])
    ax2.plot(t_hr, Q_tr, "--", color=C_NAVY, lw=2.3, label="Single-threaded SWE")
    ax2.plot(t_hr, Q_bf, "-", color=C_RUST, lw=2.8, label="Bifurcated Full SWE")
    ax2.fill_between(t_hr, Q_bf, 80.0, color=C_RUST, alpha=0.10)
    ax2.set_xlim(20, 96)
    ax2.set_ylim(0, 3150)
    ax2.set_xlabel("Time (hr)", fontsize=10)
    ax2.set_ylabel("Discharge (m$^3$ s$^{-1}$)", fontsize=10)
    ax2.grid(True, axis="y", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.8)
    fig.text(0.54, 0.76, "Coupled Full 1D Saint-Venant verification", fontsize=11.8, fontweight="bold", color="#183245", ha="center")
    ax2.annotate("Delayed recession\n& backwater release", xy=(52, Q_bf[np.argmin(np.abs(t_hr - 52))]),
                 xytext=(56, 1480), arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.2),
                 fontsize=9.1, fontweight="bold", color=C_RUST)
    fig.text(0.54, 0.06, f"{ex_red:.1f}% lower excess peak | Closure R² = {r2_inbank:.2f} ({n_inbank} in-bank) & 0.87 (12 real-USGS SWE runs)",
             fontsize=8.3, fontweight="bold", color="#183245", ha="center")

    # Right panel: Multi-scale reach
    ax3 = fig.add_axes([0.745, 0.08, 0.23, 0.72])
    ax3.set_xlim(0, 10); ax3.set_ylim(0, 10); ax3.axis("off")
    ax3.text(0.3, 9.2, "Multi-scale scope", fontsize=13, fontweight="bold", color="#183245")
    items = [
        ("67 + 4", "Coupled 1D (250 m) & 2D SWE\n(incl. 12 real-USGS & 10 m 2D)", 7.2),
        ("32,588", "Inland bifurcation loops\nmapped across 1,325 GRIT basins", 4.4),
        ("74×", "Rise in $\\Pi_{\\mathrm{topo}}$ across 21 rivers\n(0.016–1.88 m km$^{-1}$; $\\tau$ up to 129 hr)", 1.6),
    ]
    for big_num, desc, yy in items:
        ax3.text(0.3, yy, big_num, fontsize=18.5, fontweight="bold", color="#183245")
        ax3.text(0.3, yy - 1.25, desc, fontsize=9.2, color="#536773")

    out_png = OUT_DIR / "Graphical_Abstract.png"
    out_pdf = OUT_DIR / "Graphical_Abstract.pdf"
    plt.savefig(out_png, dpi=300, facecolor="white")
    plt.savefig(out_pdf, facecolor="white")
    plt.close()
    print("Saved:", out_png)


if __name__ == "__main__":
    make_fig3()
    t_hr, Q_tr, Q_bf, ex_red, r2_inbank, n_inbank = make_fig4()
    make_figS1_sensitivity()
    make_fig6_global_grit()
    make_graphical_abstract(t_hr, Q_tr, Q_bf, ex_red, r2_inbank, n_inbank)
    print("All data-driven figures saved to", OUT_DIR)

"""
Global inland bifurcated corridor extraction and slope-free screening from
GRIT v0.6 (Global River Topology) with delta-apex truncation.

Requires the GRIT v0.6 global GeoPackage placed at:
  data/grit/GRITv06_segments_simple_GLOBAL_EPSG8857.gpkg

Outputs (written to data/):
  - grit_inland_corridors.csv
  - grit_apex_sensitivity.csv
"""

from pathlib import Path
import time
import sqlite3
import struct
from collections import deque
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from pyproj import Transformer

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
BASE_DIR = ROOT_DIR / "data"
GPKG_GLOBAL = str(BASE_DIR / "grit" / "GRITv06_segments_simple_GLOBAL_EPSG8857.gpkg")

# Three slope-free hydraulic sensitivity regimes using wave celerity c_k = (W/50)^ck_exp [m/s]
REGIMES = [
    ("Conservative (High D)", 0.20, 600.0, 0.50, 2.08),
    ("Baseline (Mid)",        0.30, 300.0, 0.40, 2.08),
    ("Low-Diffusivity",       0.40, 150.0, 0.30, 1.50),
]


def parse_gpkg_point_xy(blob):
    if blob is None or len(blob) < 29:
        return np.nan, np.nan
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    offset = 8 + env_sizes.get(env_ind, 0)
    if len(blob) < offset + 21:
        return np.nan, np.nan
    fmt = "<dd" if blob[offset] == 1 else ">dd"
    return struct.unpack_from(fmt, blob, offset + 5)


def extract_apex_truncated_inland_dag(u_raw, v_raw, L, W, A_out, tau_apex=0.35):
    """Extract strict single-outlet inland reconverging sub-DAG above the Delta Apex."""
    n_segs = len(u_raw)
    all_nodes, inv = np.unique(np.concatenate([u_raw, v_raw]), return_inverse=True)
    N = len(all_nodes)
    u = inv[:n_segs]
    v = inv[n_segs:]

    out_deg = np.bincount(u, minlength=N)
    outlets = np.where(out_deg == 0)[0]
    if len(outlets) == 0:
        return None

    node_area = np.zeros(N)
    np.maximum.at(node_area, v, A_out)
    np.maximum.at(node_area, u, A_out)

    if len(outlets) == 1:
        apex = outlets[0]
        keep_edge = np.ones(n_segs, dtype=bool)
    else:
        rev = [[] for _ in range(N)]
        for idx_e, (ui, vi) in enumerate(zip(u, v)):
            rev[vi].append((ui, idx_e))

        prim_outlet = outlets[np.argmax(node_area[outlets])]
        can_leak = np.zeros(N, dtype=bool)
        q = deque()
        for o in outlets:
            if o != prim_outlet:
                can_leak[o] = True
                q.append(o)
        while q:
            curr = q.popleft()
            for prev, _ in rev[curr]:
                if not can_leak[prev]:
                    can_leak[prev] = True
                    q.append(prev)

        max_basin_A = float(np.max(node_area))
        leak_bifs = np.where(can_leak & (out_deg >= 2) & (node_area >= tau_apex * max_basin_A))[0]
        if len(leak_bifs) > 0:
            apex = leak_bifs[np.argmax(node_area[leak_bifs])]
        else:
            apex = prim_outlet

        reach_apex = np.zeros(N, dtype=bool)
        q_a = deque([apex])
        reach_apex[apex] = True
        while q_a:
            curr = q_a.popleft()
            for prev, _ in rev[curr]:
                if not reach_apex[prev]:
                    reach_apex[prev] = True
                    q_a.append(prev)

        rem_edge = reach_apex[u] & reach_apex[v] & (u != apex)
        if np.sum(rem_edge) < 10:
            return None

        u_sub = u[rem_edge]
        v_sub = v[rem_edge]
        od_sub = np.bincount(u_sub, minlength=N)
        other_outs = np.where(reach_apex & (od_sub == 0) & (np.arange(N) != apex))[0]
        if len(other_outs) > 0:
            rev_sub = [[] for _ in range(N)]
            for ui, vi in zip(u_sub, v_sub):
                rev_sub[vi].append(ui)
            bad = np.zeros(N, dtype=bool)
            qb = deque(other_outs.tolist())
            for o in other_outs:
                bad[o] = True
            while qb:
                curr = qb.popleft()
                for prev in rev_sub[curr]:
                    if not bad[prev]:
                        bad[prev] = True
                        qb.append(prev)
            keep_edge = rem_edge & (~bad[u]) & (~bad[v])
        else:
            keep_edge = rem_edge

    if np.sum(keep_edge) < 10:
        return None

    u_f = u_raw[keep_edge]
    v_f = v_raw[keep_edge]
    L_f = L[keep_edge]
    W_f = W[keep_edge]
    A_f = A_out[keep_edge]
    nodes_f, inv_f = np.unique(np.concatenate([u_f, v_f]), return_inverse=True)
    Nf = len(nodes_f)
    uf = inv_f[:len(u_f)].astype(np.int32)
    vf = inv_f[len(u_f):].astype(np.int32)
    odf = np.bincount(uf, minlength=Nf)
    outs_f = np.where(odf == 0)[0]
    if len(outs_f) != 1:
        return None
    n_bifs = int(np.sum(odf >= 2))
    if n_bifs == 0:
        return None
    return nodes_f, uf, vf, L_f, W_f, A_f, Nf, n_bifs, int(nodes_f[outs_f[0]]), (len(outlets) > 1)


def solve_corridor_regime(u, v, L, W, N, ck_exp, D_base, D_exp, split_exp):
    """Solve absorbing Markov variance decomposition using wave celerity c_k."""
    ck = np.clip(1.0 * ((W / 50.0) ** ck_exp), 0.35, 2.5)
    D_hyd = np.clip(D_base * ((W / 50.0) ** D_exp), 50.0, 2500.0)
    mu_e = L / ck
    var_e = 2.0 * D_hyd * L / (ck ** 3)

    raw_wt = W ** split_exp
    out_sum = np.bincount(u, weights=raw_wt, minlength=N)
    probs = raw_wt / np.maximum(out_sum[u], 1e-12)

    P = sparse.csr_matrix((probs, (u, v)), shape=(N, N))
    ImP = sparse.eye(N, format="csr") - P
    b1 = np.bincount(u, weights=probs * mu_e, minlength=N)
    vh_loc = np.bincount(u, weights=probs * var_e, minlength=N)

    try:
        m1 = spsolve(ImP, b1)
    except Exception:
        return None
    if not np.all(np.isfinite(m1)) or np.any(m1 < -1e-6):
        return None

    diff = (mu_e + m1[v]) - m1[u]
    delta_bif = np.bincount(u, weights=probs * (diff ** 2), minlength=N)

    v_hydro = spsolve(ImP, vh_loc)
    v_bif = spsolve(ImP, delta_bif)

    # Whole-basin uniform source statistics (excluding outlet node)
    non_out = np.bincount(u, minlength=N) > 0
    m1_bar = float(np.mean(m1[non_out]))
    var_tree_wb = float(np.mean((m1[non_out] - m1_bar) ** 2))
    var_bif_wb = float(np.mean(v_bif[non_out]))
    var_hyd_wb = float(np.mean(v_hydro[non_out]))
    wb_tot = var_tree_wb + var_bif_wb + var_hyd_wb
    wb_bif_share = var_bif_wb / max(wb_tot, 1e-12)
    tree_to_bif = var_tree_wb / max(var_bif_wb, 1e-12)

    active = (v_hydro > 1e-6) & (v_bif > 0.0)
    if not np.any(active):
        return 0.0, 0.0, 0.0, 0.0, 0.0, wb_bif_share, tree_to_bif
    pi_nodes = v_bif[active] / v_hydro[active]
    tau_hr = np.sqrt(v_bif[active]) / 3600.0
    return (
        float(np.mean(pi_nodes > 1.0)) * 100.0,
        float(np.percentile(pi_nodes, 95)),
        float(np.max(pi_nodes)),
        float(np.percentile(tau_hr, 95)),
        float(np.max(tau_hr)),
        wb_bif_share,
        tree_to_bif,
    )


def main():
    t0 = time.perf_counter()
    print("Loading GRIT v0.6 global network for delta-apex screening...")
    con = sqlite3.connect(GPKG_GLOBAL)
    df = pd.read_sql_query("""
        SELECT catchment_id, upstream_node_id, downstream_node_id,
               COALESCE(width_adjusted, 30.0) AS W,
               COALESCE(length_adjusted, length, 100.0) AS L,
               COALESCE(drainage_area_out, 1.0) AS A_out,
               name, domain
        FROM lines
        WHERE cycle = 0
        ORDER BY catchment_id
    """, con)

    cids = df["catchment_id"].values
    u_all = df["upstream_node_id"].values
    v_all = df["downstream_node_id"].values
    L_all = np.maximum(df["L"].values.astype(float), 30.0)
    W_all = np.maximum(df["W"].values.astype(float), 5.0)
    A_all = np.maximum(df["A_out"].values.astype(float), 1.0)
    names_all = df["name"].values
    dom_all = df["domain"].values

    splits = np.flatnonzero(np.diff(cids)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(cids)]])

    n_total_basins = len(starts)
    n_lt10 = 0
    n_pure_tree = 0
    n_coastal_splinter = 0

    rows = []
    for s, e in zip(starts, ends):
        if e - s < 10:
            n_lt10 += 1
            continue
        # Check if pure tree before apex truncation
        u_s, v_s = u_all[s:e], v_all[s:e]
        nodes_s, inv_s = np.unique(np.concatenate([u_s, v_s]), return_inverse=True)
        od_s = np.bincount(inv_s[:len(u_s)], minlength=len(nodes_s))
        if np.sum(od_s >= 2) == 0:
            n_pure_tree += 1
            continue

        sub = extract_apex_truncated_inland_dag(
            u_s, v_s, L_all[s:e], W_all[s:e], A_all[s:e], tau_apex=0.35
        )
        if sub is None:
            n_coastal_splinter += 1
            continue
        nodes_f, u, v, L, W, A_out, N, n_bifs, apex_nid, was_delta = sub

        reg_out = {}
        ok = True
        for rname, cke, Db, De, se in REGIMES:
            res = solve_corridor_regime(u, v, L, W, N, cke, Db, De, se)
            if res is None:
                ok = False
                break
            reg_out[rname] = res
        if not ok:
            continue

        rname_str = "Unnamed"
        for nm in names_all[s:e]:
            if nm is not None and isinstance(nm, str) and len(nm) > 0:
                rname_str = nm
                break

        rows.append({
            "catchment_id": int(cids[s]),
            "apex_node_id": apex_nid,
            "was_delta_truncated": was_delta,
            "domain": str(dom_all[s]),
            "river_name": rname_str,
            "n_inland_bifs": n_bifs,
            "max_area_km2": float(np.max(A_out)),
            "pi_p95_cons": reg_out["Conservative (High D)"][1],
            "pi_p95_base": reg_out["Baseline (Mid)"][1],
            "pi_p95_steep": reg_out["Low-Diffusivity"][1],
            "pi_max_base": reg_out["Baseline (Mid)"][2],
            "tau_bif_p95_base_hr": reg_out["Baseline (Mid)"][3],
            "tau_bif_max_base_hr": reg_out["Baseline (Mid)"][4],
            "pct_nodes_gt1_base": reg_out["Baseline (Mid)"][0],
            "pct_nodes_gt1_steep": reg_out["Low-Diffusivity"][0],
            "wb_bif_share_base": reg_out["Baseline (Mid)"][5],
            "wb_tree_to_bif_base": reg_out["Baseline (Mid)"][6],
        })

    elapsed_solve = time.perf_counter() - t0
    df_res = pd.DataFrame(rows).sort_values("pi_p95_base", ascending=False)
    print(f"Basin accounting (total {n_total_basins:,}): <10 segs={n_lt10:,}, pure trees={n_pure_tree:,}, "
          f"coastal splinters={n_coastal_splinter:,}, retained inland={len(df_res):,} ({df_res['n_inland_bifs'].sum():,} loops) in {elapsed_solve:.2f} s")

    # Fetch coordinates of apex outlet nodes
    rep_ids = set(df_res["apex_node_id"].tolist())
    cur = con.cursor()
    node_xy = {}
    for gid, geom in cur.execute("SELECT global_id, geom FROM nodes"):
        if gid in rep_ids:
            node_xy[gid] = parse_gpkg_point_xy(geom)
    con.close()

    xs = np.array([node_xy.get(nid, (np.nan, np.nan))[0] for nid in df_res["apex_node_id"]])
    ys = np.array([node_xy.get(nid, (np.nan, np.nan))[1] for nid in df_res["apex_node_id"]])
    transformer = Transformer.from_crs("EPSG:8857", "EPSG:4326", always_xy=True)
    lons, lats = transformer.transform(xs, ys)
    df_res["lon"] = lons
    df_res["lat"] = lats

    csv_out = str(BASE_DIR / "grit_inland_corridors.csv")
    df_res.to_csv(csv_out, index=False)

    big = df_res[df_res["max_area_km2"] > 50000.0]
    print(f"Large basins (>5e4 km2, n={len(big)}): Pi_p95 > 1: "
          f"Cons={(big['pi_p95_cons']>1).mean()*100:.1f}%, Base={(big['pi_p95_base']>1).mean()*100:.1f}%, "
          f"LowD={(big['pi_p95_steep']>1).mean()*100:.1f}%")
    print(f"All inland basins with Baseline Pi_p95 > 1: n={(df_res['pi_p95_base']>1).sum()}")

    # Whole-basin scale separation on mega-basins (A > 5e5 km2)
    mega = df_res[df_res["max_area_km2"] > 5e5]
    print(f"Whole-basin scale separation (A > 5e5 km2, n={len(mega)}): "
          f"median tree/bif={mega['wb_tree_to_bif_base'].median():.0f}x "
          f"(IQR {mega['wb_tree_to_bif_base'].quantile(0.25):.0f}x-{mega['wb_tree_to_bif_base'].quantile(0.75):.0f}x), "
          f"median whole-basin loop share={mega['wb_bif_share_base'].median()*100:.4f}%")

    # tau_apex sensitivity sweep for SI Text S2
    sens_rows = []
    for tau_a in [0.20, 0.35, 0.50, 0.70]:
        nb_tot = 0
        n_bas = 0
        for s, e in zip(starts, ends):
            if e - s < 10:
                continue
            sub = extract_apex_truncated_inland_dag(
                u_all[s:e], v_all[s:e], L_all[s:e], W_all[s:e], A_all[s:e], tau_apex=tau_a
            )
            if sub is not None:
                n_bas += 1
                nb_tot += sub[7]
        sens_rows.append({"tau_apex": tau_a, "n_inland_basins": n_bas, "n_inland_loops": nb_tot})
        print(f"  Sensitivity tau_apex={tau_a:.2f}: basins={n_bas:,}, loops={nb_tot:,}")
    pd.DataFrame(sens_rows).to_csv(BASE_DIR / "grit_apex_sensitivity.csv", index=False)
    print(f"Saved: {csv_out} and data/grit_apex_sensitivity.csv")


if __name__ == "__main__":
    main()

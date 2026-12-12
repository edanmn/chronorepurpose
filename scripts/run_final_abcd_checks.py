import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from statsmodels.stats.multitest import multipletests

from build_s_verified_and_audit_cases import load_strict_window
from run_comprehensive_ismb_audit import NON_THERAPEUTIC_ROLES
from run_s_verified_and_final_checks import get_ranks, train_distmult, train_rgcn
from run_window2_and_stats_update import W2_NON_THERAPEUTIC

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)


def finite_boot_2sided(vals: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    cl_idx = [np.where(cluster_ids == c)[0] for c in uniq]
    n_c = len(uniq)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cl_idx[c] for c in chosen])
        boots[b] = np.mean(vals[idx])
    mean_v = float(np.mean(vals))
    c_neg = int(np.sum(boots <= 0.0))
    c_pos = int(np.sum(boots >= 0.0))
    c = min(c_neg, c_pos)
    # Phipson & Smyth (2010) finite-resampling correction: min(1.0, 2*(c+1)/(B+1))
    p_exact = min(1.0, 2.0 * (c + 1) / (n_boot + 1))
    return (
        round(mean_v, 4),
        [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        p_exact,
    )


def validate_provenance_reconstruction():
    results = {}
    for rel, win_t0 in [("23.02", "21.04"), ("25.03", "23.02")]:
        as_df = pd.read_parquet(DATA_DIR / f"{rel}_assoc_ds.parquet")
        kd_df = pd.read_parquet(DATA_DIR / f"{rel}_kd_meta.parquet")
        actual_chembl = set(zip(as_df[as_df["datasourceId"] == "chembl"]["targetId"],
                                as_df[as_df["datasourceId"] == "chembl"]["diseaseId"]))
        non_chembl = set(zip(as_df[as_df["datasourceId"] != "chembl"]["targetId"],
                             as_df[as_df["datasourceId"] != "chembl"]["diseaseId"]))
        recon_chembl = set(zip(kd_df["targetId"], kd_df["diseaseId"]))
        inter = actual_chembl & recon_chembl
        prec = len(inter) / max(len(recon_chembl), 1)
        rec = len(inter) / max(len(actual_chembl), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)

        # Check the removed DirectCirc edges in this window
        _, kd_t1, _, strict_p34, _ = load_strict_window(win_t0, rel)
        idx_strict = pd.MultiIndex.from_tuples(strict_p34, names=["drugId", "diseaseId"])
        kd_held = kd_t1[kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
        kd_other = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
        ts_g3 = set(zip(as_df["targetId"], as_df["diseaseId"]))
        ts_g3m = non_chembl | set(zip(kd_other["targetId"], kd_other["diseaseId"]))
        removed = ts_g3 - ts_g3m
        in_actual_chembl = len(removed & actual_chembl)
        in_non_chembl = len(removed & non_chembl)

        # Sample 5 removed edges with drug/target/disease info
        dis_df = pd.read_parquet(DATA_DIR / "25.03_disease.parquet")
        tgt_df = pd.read_parquet(DATA_DIR / "25.03_target.parquet")
        dis_nm = dict(zip(dis_df["id"], dis_df["name"]))
        tgt_sym = dict(zip(tgt_df["id"], tgt_df["approvedSymbol"]))
        sample_edges = []
        for t, s in sorted(removed)[:10]:
            sub = kd_held[(kd_held["targetId"] == t) & (kd_held["diseaseId"] == s)]
            if len(sub) > 0:
                row = sub.iloc[0]
                sample_edges.append({
                    "drug": str(row["prefName"]),
                    "target": str(tgt_sym.get(t, t)),
                    "disease": str(dis_nm.get(s, s)),
                    "in_actual_chembl": (t, s) in actual_chembl,
                    "in_non_chembl": (t, s) in non_chembl,
                })
            if len(sample_edges) >= 5:
                break

        results[f"{win_t0}->{rel}"] = {
            "reconstructed_chembl_pairs": len(recon_chembl),
            "actual_chembl_pairs": len(actual_chembl),
            "intersection": len(inter),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "unmatched_reconstructed": len(recon_chembl - actual_chembl),
            "unmatched_actual": len(actual_chembl - recon_chembl),
            "removed_DirectCirc_edges": len(removed),
            "removed_in_actual_chembl": in_actual_chembl,
            "removed_in_non_chembl": in_non_chembl,
            "sample_removed_edges": sample_edges,
        }
    return results


def quick_histgb_ranks(dt_e, ts_e, train_pos, pos_eval, known_pos, nD, nT, nS):
    r_dt, c_dt = zip(*dt_e)
    DT = sparse.csr_matrix((np.ones(len(dt_e), dtype=np.float32), (r_dt, c_dt)), shape=(nD, nT))
    r_ts, c_ts = zip(*ts_e)
    TS = sparse.csr_matrix((np.ones(len(ts_e), dtype=np.float32), (r_ts, c_ts)), shape=(nT, nS))
    M2 = (DT @ TS).tocsc()
    td = np.asarray(DT.sum(axis=0)).ravel() + np.asarray(TS.sum(axis=1)).ravel()
    Mra = (DT @ sparse.diags(np.where(td > 0, 1.0 / np.maximum(td, 1.0), 0.0).astype(np.float32)) @ TS).tocsc()
    dd, sd = np.asarray(DT.sum(axis=1)).ravel().astype(np.float32), np.asarray(TS.sum(axis=0)).ravel().astype(np.float32)
    id_ = np.where(dd > 0, 1.0 / np.sqrt(np.maximum(dd, 1.0)), 0.0).astype(np.float32)
    is_ = np.where(sd > 0, 1.0 / np.sqrt(np.maximum(sd, 1.0)), 0.0).astype(np.float32)
    emb = TruncatedSVD(n_components=32, random_state=42).fit_transform(sparse.vstack([DT, TS.T]).tocsr()).astype(np.float32)
    eDn = emb[:nD] / np.maximum(np.linalg.norm(emb[:nD], axis=1, keepdims=True), 1e-8)
    eSn = emb[nD:] / np.maximum(np.linalg.norm(emb[nD:], axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(42)
    tps = set(train_pos)
    tneg = []
    while len(tneg) < len(train_pos) * 3:
        for d, s in zip(rng.integers(0, nD, size=len(train_pos)), rng.integers(0, nS, size=len(train_pos))):
            if (int(d), int(s)) not in tps:
                tneg.append((int(d), int(s)))
                if len(tneg) >= len(train_pos) * 3:
                    break
    def fp(ps):
        ds, ss = np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
        f2, fra = np.asarray(M2[ds, ss]).ravel(), np.asarray(Mra[ds, ss]).ravel()
        return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * id_[ds] * is_[ss], np.sum(eDn[ds] * eSn[ss], axis=1), np.log1p(dd[ds]), np.log1p(sd[ss])])
    def fd(s):
        f2, fra = M2[:, s].toarray().ravel(), Mra[:, s].toarray().ravel()
        return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * id_ * is_[s], eDn @ eSn[s], np.log1p(dd), np.full(nD, np.log1p(sd[s]), dtype=np.float32)])
    gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(fp(train_pos + tneg), np.array([1] * len(train_pos) + [0] * len(tneg)))
    return get_ranks(pos_eval, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)


def main():
    print("1. Validating Algorithm 1 Provenance Reconstruction...")
    prov_val = validate_provenance_reconstruction()

    print("2. Computing Window 2 Direct Differences (G0, G3m, G3) + Holm via statsmodels...")
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("23.02", "25.03")
    as_t1 = pd.read_parquet(DATA_DIR / "25.03_assoc_ds.parquet")
    sv2 = json.load(open(DATA_DIR / "s_verified_23_25.json"))
    ver_list = [(x[0], x[1]) for x in sv2["verified_pairs"]]
    ther_mask = np.array([W2_NON_THERAPEUTIC.get(i, "therapeutic") == "therapeutic" for i in range(len(ver_list))], dtype=bool)

    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map, t_map, s_map = {x: i for i, x in enumerate(cand_drugs)}, {x: i for i, x in enumerate(all_targets)}, {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_ver = [(d_map[d], s_map[s]) for d, s in ver_list]
    known_pos = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_pos.setdefault(s_map[s], set()).add(d_map[d])

    dt_t0 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t0["drugId"], kd_t0["targetId"])})
    dt_t1 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t1["drugId"], kd_t1["targetId"]) if d in d_map})
    def map_ts(ps): return sorted({(t_map[t], s_map[s]) for t, s in ps if t in t_map and s in s_map})
    ts_g0 = map_ts(set(zip(as_t0[as_t0["datasourceId"] != "chembl"]["targetId"], as_t0[as_t0["datasourceId"] != "chembl"]["diseaseId"])))
    ts_g1 = map_ts(set(zip(as_t1[as_t1["datasourceId"] != "chembl"]["targetId"], as_t1[as_t1["datasourceId"] != "chembl"]["diseaseId"])))
    ts_g3 = map_ts(set(zip(as_t1["targetId"], as_t1["diseaseId"])))
    idx_strict = pd.MultiIndex.from_tuples(strict_p34, names=["drugId", "diseaseId"])
    kd_other = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    ts_g3m = sorted(set(ts_g1) | set(map_ts(set(zip(kd_other["targetId"], kd_other["diseaseId"])))))
    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    gb_g0 = 1.0 / quick_histgb_ranks(dt_t0, ts_g0, train_pos, pos_ver, known_pos, nD, nT, nS)
    gb_g3m = 1.0 / quick_histgb_ranks(dt_t1, ts_g3m, train_pos, pos_ver, known_pos, nD, nT, nS)
    gb_g3 = 1.0 / quick_histgb_ranks(dt_t1, ts_g3, train_pos, pos_ver, known_pos, nD, nT, nS)

    dm_v, rg_v = {e: [] for e in ("G0", "G3m", "G3")}, {e: [] for e in ("G0", "G3m", "G3")}
    for seed in [42, 43, 44]:
        for ename, dt_e, ts_e in [("G0", dt_t0, ts_g0), ("G3m", dt_t1, ts_g3m), ("G3", dt_t1, ts_g3)]:
            dm = train_distmult(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            dm_v[ename].append(1.0 / get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos))
            rg, adjs = train_rgcn(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            with torch.no_grad():
                hD, hS = rg.encode(*adjs)
            rg_v[ename].append(1.0 / get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos))

    d_v = np.array([d for d, _ in pos_ver])
    s_v = np.array([s for _, s in pos_ver])
    nct_v = np.array([x[3][0] if x[3] else f"{x[0]}_{x[1]}" for x in sv2["verified_pairs"]])

    w2_full = {}
    for clbl, mask in [("S_verified", np.ones(len(ver_list), dtype=bool)), ("S_therapeutic", ther_mask)]:
        w2_full[clbl] = {}
        dm_e = {e: np.mean(dm_v[e], axis=0)[mask] for e in ("G0", "G3m", "G3")}
        rg_e = {e: np.mean(rg_v[e], axis=0)[mask] for e in ("G0", "G3m", "G3")}
        for cname, b_e in [("HistGB_vs_DistMult", dm_e), ("HistGB_vs_HeteroRGCN", rg_e)]:
            diff_g0 = gb_g0[mask] - b_e["G0"]
            diff_g3m = gb_g3m[mask] - b_e["G3m"]
            diff_g3 = gb_g3[mask] - b_e["G3"]
            d_circ = diff_g3 - diff_g3m
            w2_full[clbl][cname] = {}
            for kname, arr in [("Diff_G0", diff_g0), ("Diff_G3m", diff_g3m), ("Diff_G3", diff_g3), ("Delta_circ", d_circ)]:
                est, cid, pd_ = finite_boot_2sided(arr, d_v[mask])
                _, cis, ps_ = finite_boot_2sided(arr, s_v[mask])
                _, cit, pt_ = finite_boot_2sided(arr, nct_v[mask])
                w2_full[clbl][cname][kname] = {
                    "est": est,
                    "Drug_CI": cid, "Drug_p_raw": pd_,
                    "Dis_CI": cis, "Dis_p_raw": ps_,
                    "Trial_CI": cit, "Trial_p_raw": pt_,
                }
        # Apply statsmodels Holm adjustment across the 2 contrasts for each metric & cluster type
        for kname in ("Diff_G0", "Diff_G3m", "Diff_G3", "Delta_circ"):
            for pkey, hkey in [("Drug_p_raw", "Drug_p_holm"), ("Dis_p_raw", "Dis_p_holm"), ("Trial_p_raw", "Trial_p_holm")]:
                pvals = [w2_full[clbl]["HistGB_vs_DistMult"][kname][pkey], w2_full[clbl]["HistGB_vs_HeteroRGCN"][kname][pkey]]
                _, padj, _, _ = multipletests(pvals, method="holm")
                w2_full[clbl]["HistGB_vs_DistMult"][kname][hkey] = round(float(padj[0]), 4)
                w2_full[clbl]["HistGB_vs_HeteroRGCN"][kname][hkey] = round(float(padj[1]), 4)
                w2_full[clbl]["HistGB_vs_DistMult"][kname][pkey] = round(float(pvals[0]), 4)
                w2_full[clbl]["HistGB_vs_HeteroRGCN"][kname][pkey] = round(float(pvals[1]), 4)

    out = {"provenance_reconstruction_validation": prov_val, "W2_direct_and_holm_stats": w2_full}
    with open(DATA_DIR / "final_abcd_validation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

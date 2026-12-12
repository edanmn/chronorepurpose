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
from run_clinical_agreement_and_sensitivity import independent_rule_classifier
from run_s_verified_and_final_checks import get_ranks, train_distmult, train_rgcn
from run_window2_and_stats_update import W2_NON_THERAPEUTIC

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)


def finite_boot(vals: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    cl_idx = [np.where(cluster_ids == c)[0] for c in uniq]
    n_c = len(uniq)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cl_idx[c] for c in chosen])
        boots[b] = np.mean(vals[idx])
    c_opp = int(min(np.sum(boots <= 0.0), np.sum(boots >= 0.0)))
    p_raw = min(1.0, 2.0 * (c_opp + 1) / (n_boot + 1))
    return (
        round(float(np.mean(vals)), 4),
        [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        p_raw,
    )


def main():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("23.02", "25.03")
    as_t1 = pd.read_parquet(DATA_DIR / "25.03_assoc_ds.parquet")
    sv2 = json.load(open(DATA_DIR / "s_verified_23_25.json"))
    ver_list = [(x[0], x[1]) for x in sv2["verified_pairs"]]
    nct_info = sv2["nct_info"]

    manual_bin = np.array([1 if W2_NON_THERAPEUTIC.get(i, "therapeutic") == "therapeutic" else 0 for i in range(len(ver_list))])
    rule_bin = np.array([
        1 if independent_rule_classifier(" | ".join(nct_info.get(n, {}).get("title", "") for n in x[3]), x[3]) == "therapeutic" else 0
        for x in sv2["verified_pairs"]
    ])
    cons_mask = (manual_bin == 1) & (rule_bin == 1)
    incl_mask = (manual_bin == 1) | (rule_bin == 1)
    print(f"W2 masks: Primary={manual_bin.sum()}, Consensus={cons_mask.sum()}, Inclusive={incl_mask.sum()}")

    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_ver = [(d_map[d], s_map[s]) for d, s in ver_list]
    known_pos = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_pos.setdefault(s_map[s], set()).add(d_map[d])

    dt_t0 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t0["drugId"], kd_t0["targetId"])})
    dt_t1 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t1["drugId"], kd_t1["targetId"]) if d in d_map})

    def map_ts(pairs):
        return sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})

    ts_g0 = map_ts(set(zip(as_t0[as_t0["datasourceId"] != "chembl"]["targetId"], as_t0[as_t0["datasourceId"] != "chembl"]["diseaseId"])))
    ts_g1 = map_ts(set(zip(as_t1[as_t1["datasourceId"] != "chembl"]["targetId"], as_t1[as_t1["datasourceId"] != "chembl"]["diseaseId"])))
    ts_g3 = map_ts(set(zip(as_t1["targetId"], as_t1["diseaseId"])))
    idx_strict = pd.MultiIndex.from_tuples(strict_p34, names=["drugId", "diseaseId"])
    kd_other = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    ts_g3m = sorted(set(ts_g1) | set(map_ts(set(zip(kd_other["targetId"], kd_other["diseaseId"])))))
    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    def get_gb_rr(dt_e, ts_e):
        r_dt, c_dt = zip(*dt_e)
        DT = sparse.csr_matrix((np.ones(len(dt_e), dtype=np.float32), (r_dt, c_dt)), shape=(nD, nT))
        r_ts, c_ts = zip(*ts_e)
        TS = sparse.csr_matrix((np.ones(len(ts_e), dtype=np.float32), (r_ts, c_ts)), shape=(nT, nS))
        M_2hop = (DT @ TS).tocsc()
        t_deg = np.asarray(DT.sum(axis=0)).ravel() + np.asarray(TS.sum(axis=1)).ravel()
        inv_deg = np.where(t_deg > 0, 1.0 / np.maximum(t_deg, 1.0), 0.0).astype(np.float32)
        M_ra = (DT @ sparse.diags(inv_deg) @ TS).tocsc()
        d_deg = np.asarray(DT.sum(axis=1)).ravel().astype(np.float32)
        s_deg = np.asarray(TS.sum(axis=0)).ravel().astype(np.float32)
        inv_d = np.where(d_deg > 0, 1.0 / np.sqrt(np.maximum(d_deg, 1.0)), 0.0).astype(np.float32)
        inv_s = np.where(s_deg > 0, 1.0 / np.sqrt(np.maximum(s_deg, 1.0)), 0.0).astype(np.float32)
        svd = TruncatedSVD(n_components=32, random_state=42)
        emb = svd.fit_transform(sparse.vstack([DT, TS.T]).tocsr()).astype(np.float32)
        emb_D, emb_S = emb[:nD], emb[nD:]
        emb_D_n = emb_D / np.maximum(np.linalg.norm(emb_D, axis=1, keepdims=True), 1e-8)
        emb_S_n = emb_S / np.maximum(np.linalg.norm(emb_S, axis=1, keepdims=True), 1e-8)
        rng = np.random.default_rng(42)
        tps = set(train_pos)
        tneg = []
        while len(tneg) < len(train_pos) * 3:
            ds = rng.integers(0, nD, size=len(train_pos))
            ss = rng.integers(0, nS, size=len(train_pos))
            for d, s in zip(ds, ss):
                if (int(d), int(s)) not in tps:
                    tneg.append((int(d), int(s)))
                    if len(tneg) >= len(train_pos) * 3:
                        break
        tp_all = train_pos + tneg
        y = np.array([1] * len(train_pos) + [0] * len(tneg))
        ds_a = np.array([p[0] for p in tp_all])
        ss_a = np.array([p[1] for p in tp_all])
        f2_a = np.asarray(M_2hop[ds_a, ss_a]).ravel()
        fra_a = np.asarray(M_ra[ds_a, ss_a]).ravel()
        X_tr = np.column_stack([np.log1p(f2_a), np.log1p(fra_a), f2_a * inv_d[ds_a] * inv_s[ss_a], np.sum(emb_D_n[ds_a] * emb_S_n[ss_a], axis=1), np.log1p(d_deg[ds_a]), np.log1p(s_deg[ss_a])])
        gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(X_tr, y)
        def fd(s):
            f2 = M_2hop[:, s].toarray().ravel()
            fra = M_ra[:, s].toarray().ravel()
            return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * inv_d * inv_s[s], emb_D_n @ emb_S_n[s], np.log1p(d_deg), np.full(nD, np.log1p(s_deg[s]), dtype=np.float32)])
        return 1.0 / get_ranks(pos_ver, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)

    gb_rr = {"G0": get_gb_rr(dt_t0, ts_g0), "G3m": get_gb_rr(dt_t1, ts_g3m), "G3": get_gb_rr(dt_t1, ts_g3)}
    dm_seeds = {e: [] for e in ("G0", "G3m", "G3")}
    rg_seeds = {e: [] for e in ("G0", "G3m", "G3")}
    for seed in [42, 43, 44]:
        for ename, dt_e, ts_e in [("G0", dt_t0, ts_g0), ("G3m", dt_t1, ts_g3m), ("G3", dt_t1, ts_g3)]:
            dm = train_distmult(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            dm_seeds[ename].append(1.0 / get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos))
            rg, adjs = train_rgcn(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            with torch.no_grad():
                hD, hS = rg.encode(*adjs)
            rg_seeds[ename].append(1.0 / get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos))

    dm_rr = {e: np.mean(dm_seeds[e], axis=0) for e in ("G0", "G3m", "G3")}
    rg_rr = {e: np.mean(rg_seeds[e], axis=0) for e in ("G0", "G3m", "G3")}
    d_v = np.array([d for d, _ in pos_ver])
    s_v = np.array([s for _, s in pos_ver])
    nct_v = np.array([x[3][0] if x[3] else f"{x[0]}_{x[1]}" for x in sv2["verified_pairs"]])

    out = {}
    for cname, mask in [("W2_Consensus", cons_mask), ("W2_Inclusive", incl_mask)]:
        mrrs = {
            "n": int(mask.sum()),
            "HistGB": {e: round(float(np.mean(gb_rr[e][mask])), 4) for e in ("G0", "G3m", "G3")},
            "DistMult": {
                e: [round(float(np.mean([np.mean(x[mask]) for x in dm_seeds[e]])), 4), round(float(np.std([np.mean(x[mask]) for x in dm_seeds[e]])), 4)]
                for e in ("G0", "G3m", "G3")
            },
            "HeteroRGCN": {
                e: [round(float(np.mean([np.mean(x[mask]) for x in rg_seeds[e]])), 4), round(float(np.std([np.mean(x[mask]) for x in rg_seeds[e]])), 4)]
                for e in ("G0", "G3m", "G3")
            },
        }
        mrrs["HistGB_inflation_G3_over_G3m"] = round(mrrs["HistGB"]["G3"] / mrrs["HistGB"]["G3m"], 2)
        mrrs["observed_ranking_reversal"] = (
            mrrs["HistGB"]["G3m"] < mrrs["DistMult"]["G3m"][0]
            and mrrs["HistGB"]["G3m"] < mrrs["HeteroRGCN"]["G3m"][0]
            and mrrs["HistGB"]["G3"] > mrrs["DistMult"]["G3"][0]
            and mrrs["HistGB"]["G3"] > mrrs["HeteroRGCN"]["G3"][0]
        )
        stats = {}
        for mname, b_rr in [("HistGB_vs_DistMult", dm_rr), ("HistGB_vs_HeteroRGCN", rg_rr)]:
            dc = (gb_rr["G3"][mask] - b_rr["G3"][mask]) - (gb_rr["G3m"][mask] - b_rr["G3m"][mask])
            d_est, d_ci, d_p = finite_boot(dc, d_v[mask])
            _, s_ci, s_p = finite_boot(dc, s_v[mask])
            _, t_ci, t_p = finite_boot(dc, nct_v[mask])
            stats[mname] = {
                "Delta_circ": d_est,
                "Drug_CI": d_ci, "Drug_p_raw": round(d_p, 4),
                "Dis_CI": s_ci, "Dis_p_raw": round(s_p, 4),
                "Trial_CI": t_ci, "Trial_p_raw": round(t_p, 4),
            }
        for cl in ("Drug", "Dis", "Trial"):
            pvals = [stats[m][f"{cl}_p_raw"] for m in ("HistGB_vs_DistMult", "HistGB_vs_HeteroRGCN")]
            _, padj, _, _ = multipletests(pvals, method="holm")
            for idx, m in enumerate(("HistGB_vs_DistMult", "HistGB_vs_HeteroRGCN")):
                stats[m][f"{cl}_p_holm"] = round(float(padj[idx]), 4)
        out[cname] = {"MRRs": mrrs, "Interactions": stats}

    with open(DATA_DIR / "w2_consensus_inclusive.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier

from build_s_verified_and_audit_cases import load_strict_window
from run_comprehensive_ismb_audit import NON_THERAPEUTIC_ROLES
from run_s_verified_and_final_checks import get_ranks, train_distmult, train_rgcn
from run_window2_and_stats_update import W2_NON_THERAPEUTIC

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)


def eval_window(t0: str, t1: str, seeds: list[int], ver_file: str, non_ther_map: dict):
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window(t0, t1)
    as_t1 = pd.read_parquet(DATA_DIR / f"{t1}_assoc_ds.parquet")
    sv = json.load(open(DATA_DIR / ver_file))
    ver_list = [(x[0], x[1]) for x in sv["verified_pairs"]]
    ther_mask = np.array([non_ther_map.get(i, "therapeutic") == "therapeutic" for i in range(len(ver_list))], dtype=bool)

    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_strict = [(d_map[d], s_map[s]) for d, s in strict_p34]
    pos_ver = [(d_map[d], s_map[s]) for d, s in ver_list]
    known_pos = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_pos.setdefault(s_map[s], set()).add(d_map[d])

    dt_t0 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t0["drugId"], kd_t0["targetId"])})
    def map_ts(pairs): return sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})
    ts_g0_hist_chembl = map_ts(set(zip(as_t0["targetId"], as_t0["diseaseId"])))
    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    # Path & GraphML on G0 + hist chembl
    r_dt, c_dt = zip(*dt_t0)
    DT = sparse.csr_matrix((np.ones(len(dt_t0), dtype=np.float32), (r_dt, c_dt)), shape=(nD, nT))
    r_ts, c_ts = zip(*ts_g0_hist_chembl)
    TS = sparse.csr_matrix((np.ones(len(ts_g0_hist_chembl), dtype=np.float32), (r_ts, c_ts)), shape=(nT, nS))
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

    ra_s = get_ranks(pos_strict, lambda s: M_ra[:, s].toarray().ravel(), known_pos)
    ra_v = get_ranks(pos_ver, lambda s: M_ra[:, s].toarray().ravel(), known_pos)
    gb_s = get_ranks(pos_strict, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)
    gb_v = get_ranks(pos_ver, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)

    dm_s, dm_v, dm_t = [], [], []
    rg_s, rg_v, rg_t = [], [], []
    for seed in seeds:
        dm = train_distmult(dt_t0, ts_g0_hist_chembl, train_pos, nD, nT, nS, seed=seed)
        dm_s.append(float(np.mean(1.0 / get_ranks(pos_strict, dm.score_disease_all_drugs, known_pos))))
        rkv = get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos)
        dm_v.append(float(np.mean(1.0 / rkv)))
        dm_t.append(float(np.mean(1.0 / rkv[ther_mask])))

        rg, adjs = train_rgcn(dt_t0, ts_g0_hist_chembl, train_pos, nD, nT, nS, seed=seed)
        with torch.no_grad():
            hD, hS = rg.encode(*adjs)
        rg_s.append(float(np.mean(1.0 / get_ranks(pos_strict, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos))))
        rkrv = get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
        rg_v.append(float(np.mean(1.0 / rkrv)))
        rg_t.append(float(np.mean(1.0 / rkrv[ther_mask])))

    return {
        "n_ts_edges": len(ts_g0_hist_chembl),
        "ResourceAlloc": {"S_strict": round(float(np.mean(1.0 / ra_s)), 4), "S_verified": round(float(np.mean(1.0 / ra_v)), 4), "S_therapeutic": round(float(np.mean(1.0 / ra_v[ther_mask])), 4)},
        "HistGB": {"S_strict": round(float(np.mean(1.0 / gb_s)), 4), "S_verified": round(float(np.mean(1.0 / gb_v)), 4), "S_therapeutic": round(float(np.mean(1.0 / gb_v[ther_mask])), 4)},
        "DistMult": {
            "S_strict": [round(float(np.mean(dm_s)), 4), round(float(np.std(dm_s)), 4)],
            "S_verified": [round(float(np.mean(dm_v)), 4), round(float(np.std(dm_v)), 4)],
            "S_therapeutic": [round(float(np.mean(dm_t)), 4), round(float(np.std(dm_t)), 4)],
        },
        "HeteroRGCN": {
            "S_strict": [round(float(np.mean(rg_s)), 4), round(float(np.std(rg_s)), 4)],
            "S_verified": [round(float(np.mean(rg_v)), 4), round(float(np.std(rg_v)), 4)],
            "S_therapeutic": [round(float(np.mean(rg_t)), 4), round(float(np.std(rg_t)), 4)],
        },
    }


def main():
    out = {
        "21.04->23.02": eval_window("21.04", "23.02", [42, 43, 44, 45, 46], "s_verified_21_23.json", NON_THERAPEUTIC_ROLES),
        "23.02->25.03": eval_window("23.02", "25.03", [42, 43, 44], "s_verified_23_25.json", W2_NON_THERAPEUTIC),
    }
    with open(DATA_DIR / "g0_hist_chembl_baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

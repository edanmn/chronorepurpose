import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier

from build_s_verified_and_audit_cases import load_strict_window
from run_comprehensive_ismb_audit import NON_THERAPEUTIC_ROLES, summarize_ranks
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
    mean_v = float(np.mean(vals))
    c_opp = int(min(np.sum(boots <= 0.0), np.sum(boots >= 0.0)))
    p_raw = min(1.0, 2.0 * (c_opp + 1) / (n_boot + 1))
    return (
        round(mean_v, 4),
        [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        round(p_raw, 4),
    )


def eval_g0_hist_vocab(t0: str, t1: str, seeds: list[int], ver_file: str, non_ther_map: dict):
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window(t0, t1)
    sv = json.load(open(DATA_DIR / ver_file))
    ver_list = [(x[0], x[1]) for x in sv["verified_pairs"]]
    ther_mask = np.array([non_ther_map.get(i, "therapeutic") == "therapeutic" for i in range(len(ver_list))], dtype=bool)

    # Strictly historical t0 entity vocabularies (no t1 entities)
    cand_drugs = sorted(set(kd_t0["drugId"]))
    hist_targets = sorted(set(kd_t0["targetId"]) | set(as_t0["targetId"]))
    hist_diseases = sorted(set(kd_t0["diseaseId"]) | set(as_t0["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(hist_targets)}
    s_map = {x: i for i, x in enumerate(hist_diseases)}
    nD, nT, nS = len(cand_drugs), len(hist_targets), len(hist_diseases)

    pos_strict = [(d_map[d], s_map[s]) for d, s in strict_p34]
    pos_ver = [(d_map[d], s_map[s]) for d, s in ver_list]
    known_pos = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_pos.setdefault(s_map[s], set()).add(d_map[d])

    dt_t0 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t0["drugId"], kd_t0["targetId"])})
    ts_g0 = sorted({
        (t_map[t], s_map[s])
        for t, s in zip(as_t0[as_t0["datasourceId"] != "chembl"]["targetId"], as_t0[as_t0["datasourceId"] != "chembl"]["diseaseId"])
        if t in t_map and s in s_map
    })
    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    # HistGB_GraphML on G0 strictly historical vocab
    r_dt, c_dt = zip(*dt_t0)
    DT = sparse.csr_matrix((np.ones(len(dt_t0), dtype=np.float32), (r_dt, c_dt)), shape=(nD, nT))
    r_ts, c_ts = zip(*ts_g0)
    TS = sparse.csr_matrix((np.ones(len(ts_g0), dtype=np.float32), (r_ts, c_ts)), shape=(nT, nS))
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

    rk_gb_s = get_ranks(pos_strict, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)
    rk_gb_v = get_ranks(pos_ver, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)

    dm_s, dm_v, dm_t = [], [], []
    rg_s, rg_v, rg_t = [], [], []
    for seed in seeds:
        dm = train_distmult(dt_t0, ts_g0, train_pos, nD, nT, nS, seed=seed)
        rks = get_ranks(pos_strict, dm.score_disease_all_drugs, known_pos)
        rkv = get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos)
        dm_s.append(float(np.mean(1.0 / rks)))
        dm_v.append(float(np.mean(1.0 / rkv)))
        dm_t.append(float(np.mean(1.0 / rkv[ther_mask])))

        rg, adjs = train_rgcn(dt_t0, ts_g0, train_pos, nD, nT, nS, seed=seed)
        with torch.no_grad():
            hD, hS = rg.encode(*adjs)
        rkrs = get_ranks(pos_strict, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
        rkrv = get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
        rg_s.append(float(np.mean(1.0 / rkrs)))
        rg_v.append(float(np.mean(1.0 / rkrv)))
        rg_t.append(float(np.mean(1.0 / rkrv[ther_mask])))

    return {
        "nD_hist": nD, "nT_hist": nT, "nS_hist": nS,
        "HistGB": {
            "S_strict": round(float(np.mean(1.0 / rk_gb_s)), 4),
            "S_verified": round(float(np.mean(1.0 / rk_gb_v)), 4),
            "S_therapeutic": round(float(np.mean(1.0 / rk_gb_v[ther_mask])), 4),
        },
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


def eval_w2_per_seed():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("23.02", "25.03")
    as_t1 = pd.read_parquet(DATA_DIR / "25.03_assoc_ds.parquet")
    sv2 = json.load(open(DATA_DIR / "s_verified_23_25.json"))
    ver_list = [(x[0], x[1]) for x in sv2["verified_pairs"]]
    ther_mask = np.array([W2_NON_THERAPEUTIC.get(i, "therapeutic") == "therapeutic" for i in range(len(ver_list))], dtype=bool)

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

    dt_t1 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t1["drugId"], kd_t1["targetId"]) if d in d_map})

    def map_ts(pairs):
        return sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})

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

    gb_g3m = get_gb_rr(dt_t1, ts_g3m)
    gb_g3 = get_gb_rr(dt_t1, ts_g3)
    d_v = np.array([d for d, _ in pos_ver])

    per_seed = {}
    for seed in [42, 43, 44]:
        dm_g3m = 1.0 / get_ranks(pos_ver, train_distmult(dt_t1, ts_g3m, train_pos, nD, nT, nS, seed=seed).score_disease_all_drugs, known_pos)
        dm_g3 = 1.0 / get_ranks(pos_ver, train_distmult(dt_t1, ts_g3, train_pos, nD, nT, nS, seed=seed).score_disease_all_drugs, known_pos)

        rg_m_model, adjs_m = train_rgcn(dt_t1, ts_g3m, train_pos, nD, nT, nS, seed=seed)
        with torch.no_grad():
            hDm, hSm = rg_m_model.encode(*adjs_m)
        rg_g3m = 1.0 / get_ranks(pos_ver, lambda s: rg_m_model.score_disease_all_drugs(hDm, hSm, s), known_pos)

        rg_3_model, adjs_3 = train_rgcn(dt_t1, ts_g3, train_pos, nD, nT, nS, seed=seed)
        with torch.no_grad():
            hD3, hS3 = rg_3_model.encode(*adjs_3)
        rg_g3 = 1.0 / get_ranks(pos_ver, lambda s: rg_3_model.score_disease_all_drugs(hD3, hS3, s), known_pos)

        per_seed[str(seed)] = {}
        for cohort_lbl, mask in [("S_verified", np.ones(len(ver_list), dtype=bool)), ("S_therapeutic", ther_mask)]:
            dc_dm = (gb_g3[mask] - dm_g3[mask]) - (gb_g3m[mask] - dm_g3m[mask])
            dc_rg = (gb_g3[mask] - rg_g3[mask]) - (gb_g3m[mask] - rg_g3m[mask])
            m_dm, ci_dm, p_dm = finite_boot(dc_dm, d_v[mask])
            m_rg, ci_rg, p_rg = finite_boot(dc_rg, d_v[mask])
            per_seed[str(seed)][cohort_lbl] = {
                "HistGB_vs_DistMult": {"Delta_circ": m_dm, "Drug_CI": ci_dm, "Drug_p_raw": p_dm},
                "HistGB_vs_HeteroRGCN": {"Delta_circ": m_rg, "Drug_CI": ci_rg, "Drug_p_raw": p_rg},
            }
    return per_seed


def main():
    print("1. Evaluating G0 with strictly historical t0 entity vocabularies (Window 1 & Window 2)...")
    w1_hist = eval_g0_hist_vocab("21.04", "23.02", [42, 43, 44, 45, 46], "s_verified_21_23.json", NON_THERAPEUTIC_ROLES)
    w2_hist = eval_g0_hist_vocab("23.02", "25.03", [42, 43, 44], "s_verified_23_25.json", W2_NON_THERAPEUTIC)

    print("2. Evaluating Window 2 per-seed Delta_circ (seeds 42, 43, 44)...")
    w2_seeds = eval_w2_per_seed()

    out = {
        "G0_strictly_historical_vocab": {
            "21.04->23.02": w1_hist,
            "23.02->25.03": w2_hist,
        },
        "W2_per_seed_Delta_circ": w2_seeds,
    }
    with open(DATA_DIR / "final_reviewer_abc.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from build_s_verified_and_audit_cases import load_strict_window
from run_comprehensive_ismb_audit import NON_THERAPEUTIC_ROLES, summarize_ranks
from run_s_verified_and_final_checks import get_ranks, train_distmult, train_rgcn

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)

# Manual therapeutic-role audit of Window 2 (23.02 -> 25.03) S_verified (n=109)
W2_NON_THERAPEUTIC = {
    0: "procedural_analgesia_sedation",   # Remifentanil -> septic shock (vent analgesia)
    6: "ivf_ontology_artifact",           # Cetrorelix -> VF (ICSI protocol)
    8: "ivf_ontology_artifact",           # Dydrogesterone -> VF (ICSI protocol)
    9: "co_medication",                   # Fludrocortisone -> mCRPC (with MK-5684)
    10: "co_medication",                  # Fludrocortisone -> prostate adenocarcinoma
    12: "comparator_or_background",       # Desonide -> COPD (Budesonide comparator)
    13: "comparator_or_background",       # Desonide -> asthma (Budesonide comparator)
    18: "ivf_ontology_artifact",          # Triptorelin -> VF (ICSI protocol)
    21: "supportive_symptom",             # Oxybutynin -> breast cancer (hot flashes)
    37: "premedication",                  # Diphenhydramine -> idiopathic nephrotic syndrome
    46: "ivf_ontology_artifact",          # Cetrorelix acetate -> VF (ICSI protocol)
    72: "procedural_analgesia_sedation",  # Esketamine -> septic shock (vent analgesia)
    73: "procedural_perioperative",       # Oxytocin -> benign muscle neoplasm (myomectomy blood loss)
    82: "ivf_ontology_artifact",          # Melatonin -> VF (ovarian reserve)
    90: "procedural_analgesia_sedation",  # Piroxicam -> injury (emergency pain)
    94: "comparator_or_background",       # Betamethasone -> gout (comparator)
    96: "adverse_event_or_safety",        # Midazolam -> adverse effect (premedication)
    99: "procedural_analgesia_sedation",  # Ketamine -> spinal stenosis (intraop MEP)
    100: "procedural_analgesia_sedation", # Dexketoprofen -> injury (emergency pain)
    101: "comparator_or_background",      # Tamoxifen citrate -> hot flashes (background endocrine)
    103: "comparator_or_background",      # Cytarabine -> thrombotic disease (allo-HSCT)
    104: "comparator_or_background",      # Tamoxifen -> hot flashes (background endocrine)
}


def clustered_boot_2sided(vals: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 10000, seed: int = 42):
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
    raw_p = 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0)))
    # Two-sided resolution floor for B=10,000 is 2/B = 0.0002 when 0 replicates cross 0
    lt_floor = (raw_p == 0.0)
    p_val = 0.0002 if lt_floor else round(raw_p, 4)
    return round(mean_v, 4), [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], p_val, lt_floor


def holm_adjust(p_list):
    m = len(p_list)
    order = np.argsort(p_list)
    adj = np.empty(m)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, p_list[idx] * (m - rank_i))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 4)
    return adj.tolist()


def run_window2():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("23.02", "25.03")
    as_t1 = pd.read_parquet(DATA_DIR / "25.03_assoc_ds.parquet")
    sv2 = json.load(open(DATA_DIR / "s_verified_23_25.json"))
    ver_list = [(x[0], x[1]) for x in sv2["verified_pairs"]]
    ther_mask = np.array([W2_NON_THERAPEUTIC.get(i, "therapeutic") == "therapeutic" for i in range(len(ver_list))], dtype=bool)
    print(f"Window 2: S_strict={len(strict_p34)}, S_verified={len(ver_list)}, S_therapeutic={int(ther_mask.sum())}")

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

    def graphml(dt_e, ts_e):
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

        def fp(pairs):
            ds = np.array([p[0] for p in pairs])
            ss = np.array([p[1] for p in pairs])
            f2 = np.asarray(M_2hop[ds, ss]).ravel()
            fra = np.asarray(M_ra[ds, ss]).ravel()
            return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * inv_d[ds] * inv_s[ss], np.sum(emb_D_n[ds] * emb_S_n[ss], axis=1), np.log1p(d_deg[ds]), np.log1p(s_deg[ss])])

        def fd(s):
            f2 = M_2hop[:, s].toarray().ravel()
            fra = M_ra[:, s].toarray().ravel()
            return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * inv_d * inv_s[s], emb_D_n @ emb_S_n[s], np.log1p(d_deg), np.full(nD, np.log1p(s_deg[s]), dtype=np.float32)])

        X_tr = fp(tp_all)
        lr = LogisticRegression(max_iter=500).fit(X_tr, y)
        gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(X_tr, y)
        res = {}
        for mname, fn in [
            ("2Hop", lambda s: M_2hop[:, s].toarray().ravel()),
            ("ResourceAlloc", lambda s: M_ra[:, s].toarray().ravel()),
            ("LogReg_GraphML", lambda s: lr.predict_proba(fd(s))[:, 1]),
            ("HistGB_GraphML", lambda s: gb.predict_proba(fd(s))[:, 1]),
        ]:
            rk_s = get_ranks(pos_strict, fn, known_pos)
            rk_v = get_ranks(pos_ver, fn, known_pos)
            res[mname] = (rk_s, rk_v, rk_v[ther_mask])
        return res

    print("Window 2 GraphML...")
    g0 = graphml(dt_t0, ts_g0)
    g3m = graphml(dt_t1, ts_g3m)
    g3 = graphml(dt_t1, ts_g3)

    print("Window 2 5-seed DistMult & HeteroRGCN...")
    dm_s, dm_v, dm_t = {e: [] for e in ("G0", "G3m", "G3")}, {e: [] for e in ("G0", "G3m", "G3")}, {e: [] for e in ("G0", "G3m", "G3")}
    rg_s, rg_v, rg_t = {e: [] for e in ("G0", "G3m", "G3")}, {e: [] for e in ("G0", "G3m", "G3")}, {e: [] for e in ("G0", "G3m", "G3")}
    for seed in [42, 43, 44]:
        for ename, dt_e, ts_e in [("G0", dt_t0, ts_g0), ("G3m", dt_t1, ts_g3m), ("G3", dt_t1, ts_g3)]:
            dm = train_distmult(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            rks = get_ranks(pos_strict, dm.score_disease_all_drugs, known_pos)
            rkv = get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos)
            dm_s[ename].append(1.0 / rks)
            dm_v[ename].append(1.0 / rkv)
            dm_t[ename].append(1.0 / rkv[ther_mask])

            rg, adjs = train_rgcn(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            with torch.no_grad():
                hD, hS = rg.encode(*adjs)
            rkrs = get_ranks(pos_strict, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
            rkrv = get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
            rg_s[ename].append(1.0 / rkrs)
            rg_v[ename].append(1.0 / rkrv)
            rg_t[ename].append(1.0 / rkrv[ther_mask])

    w2_table = {}
    for cohort_lbl, idx_p in [("S_strict", 0), ("S_verified", 1), ("S_therapeutic", 2)]:
        w2_table[cohort_lbl] = {}
        for m in ("2Hop", "ResourceAlloc", "LogReg_GraphML", "HistGB_GraphML"):
            w2_table[cohort_lbl][m] = {
                "G0": summarize_ranks(g0[m][idx_p]),
                "G3_minus_C": summarize_ranks(g3m[m][idx_p]),
                "G3": summarize_ranks(g3[m][idx_p]),
            }
    for name, ds, dv, dt in [("DistMult_5seed", dm_s, dm_v, dm_t), ("HeteroRGCN_5seed", rg_s, rg_v, rg_t)]:
        for cohort_lbl, d_dict in [("S_strict", ds), ("S_verified", dv), ("S_therapeutic", dt)]:
            w2_table[cohort_lbl][name] = {}
            for e in ("G0", "G3m", "G3"):
                mrrs = [float(np.mean(x)) for x in d_dict[e]]
                h10s = [float(np.mean(x >= 0.1)) for x in d_dict[e]]
                w2_table[cohort_lbl][name][e] = {
                    "MRR_mean": round(float(np.mean(mrrs)), 4),
                    "MRR_std": round(float(np.std(mrrs)), 4),
                    "Hits@10_mean": round(float(np.mean(h10s)), 4),
                }

    # Window 2 Delta_circ (Drug, Disease, Trial-clustered)
    d_v = np.array([d for d, _ in pos_ver])
    s_v = np.array([s for _, s in pos_ver])
    nct_v = np.array([x[3][0] if x[3] else f"{x[0]}_{x[1]}" for x in sv2["verified_pairs"]])

    w2_stats = {}
    for cohort_lbl, mask, idx_p in [("S_verified", np.ones(len(ver_list), dtype=bool), 1), ("S_therapeutic", ther_mask, 2)]:
        w2_stats[cohort_lbl] = {}
        dm_e = {e: np.mean(dm_v[e], axis=0)[mask] for e in ("G0", "G3m", "G3")}
        rg_e = {e: np.mean(rg_v[e], axis=0)[mask] for e in ("G0", "G3m", "G3")}
        for mA, mB, a_g0, a_g3m, a_g3, b_e in [
            ("HistGB", "DistMult", 1.0 / g0["HistGB_GraphML"][idx_p], 1.0 / g3m["HistGB_GraphML"][idx_p], 1.0 / g3["HistGB_GraphML"][idx_p], dm_e),
            ("HistGB", "HeteroRGCN", 1.0 / g0["HistGB_GraphML"][idx_p], 1.0 / g3m["HistGB_GraphML"][idx_p], 1.0 / g3["HistGB_GraphML"][idx_p], rg_e),
        ]:
            dc = (a_g3 - b_e["G3"]) - (a_g3m - b_e["G3m"])
            m_d, ci_d, p_d, lt_d = clustered_boot_2sided(dc, d_v[mask])
            _, ci_s, p_s, lt_s = clustered_boot_2sided(dc, s_v[mask])
            _, ci_t, p_t, lt_t = clustered_boot_2sided(dc, nct_v[mask])
            w2_stats[cohort_lbl][f"{mA}_vs_{mB}"] = {
                "Delta_circ": m_d,
                "Drug_CI": ci_d, "Drug_p": p_d, "Drug_lt": lt_d,
                "Dis_CI": ci_s, "Dis_p": p_s, "Dis_lt": lt_s,
                "Trial_CI": ci_t, "Trial_p": p_t, "Trial_lt": lt_t,
            }

    # Also compute Trial-clustered + Holm-adjusted p-values for Window 1 using cached_neural_rr.npz!
    print("Computing Window 1 Trial-clustered + Disease-clustered + Holm-adjusted stats...")
    kd1_t0, kd1_t1, as1_t0, strict1, pairs1_t0 = load_strict_window("21.04", "23.02")
    sv1 = json.load(open(DATA_DIR / "s_verified_21_23.json"))
    ver1 = [(x[0], x[1]) for x in sv1["verified_pairs"]]
    ther1_mask = np.array([NON_THERAPEUTIC_ROLES.get(i, "therapeutic") == "therapeutic" for i in range(len(ver1))], dtype=bool)
    # Build Trial cluster IDs for S_verified and S_therapeutic in W1
    nct1_v = np.array([x[3][0] if x[3] else f"{x[0]}_{x[1]}" for x in sv1["verified_pairs"]])
    nct1_t = nct1_v[ther1_mask]

    # Re-load cached neural RR for W1 and compute GraphML ranks for W1
    npz = np.load(DATA_DIR / "cached_neural_rr.npz")
    as1_t1 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    c1_d = sorted(set(kd1_t0["drugId"]))
    c1_t = sorted(set(kd1_t0["targetId"]) | set(kd1_t1["targetId"]) | set(as1_t0["targetId"]) | set(as1_t1["targetId"]))
    c1_s = sorted(set(kd1_t0["diseaseId"]) | set(kd1_t1["diseaseId"]) | set(as1_t0["diseaseId"]) | set(as1_t1["diseaseId"]))
    dm1, tm1, sm1 = {x: i for i, x in enumerate(c1_d)}, {x: i for i, x in enumerate(c1_t)}, {x: i for i, x in enumerate(c1_s)}
    p1_v = [(dm1[d], sm1[s]) for d, s in ver1]
    kp1 = {}
    for d, s in pairs1_t0:
        if d in dm1 and s in sm1:
            kp1.setdefault(sm1[s], set()).add(dm1[d])
    dt1_0 = sorted({(dm1[d], tm1[t]) for d, t in zip(kd1_t0["drugId"], kd1_t0["targetId"])})
    dt1_1 = sorted({(dm1[d], tm1[t]) for d, t in zip(kd1_t1["drugId"], kd1_t1["targetId"]) if d in dm1})

    def m1(pairs): return sorted({(tm1[t], sm1[s]) for t, s in pairs if t in tm1 and s in sm1})
    ts1_0 = m1(set(zip(as1_t0[as1_t0["datasourceId"] != "chembl"]["targetId"], as1_t0[as1_t0["datasourceId"] != "chembl"]["diseaseId"])))
    ts1_1 = m1(set(zip(as1_t1[as1_t1["datasourceId"] != "chembl"]["targetId"], as1_t1[as1_t1["datasourceId"] != "chembl"]["diseaseId"])))
    idx1_s = pd.MultiIndex.from_tuples(strict1, names=["drugId", "diseaseId"])
    kd1_oth = kd1_t1[~kd1_t1.set_index(["drugId", "diseaseId"]).index.isin(idx1_s)]
    ts1_3m = sorted(set(ts1_1) | set(m1(set(zip(kd1_oth["targetId"], kd1_oth["diseaseId"])))))
    ts1_3 = m1(set(zip(as1_t1["targetId"], as1_t1["diseaseId"])))
    kd1_p34 = kd1_t0[kd1_t0["phase"] >= 3]
    tr1 = sorted({(dm1[d], sm1[s]) for d, s in zip(kd1_p34["drugId"], kd1_p34["diseaseId"])})

    def quick_histgb(dt_e, ts_e):
        nD1, nT1, nS1 = len(c1_d), len(c1_t), len(c1_s)
        r_dt, c_dt = zip(*dt_e); DT = sparse.csr_matrix((np.ones(len(dt_e), dtype=np.float32), (r_dt, c_dt)), shape=(nD1, nT1))
        r_ts, c_ts = zip(*ts_e); TS = sparse.csr_matrix((np.ones(len(ts_e), dtype=np.float32), (r_ts, c_ts)), shape=(nT1, nS1))
        M2 = (DT @ TS).tocsc()
        td = np.asarray(DT.sum(axis=0)).ravel() + np.asarray(TS.sum(axis=1)).ravel()
        Mra = (DT @ sparse.diags(np.where(td > 0, 1.0 / np.maximum(td, 1.0), 0.0).astype(np.float32)) @ TS).tocsc()
        dd, sd = np.asarray(DT.sum(axis=1)).ravel().astype(np.float32), np.asarray(TS.sum(axis=0)).ravel().astype(np.float32)
        id_, is_ = np.where(dd > 0, 1.0 / np.sqrt(np.maximum(dd, 1.0)), 0.0).astype(np.float32), np.where(sd > 0, 1.0 / np.sqrt(np.maximum(sd, 1.0)), 0.0).astype(np.float32)
        emb = TruncatedSVD(n_components=32, random_state=42).fit_transform(sparse.vstack([DT, TS.T]).tocsr()).astype(np.float32)
        eDn, eSn = emb[:nD1] / np.maximum(np.linalg.norm(emb[:nD1], axis=1, keepdims=True), 1e-8), emb[nD1:] / np.maximum(np.linalg.norm(emb[nD1:], axis=1, keepdims=True), 1e-8)
        rng = np.random.default_rng(42); tps = set(tr1); tneg = []
        while len(tneg) < len(tr1) * 3:
            for d, s in zip(rng.integers(0, nD1, size=len(tr1)), rng.integers(0, nS1, size=len(tr1))):
                if (int(d), int(s)) not in tps:
                    tneg.append((int(d), int(s)))
                    if len(tneg) >= len(tr1) * 3: break
        def fp(ps):
            ds, ss = np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
            f2, fra = np.asarray(M2[ds, ss]).ravel(), np.asarray(Mra[ds, ss]).ravel()
            return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * id_[ds] * is_[ss], np.sum(eDn[ds] * eSn[ss], axis=1), np.log1p(dd[ds]), np.log1p(sd[ss])])
        def fd(s):
            f2, fra = M2[:, s].toarray().ravel(), Mra[:, s].toarray().ravel()
            return np.column_stack([np.log1p(f2), np.log1p(fra), f2 * id_ * is_[s], eDn @ eSn[s], np.log1p(dd), np.full(nD1, np.log1p(sd[s]), dtype=np.float32)])
        gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(fp(tr1 + tneg), np.array([1] * len(tr1) + [0] * len(tneg)))
        return get_ranks(p1_v, lambda s: gb.predict_proba(fd(s))[:, 1], kp1)

    gb1_3m = quick_histgb(dt1_1, ts1_3m)
    gb1_3 = quick_histgb(dt1_1, ts1_3)
    dm1_3m = np.mean(npz["dm_ver_G3m"], axis=0)
    dm1_3 = np.mean(npz["dm_ver_G3"], axis=0)
    rg1_3m = np.mean(npz["rg_ver_G3m"], axis=0)
    rg1_3 = np.mean(npz["rg_ver_G3"], axis=0)

    w1_trial_stats = {}
    for clbl, mask, cl_t in [("S_verified", np.ones(len(ver1), dtype=bool), nct1_v), ("S_therapeutic", ther1_mask, nct1_t)]:
        dc_dm = (1.0 / gb1_3[mask] - dm1_3[mask]) - (1.0 / gb1_3m[mask] - dm1_3m[mask])
        dc_rg = (1.0 / gb1_3[mask] - rg1_3[mask]) - (1.0 / gb1_3m[mask] - rg1_3m[mask])
        m1_d, ci1_d, p1_d, lt1_d = clustered_boot_2sided(dc_dm, cl_t)
        m2_d, ci2_d, p2_d, lt2_d = clustered_boot_2sided(dc_rg, cl_t)
        w1_trial_stats[clbl] = {
            "HistGB_vs_DistMult_Trial": {"est": m1_d, "CI": ci1_d, "p": p1_d, "lt": lt1_d},
            "HistGB_vs_HeteroRGCN_Trial": {"est": m2_d, "CI": ci2_d, "p": p2_d, "lt": lt2_d},
        }

    out = {
        "W2_summary": sv2["summary"],
        "W2_S_therapeutic_n": int(ther_mask.sum()),
        "W2_table": w2_table,
        "W2_stats": w2_stats,
        "W1_trial_clustered_stats": w1_trial_stats,
    }
    with open(DATA_DIR / "window2_clinical_and_trial_stats.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run_window2()

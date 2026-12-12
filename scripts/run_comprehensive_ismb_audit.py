import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from build_s_verified_and_audit_cases import load_strict_window
from run_s_verified_and_final_checks import (
    DistMultKGE,
    HeteroRGCN,
    build_norm_adj,
    get_ranks,
    train_distmult,
    train_rgcn,
)

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)

# Explicit manual audit of all 105 S_verified pairs into therapeutic vs non-therapeutic roles
NON_THERAPEUTIC_ROLES = {
    # PROUD multimodal peri-operative bundle to prevent opioid use (NCT04766996)
    3: "perioperative_bundle",
    9: "perioperative_bundle",
    15: "perioperative_bundle",
    16: "perioperative_bundle",
    32: "perioperative_bundle",
    37: "perioperative_bundle",
    59: "perioperative_bundle",
    61: "perioperative_bundle",
    85: "perioperative_bundle",
    88: "perioperative_bundle",
    99: "perioperative_bundle",
    103: "perioperative_bundle",
    # Procedural analgesia, anesthesia, or peri-operative sedation
    6: "procedural_analgesia_sedation",   # Bupivacaine -> dysphoria (peri-op pain)
    7: "procedural_analgesia_sedation",   # Acetaminophen -> 3° AV block (pacemaker block)
    10: "procedural_analgesia_sedation",  # Bupivacaine HCl -> cleft palate (repair analgesia)
    18: "procedural_analgesia_sedation",  # Nalbuphine HCl -> cleft palate (post-op agitation)
    102: "procedural_analgesia_sedation", # Nalbuphine -> cleft palate (post-op agitation)
    26: "procedural_analgesia_sedation",  # Tramadol -> pharyngitis (post-op sore throat)
    27: "procedural_analgesia_sedation",  # Tramadol HCl -> pharyngitis (post-op sore throat)
    46: "procedural_analgesia_sedation",  # Cannabidiol -> tibia fracture (ORIF pain)
    62: "procedural_analgesia_sedation",  # Butorphanol -> respiratory insufficiency (vent sedation)
    68: "procedural_analgesia_sedation",  # Remimazolam -> CAD (post-op sedation)
    76: "procedural_analgesia_sedation",  # Melatonin -> agitation (emergence agitation)
    91: "procedural_analgesia_sedation",  # Mirtazapine -> agitation (emergence agitation)
    79: "procedural_analgesia_sedation",  # Ketorolac -> cleft lip (palatoplasty analgesia)
    81: "procedural_analgesia_sedation",  # Atropine -> newborn RDS (premedication)
    84: "procedural_analgesia_sedation",  # Fentanyl -> CKD (kidney transplant anesthesia)
    90: "procedural_analgesia_sedation",  # Methadone -> CKD (kidney transplant anesthesia)
    94: "procedural_analgesia_sedation",  # Dexmedetomidine -> respiratory insufficiency (NIV sedation)
    95: "procedural_analgesia_sedation",  # Dexmedetomidine -> ischemic stroke (post-op sedation)
    96: "procedural_analgesia_sedation",  # Dexmedetomidine -> pharyngitis (post-op sore throat)
    # Adverse event, safety, or non-therapeutic comparator/conditioning
    40: "comparator_or_conditioning",     # HCQ -> Sjogren (background/comparator to Iguratimod)
    55: "supportive_symptom",             # Naloxegol -> brain injury (opioid-induced GI motility)
    56: "adverse_event_or_safety",        # Metoprolol -> hypotension (controlled hypotensive anesthesia)
    71: "adverse_event_or_safety",        # Remimazolam -> hypotension (sedation safety)
    74: "adverse_event_or_safety",        # Nebivolol -> adverse effect (healthy subjects)
    89: "adverse_event_or_safety",        # Bisoprolol -> adverse effect (healthy subjects)
    98: "comparator_or_conditioning",     # Cytarabine -> GVHD (allo-HSCT conditioning)
}


def clustered_boot_ci_and_p(vals: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 10000, seed: int = 42):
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
    # Two-sided bootstrap p-value bounded by resolution 1 / n_boot
    raw_p = 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0)))
    p_bound = max(raw_p, 1.0 / n_boot)
    return (
        round(mean_v, 4),
        [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        round(p_bound, 4),
        raw_p == 0.0,
    )


def summarize_ranks(rk: np.ndarray):
    return {
        "MRR": round(float(np.mean(1.0 / rk)), 4),
        "Hits@10": round(float(np.mean(rk <= 10)), 4),
        "Hits@50": round(float(np.mean(rk <= 50)), 4),
    }


def main():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("21.04", "23.02")
    as_t1 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    sv_data = json.load(open(DATA_DIR / "s_verified_21_23.json"))
    verified_list = [(x[0], x[1]) for x in sv_data["verified_pairs"]]

    # 1. S_therapeutic cohort (audit of all 105 S_verified pairs)
    role_counts = {}
    therapeutic_mask = []
    for idx in range(len(verified_list)):
        role = NON_THERAPEUTIC_ROLES.get(idx, "therapeutic")
        role_counts[role] = role_counts.get(role, 0) + 1
        therapeutic_mask.append(role == "therapeutic")
    therapeutic_mask = np.array(therapeutic_mask, dtype=bool)
    therapeutic_list = [p for p, keep in zip(verified_list, therapeutic_mask) if keep]

    print(f"S_verified n={len(verified_list)}, S_therapeutic n={len(therapeutic_list)}, roles={role_counts}")

    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_strict = [(d_map[d], s_map[s]) for d, s in strict_p34]
    pos_ver = [(d_map[d], s_map[s]) for d, s in verified_list]
    pos_ther = [(d_map[d], s_map[s]) for d, s in therapeutic_list]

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
    ts_g3_minus = sorted(set(ts_g1) | set(map_ts(set(zip(kd_other["targetId"], kd_other["diseaseId"])))))

    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    # Helper to compute GraphML ranks & G0 2-hop connectivity
    def graphml_and_conn(dt_e, ts_e):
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
            rk_t = rk_v[therapeutic_mask]
            res[mname] = (rk_s, rk_v, rk_t)
        return res, M_2hop, d_deg, s_deg

    print("Running GraphML across G0, G3m, G3...")
    gml_g0, M2_g0, d_deg_g0, s_deg_g0 = graphml_and_conn(dt_t0, ts_g0)
    gml_g3m, _, _, _ = graphml_and_conn(dt_t1, ts_g3_minus)
    gml_g3, _, _, _ = graphml_and_conn(dt_t1, ts_g3)

    # 2. Run 5 seeds of DistMult & HeteroRGCN (Setting A: independent retraining)
    #    PLUS Setting B for HeteroRGCN: G0-trained weights evaluated on contemporary A_G3m and A_G3!
    print("Running 5 seeds of DistMult & HeteroRGCN (Setting A retrained + Setting B G0-weights inference)...")
    A_g3m = (
        build_norm_adj(dt_t1, nD, nT),
        build_norm_adj([(t, d) for d, t in dt_t1], nT, nD),
        build_norm_adj(ts_g3_minus, nT, nS),
        build_norm_adj([(s, t) for t, s in ts_g3_minus], nS, nT),
    )
    A_g3 = (
        build_norm_adj(dt_t1, nD, nT),
        build_norm_adj([(t, d) for d, t in dt_t1], nT, nD),
        build_norm_adj(ts_g3, nT, nS),
        build_norm_adj([(s, t) for t, s in ts_g3], nS, nT),
    )

    dm_rr_strict = {e: [] for e in ("G0", "G3m", "G3")}
    dm_rr_ver = {e: [] for e in ("G0", "G3m", "G3")}
    dm_rr_ther = {e: [] for e in ("G0", "G3m", "G3")}
    rg_rr_strict = {e: [] for e in ("G0", "G3m", "G3")}
    rg_rr_ver = {e: [] for e in ("G0", "G3m", "G3")}
    rg_rr_ther = {e: [] for e in ("G0", "G3m", "G3")}

    rg_infB_strict = {"G3m": [], "G3": []}
    rg_infB_ver = {"G3m": [], "G3": []}
    rg_infB_ther = {"G3m": [], "G3": []}

    for seed in [42, 43, 44, 45, 46]:
        for ename, dt_e, ts_e in [("G0", dt_t0, ts_g0), ("G3m", dt_t1, ts_g3_minus), ("G3", dt_t1, ts_g3)]:
            dm = train_distmult(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            rk_ds = get_ranks(pos_strict, dm.score_disease_all_drugs, known_pos)
            rk_dv = get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos)
            dm_rr_strict[ename].append(1.0 / rk_ds)
            dm_rr_ver[ename].append(1.0 / rk_dv)
            dm_rr_ther[ename].append(1.0 / rk_dv[therapeutic_mask])

            rg, adjs = train_rgcn(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            with torch.no_grad():
                hD, hS = rg.encode(*adjs)
            rk_rs = get_ranks(pos_strict, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
            rk_rv = get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
            rg_rr_strict[ename].append(1.0 / rk_rs)
            rg_rr_ver[ename].append(1.0 / rk_rv)
            rg_rr_ther[ename].append(1.0 / rk_rv[therapeutic_mask])

            if ename == "G0":
                for bname, badj in [("G3m", A_g3m), ("G3", A_g3)]:
                    with torch.no_grad():
                        bhD, bhS = rg.encode(*badj)
                    brk_s = get_ranks(pos_strict, lambda s: rg.score_disease_all_drugs(bhD, bhS, s), known_pos)
                    brk_v = get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(bhD, bhS, s), known_pos)
                    rg_infB_strict[bname].append(1.0 / brk_s)
                    rg_infB_ver[bname].append(1.0 / brk_v)
                    rg_infB_ther[bname].append(1.0 / brk_v[therapeutic_mask])

    np.savez(
        DATA_DIR / "cached_neural_rr.npz",
        dm_strict_G0=np.array(dm_rr_strict["G0"]), dm_strict_G3m=np.array(dm_rr_strict["G3m"]), dm_strict_G3=np.array(dm_rr_strict["G3"]),
        dm_ver_G0=np.array(dm_rr_ver["G0"]), dm_ver_G3m=np.array(dm_rr_ver["G3m"]), dm_ver_G3=np.array(dm_rr_ver["G3"]),
        rg_strict_G0=np.array(rg_rr_strict["G0"]), rg_strict_G3m=np.array(rg_rr_strict["G3m"]), rg_strict_G3=np.array(rg_rr_strict["G3"]),
        rg_ver_G0=np.array(rg_rr_ver["G0"]), rg_ver_G3m=np.array(rg_rr_ver["G3m"]), rg_ver_G3=np.array(rg_rr_ver["G3"]),
        rg_infB_strict_G3m=np.array(rg_infB_strict["G3m"]), rg_infB_strict_G3=np.array(rg_infB_strict["G3"]),
        rg_infB_ver_G3m=np.array(rg_infB_ver["G3m"]), rg_infB_ver_G3=np.array(rg_infB_ver["G3"]),
    )
    print("Cached neural RR arrays to data/audit/cached_neural_rr.npz")
    # Summarize S_therapeutic (n=67)
    s_ther_table = {}
    for m in ("2Hop", "ResourceAlloc", "LogReg_GraphML", "HistGB_GraphML"):
        s_ther_table[m] = {
            "G0": summarize_ranks(gml_g0[m][2]),
            "G3_minus_C": summarize_ranks(gml_g3m[m][2]),
            "G3": summarize_ranks(gml_g3[m][2]),
        }
    # Ensemble-averaged MRR & seed-mean±std for DistMult & HeteroRGCN
    for name, rr_dict in [("DistMult_5seed", dm_rr_ther), ("HeteroRGCN_5seed", rg_rr_ther)]:
        s_ther_table[name] = {}
        for e in ("G0", "G3m", "G3"):
            seed_mrrs = [float(np.mean(x)) for x in rr_dict[e]]
            seed_h10s = [float(np.mean(x >= 0.1)) for x in rr_dict[e]]
            s_ther_table[name][e] = {
                "MRR_mean": round(float(np.mean(seed_mrrs)), 4),
                "MRR_std": round(float(np.std(seed_mrrs)), 4),
                "Hits@10_mean": round(float(np.mean(seed_h10s)), 4),
            }

    # Setting B summary (RGCN trained on G0, evaluated on G3m / G3)
    rgcn_settingB = {}
    for cname, d_s, d_v, d_t in [
        ("SettingA_Retrained", rg_rr_strict, rg_rr_ver, rg_rr_ther),
        ("SettingB_G0Weights_ContempInf", rg_infB_strict, rg_infB_ver, rg_infB_ther),
    ]:
        rgcn_settingB[cname] = {}
        for cohort_lbl, dd in [("S_strict", d_s), ("S_verified", d_v), ("S_therapeutic", d_t)]:
            rgcn_settingB[cname][cohort_lbl] = {}
            for e in ("G3m", "G3"):
                mrrs = [float(np.mean(x)) for x in dd[e]]
                rgcn_settingB[cname][cohort_lbl][e] = {
                    "MRR_mean": round(float(np.mean(mrrs)), 4),
                    "MRR_std": round(float(np.std(mrrs)), 4),
                }

    # 3. Concern 5: 10,000-bootstrap CIs using 5-seed ensemble-averaged per-pair RR for neural models!
    d_strict = np.array([d for d, _ in pos_strict])
    s_strict = np.array([s for _, s in pos_strict])
    d_ver = np.array([d for d, _ in pos_ver])
    s_ver = np.array([s for _, s in pos_ver])
    d_ther = d_ver[therapeutic_mask]
    s_ther = s_ver[therapeutic_mask]

    dm_ens_strict = {e: np.mean(dm_rr_strict[e], axis=0) for e in ("G0", "G3m", "G3")}
    dm_ens_ver = {e: np.mean(dm_rr_ver[e], axis=0) for e in ("G0", "G3m", "G3")}
    dm_ens_ther = {e: np.mean(dm_rr_ther[e], axis=0) for e in ("G0", "G3m", "G3")}
    rg_ens_strict = {e: np.mean(rg_rr_strict[e], axis=0) for e in ("G0", "G3m", "G3")}
    rg_ens_ver = {e: np.mean(rg_rr_ver[e], axis=0) for e in ("G0", "G3m", "G3")}
    rg_ens_ther = {e: np.mean(rg_rr_ther[e], axis=0) for e in ("G0", "G3m", "G3")}

    stats_10k = {}
    for cohort_lbl, idx_pos, cl_d, cl_s, dm_e, rg_e in [
        ("S_strict", 0, d_strict, s_strict, dm_ens_strict, rg_ens_strict),
        ("S_verified", 1, d_ver, s_ver, dm_ens_ver, rg_ens_ver),
        ("S_therapeutic", 2, d_ther, s_ther, dm_ens_ther, rg_ens_ther),
    ]:
        stats_10k[cohort_lbl] = {}
        for mA, mB, a_g0, a_g3m, a_g3, b_e in [
            ("HistGB", "DistMult", 1.0 / gml_g0["HistGB_GraphML"][idx_pos], 1.0 / gml_g3m["HistGB_GraphML"][idx_pos], 1.0 / gml_g3["HistGB_GraphML"][idx_pos], dm_e),
            ("RA", "DistMult", 1.0 / gml_g0["ResourceAlloc"][idx_pos], 1.0 / gml_g3m["ResourceAlloc"][idx_pos], 1.0 / gml_g3["ResourceAlloc"][idx_pos], dm_e),
            ("HistGB", "HeteroRGCN", 1.0 / gml_g0["HistGB_GraphML"][idx_pos], 1.0 / gml_g3m["HistGB_GraphML"][idx_pos], 1.0 / gml_g3["HistGB_GraphML"][idx_pos], rg_e),
        ]:
            # Direct differences on G0 and G3, plus interaction Delta_circ
            diff_g0 = a_g0 - b_e["G0"]
            diff_g3 = a_g3 - b_e["G3"]
            d_circ = (a_g3 - b_e["G3"]) - (a_g3m - b_e["G3m"])
            m0, ci0_d, p0_d, z0_d = clustered_boot_ci_and_p(diff_g0, cl_d, n_boot=10000)
            _, ci0_s, p0_s, z0_s = clustered_boot_ci_and_p(diff_g0, cl_s, n_boot=10000)
            m3, ci3_d, p3_d, z3_d = clustered_boot_ci_and_p(diff_g3, cl_d, n_boot=10000)
            _, ci3_s, p3_s, z3_s = clustered_boot_ci_and_p(diff_g3, cl_s, n_boot=10000)
            mc, cic_d, pc_d, zc_d = clustered_boot_ci_and_p(d_circ, cl_d, n_boot=10000)
            _, cic_s, pc_s, zc_s = clustered_boot_ci_and_p(d_circ, cl_s, n_boot=10000)
            stats_10k[cohort_lbl][f"{mA}_vs_{mB}"] = {
                "Diff_G0": {"est": m0, "Drug_CI": ci0_d, "Drug_p": p0_d, "Drug_lt_1e4": z0_d, "Dis_CI": ci0_s, "Dis_p": p0_s},
                "Diff_G3": {"est": m3, "Drug_CI": ci3_d, "Drug_p": p3_d, "Drug_lt_1e4": z3_d, "Dis_CI": ci3_s, "Dis_p": p3_s},
                "Delta_circ": {"est": mc, "Drug_CI": cic_d, "Drug_p": pc_d, "Drug_lt_1e4": zc_d, "Dis_CI": cic_s, "Dis_p": pc_s, "Dis_lt_1e4": zc_s},
            }

    # 4. Concern 2: Selection bias analysis (S_verified n=105 & S_therapeutic n=75 vs Excluded S_strict n=865)
    dm_mol = pd.read_parquet(DATA_DIR / "25.03_drug_molecule.parquet")
    drug_smiles = dict(zip(dm_mol["id"], dm_mol["canonicalSmiles"]))
    drug_type = dict(zip(dm_mol["id"], dm_mol["drugType"]))
    ot_dis = pd.read_parquet(DATA_DIR / "25.03_disease.parquet")
    dis_name_map = dict(zip(ot_dis["id"], ot_dis["name"]))

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = np.zeros((nD, 1024), dtype=np.float32)
    has_fp = np.zeros(nD, dtype=bool)
    for i, d in enumerate(cand_drugs):
        sm = drug_smiles.get(d)
        if sm and isinstance(sm, str):
            mol = Chem.MolFromSmiles(sm)
            if mol is not None:
                fps[i] = mfg.GetFingerprintAsNumPy(mol)
                has_fp[i] = True
    inter = fps @ fps.T
    norms = fps.sum(axis=1, keepdims=True)
    tanimoto = np.where((norms + norms.T - inter) > 0, inter / np.maximum(norms + norms.T - inter, 1e-8), 0.0).astype(np.float32)
    np.fill_diagonal(tanimoto, 0.0)
    known_t0_p34_by_dis = {}
    for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"]):
        if d in d_map:
            known_t0_p34_by_dis.setdefault(s_map[s], []).append(d_map[d])

    # Max phase in t1 for each strict pair
    kd_t1_maxp = kd_t1.groupby(["drugId", "diseaseId"])["phase"].max().to_dict()

    ver_set = set(verified_list)
    ther_set = set(therapeutic_list)

    def cohort_profile(pairs_raw, label):
        small_mol = sum(1 for d, _ in pairs_raw if drug_type.get(d) == "Small molecule")
        antibody = sum(1 for d, _ in pairs_raw if drug_type.get(d) == "Antibody")
        p4 = sum(1 for d, s in pairs_raw if kd_t1_maxp.get((d, s), 3) >= 4)
        g0_2hop = [float(M2_g0[d_map[d], s_map[s]]) for d, s in pairs_raw]
        g0_dd = [float(d_deg_g0[d_map[d]]) for d, _ in pairs_raw]
        g0_sd = [float(s_deg_g0[s_map[s]]) for _, s in pairs_raw]
        max_sims = []
        missing_sm = 0
        for d, s in pairs_raw:
            di, si = d_map[d], s_map[s]
            if not has_fp[di]:
                missing_sm += 1
                continue
            ref = known_t0_p34_by_dis.get(si, [])
            max_sims.append(float(tanimoto[di, ref].max()) if ref else 0.0)
        ta_counts = {}
        for _, s in pairs_raw:
            nm = str(dis_name_map.get(s, "")).lower()
            if any(k in nm for k in ("cancer", "carcinoma", "leukemia", "lymphoma", "sarcoma", "melanoma", "glioma", "myeloma", "tumor", "neoplasm")):
                ta = "Oncology"
            elif any(k in nm for k in ("covid", "virus", "viral", "infection", "bacterial", "sepsis", "influenza", "hepatitis", "hiv", "malaria", "tuberculosis")):
                ta = "Infectious"
            elif any(k in nm for k in ("depression", "schizophrenia", "bipolar", "anxiety", "ptsd", "stress", "autism", "alzheimer", "parkinson", "epilep", "migraine", "stroke", "pain", "agitation", "attention", "suicide", "dependence", "sleep", "neuro")):
                ta = "Neuro/Psych"
            elif any(k in nm for k in ("heart", "cardio", "arteri", "fibrillation", "hypertension", "hypotension", "diabetes", "obesity", "metabolic", "steatohepatitis", "hypoglycemia", "gout", "cholesterol")):
                ta = "Cardio/Metabolic"
            elif any(k in nm for k in ("arthritis", "asthma", "eczema", "psoriasis", "lupus", "colitis", "crohn", "sjogren", "myasthenia", "graft versus host", "bronchiectasis", "pulmonary", "inflammatory")):
                ta = "Immune/Pulmonary"
            else:
                ta = "Other/Rare"
            ta_counts[ta] = ta_counts.get(ta, 0) + 1
        top_ta = {k: round(100 * v / len(pairs_raw), 1) for k, v in sorted(ta_counts.items(), key=lambda x: -x[1])}
        n = len(pairs_raw)
        return {
            "n": n,
            "pct_small_molecule": round(100 * small_mol / n, 1),
            "pct_antibody": round(100 * antibody / n, 1),
            "pct_phase4": round(100 * p4 / n, 1),
            "pct_zero_2hop_G0": round(100 * sum(1 for x in g0_2hop if x == 0) / n, 1),
            "mean_2hop_G0": round(float(np.mean(g0_2hop)), 2),
            "mean_drug_deg_G0": round(float(np.mean(g0_dd)), 2),
            "mean_dis_deg_G0": round(float(np.mean(g0_sd)), 2),
            "pct_missing_SMILES": round(100 * missing_sm / n, 1),
            "mean_ECFP4_MaxSim": round(float(np.mean(max_sims)) if max_sims else 0.0, 3),
            "therapeutic_area_pct": top_ta,
        }

    excluded_strict = [p for p in strict_p34 if p not in ver_set]
    sel_bias = {
        "S_strict_all": cohort_profile(strict_p34, "S_strict"),
        "S_verified": cohort_profile(verified_list, "S_verified"),
        "S_therapeutic": cohort_profile(therapeutic_list, "S_therapeutic"),
        "Excluded_from_S_verified": cohort_profile(excluded_strict, "Excluded"),
    }

    # Graph node/edge counts by regime (Concern 4)
    graph_stats = {
        "n_cand_drugs_D_t0": nD,
        "n_targets_union": nT,
        "n_diseases_union": nS,
        "n_train_pos_Phase34_t0": len(train_pos),
        "edges_DT_t0": len(dt_t0),
        "edges_DT_t1": len(dt_t1),
        "edges_TS_G0": len(ts_g0),
        "edges_TS_G1": len(ts_g1),
        "edges_TS_G3_minus_DirectCirc": len(ts_g3_minus),
        "edges_TS_G3": len(ts_g3),
    }

    out = {
        "S_therapeutic_role_breakdown": role_counts,
        "S_therapeutic_n75_results": s_ther_table,
        "RGCN_SettingA_vs_SettingB": rgcn_settingB,
        "Stats_10k_Bootstrap_Ensemble": stats_10k,
        "Selection_Bias_Profile": sel_bias,
        "Graph_Regime_Stats": graph_stats,
    }
    with open(DATA_DIR / "comprehensive_ismb_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved comprehensive_ismb_audit.json!")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

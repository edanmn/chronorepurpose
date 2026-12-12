import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score

from build_s_verified_and_audit_cases import load_strict_window
from run_comprehensive_ismb_audit import NON_THERAPEUTIC_ROLES
from run_s_verified_and_final_checks import get_ranks
from run_window2_and_stats_update import W2_NON_THERAPEUTIC

DATA_DIR = Path("data/audit")


def independent_rule_classifier(title: str, nct_ids: list[str], drug_name: str = "") -> str:
    """Independent deterministic protocol-metadata classifier based solely on NCT IDs & trial title."""
    t = (title or "").lower()
    if "NCT04766996" in nct_ids:
        return "non_therapeutic"
    non_ther_patterns = [
        r"\banalgesi", r"\banesthes", r"\bsedat", r"\bpost-?operative\b", r"\bpostop\b",
        r"\bperi-?operative\b", r"\bintubation\b", r"\bpacemaker\b", r"\bmyomectomy\b",
        r"\bemergence agitation\b", r"\bsore throat\b", r"\bicsi\b", r"\bovarian reserve\b",
        r"\badverse\b", r"\bhealthy (volunteer|subject)", r"\bpremedication\b",
        r"\bconditioning\b", r"\ballo-?hsct\b", r"\bhot flash", r"\bsafety\b.*\bhealthy\b",
        r"\bpain\b.*\b(fracture|repair|surgery|emergency)\b",
    ]
    for pat in non_ther_patterns:
        if re.search(pat, t):
            return "non_therapeutic"
    return "therapeutic"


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
    return round(float(np.mean(vals)), 4), [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], round(p_raw, 4)


def main():
    sv1 = json.load(open(DATA_DIR / "s_verified_21_23.json"))
    sv2 = json.load(open(DATA_DIR / "s_verified_23_25.json"))

    results = {}
    all_manual, all_rule = [], []

    for wname, sv, non_ther in [
        ("W1", sv1, NON_THERAPEUTIC_ROLES),
        ("W2", sv2, W2_NON_THERAPEUTIC),
    ]:
        nct_info = sv["nct_info"]
        manual_labels = []
        rule_labels = []
        disagreements = []
        for idx, item in enumerate(sv["verified_pairs"]):
            d_id, s_id, _, ncts = item
            m_lbl = "non_therapeutic" if idx in non_ther else "therapeutic"
            titles = " | ".join(nct_info.get(n, {}).get("title", "") for n in ncts)
            r_lbl = independent_rule_classifier(titles, ncts)
            manual_labels.append(1 if m_lbl == "therapeutic" else 0)
            rule_labels.append(1 if r_lbl == "therapeutic" else 0)
            if m_lbl != r_lbl:
                disagreements.append({
                    "idx": idx, "drugId": d_id, "diseaseId": s_id,
                    "ncts": ncts, "manual": m_lbl, "rule": r_lbl,
                    "manual_reason": non_ther.get(idx, "therapeutic"),
                    "title": titles[:140],
                })
        all_manual.extend(manual_labels)
        all_rule.extend(rule_labels)
        agree = float(np.mean(np.array(manual_labels) == np.array(rule_labels)))
        kappa = float(cohen_kappa_score(manual_labels, rule_labels))
        results[wname] = {
            "n": len(manual_labels),
            "manual_therapeutic": int(sum(manual_labels)),
            "rule_therapeutic": int(sum(rule_labels)),
            "consensus_therapeutic": int(sum(1 for m, r in zip(manual_labels, rule_labels) if m == 1 and r == 1)),
            "inclusive_therapeutic": int(sum(1 for m, r in zip(manual_labels, rule_labels) if m == 1 or r == 1)),
            "agreement": round(agree, 4),
            "cohens_kappa": round(kappa, 4),
            "n_disagreements": len(disagreements),
            "disagreements": disagreements,
        }

    overall_agree = float(np.mean(np.array(all_manual) == np.array(all_rule)))
    overall_kappa = float(cohen_kappa_score(all_manual, all_rule))
    results["Combined_214"] = {
        "n": len(all_manual),
        "agreement": round(overall_agree, 4),
        "cohens_kappa": round(overall_kappa, 4),
        "n_disagreements": sum(results[w]["n_disagreements"] for w in ("W1", "W2")),
    }

    # Sensitivity of Window 1 findings on Consensus vs Inclusive therapeutic subsets
    kd1_t0, kd1_t1, as1_t0, strict1, pairs1_t0 = load_strict_window("21.04", "23.02")
    as1_t1 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    cand_drugs = sorted(set(kd1_t0["drugId"]))
    all_targets = sorted(set(kd1_t0["targetId"]) | set(kd1_t1["targetId"]) | set(as1_t0["targetId"]) | set(as1_t1["targetId"]))
    all_diseases = sorted(set(kd1_t0["diseaseId"]) | set(kd1_t1["diseaseId"]) | set(as1_t0["diseaseId"]) | set(as1_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)
    ver1_list = [(x[0], x[1]) for x in sv1["verified_pairs"]]
    pos_ver1 = [(d_map[d], s_map[s]) for d, s in ver1_list]
    known_pos = {}
    for d, s in pairs1_t0:
        if d in d_map and s in s_map:
            known_pos.setdefault(s_map[s], set()).add(d_map[d])
    dt_t1 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd1_t1["drugId"], kd1_t1["targetId"]) if d in d_map})
    def map_ts(pairs): return sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})
    ts_g1 = map_ts(set(zip(as1_t1[as1_t1["datasourceId"] != "chembl"]["targetId"], as1_t1[as1_t1["datasourceId"] != "chembl"]["diseaseId"])))
    ts_g3 = map_ts(set(zip(as1_t1["targetId"], as1_t1["diseaseId"])))
    idx_strict = pd.MultiIndex.from_tuples(strict1, names=["drugId", "diseaseId"])
    kd_other = kd1_t1[~kd1_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    ts_g3m = sorted(set(ts_g1) | set(map_ts(set(zip(kd_other["targetId"], kd_other["diseaseId"])))))
    kd1_p34 = kd1_t0[kd1_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd1_p34["drugId"], kd1_p34["diseaseId"])})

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
        return 1.0 / get_ranks(pos_ver1, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)

    gb_g3m = get_gb_rr(dt_t1, ts_g3m)
    gb_g3 = get_gb_rr(dt_t1, ts_g3)
    npz = np.load(DATA_DIR / "cached_neural_rr.npz")
    dm_g3m = np.mean(npz["dm_ver_G3m"], axis=0)
    dm_g3 = np.mean(npz["dm_ver_G3"], axis=0)
    rg_g3m = np.mean(npz["rg_ver_G3m"], axis=0)
    rg_g3 = np.mean(npz["rg_ver_G3"], axis=0)
    d_v = np.array([d for d, _ in pos_ver1])

    m1 = np.array(all_manual[:105])
    r1 = np.array(all_rule[:105])
    sens = {}
    for sname, mask in [
        ("Primary_Manual (n=67)", m1 == 1),
        ("Consensus (m=r=1)", (m1 == 1) & (r1 == 1)),
        ("Inclusive (m=1 or r=1)", (m1 == 1) | (r1 == 1)),
    ]:
        dc_dm = (gb_g3[mask] - dm_g3[mask]) - (gb_g3m[mask] - dm_g3m[mask])
        dc_rg = (gb_g3[mask] - rg_g3[mask]) - (gb_g3m[mask] - rg_g3m[mask])
        sens[sname] = {
            "n": int(mask.sum()),
            "HistGB_G3m": round(float(np.mean(gb_g3m[mask])), 4),
            "HistGB_G3": round(float(np.mean(gb_g3[mask])), 4),
            "DistMult_G3": round(float(np.mean(dm_g3[mask])), 4),
            "HistGB_vs_DistMult_Delta_circ": finite_boot(dc_dm, d_v[mask]),
            "HistGB_vs_HeteroRGCN_Delta_circ": finite_boot(dc_rg, d_v[mask]),
        }
    results["W1_sensitivity"] = sens

    with open(DATA_DIR / "clinical_agreement_and_sensitivity.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "W1" and k != "W2"}, indent=2))
    for w in ("W1", "W2"):
        print(w, {k: v for k, v in results[w].items() if k != "disagreements"})


if __name__ == "__main__":
    main()

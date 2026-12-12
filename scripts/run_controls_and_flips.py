import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from build_s_verified_and_audit_cases import load_strict_window
from run_comprehensive_ismb_audit import NON_THERAPEUTIC_ROLES, summarize_ranks
from run_s_verified_and_final_checks import get_ranks

DATA_DIR = Path("data/audit")


def main():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("21.04", "23.02")
    as_t1 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    sv_data = json.load(open(DATA_DIR / "s_verified_21_23.json"))
    verified_list = [(x[0], x[1]) for x in sv_data["verified_pairs"]]
    verified_ncts = {(x[0], x[1]): (x[2], x[3]) for x in sv_data["verified_pairs"]}
    nct_info = sv_data["nct_info"]

    therapeutic_mask = np.array([NON_THERAPEUTIC_ROLES.get(i, "therapeutic") == "therapeutic" for i in range(len(verified_list))], dtype=bool)

    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_strict = [(d_map[d], s_map[s]) for d, s in strict_p34]
    pos_ver = [(d_map[d], s_map[s]) for d, s in verified_list]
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
    kd_held = kd_t1[kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    kd_other = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]

    ts_held_chembl = set(map_ts(set(zip(kd_held["targetId"], kd_held["diseaseId"]))))
    ts_other_chembl = set(map_ts(set(zip(kd_other["targetId"], kd_other["diseaseId"]))))

    ts_g2a = sorted(set(ts_g0) | ts_held_chembl)
    ts_g2b = sorted(set(ts_g0) | ts_other_chembl)
    ts_g3m = sorted(set(ts_g1) | ts_other_chembl)

    # G4: G0 + degree-matched random (t, s) edges matching |ts_held_chembl - set(ts_g0)|
    extra_held = list(ts_held_chembl - set(ts_g0))
    rng = np.random.default_rng(42)
    g0_set = set(ts_g0)
    rand_edges = set()
    ts_g4_t = [t for t, _ in extra_held]
    all_s_pool = [s for _, s in ts_g3]
    for t in ts_g4_t:
        while True:
            s_rand = int(all_s_pool[rng.integers(0, len(all_s_pool))])
            if (t, s_rand) not in g0_set and (t, s_rand) not in rand_edges:
                rand_edges.add((t, s_rand))
                break
    ts_g4 = sorted(g0_set | rand_edges)

    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    def eval_regime(dt_e, ts_e):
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

        rng_l = np.random.default_rng(42)
        tps = set(train_pos)
        tneg = []
        while len(tneg) < len(train_pos) * 3:
            ds = rng_l.integers(0, nD, size=len(train_pos))
            ss = rng_l.integers(0, nS, size=len(train_pos))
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

        gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(fp(tp_all), y)

        out = {}
        rks = {}
        for mname, fn in [
            ("2Hop", lambda s: M_2hop[:, s].toarray().ravel()),
            ("ResourceAlloc", lambda s: M_ra[:, s].toarray().ravel()),
            ("HistGB_GraphML", lambda s: gb.predict_proba(fd(s))[:, 1]),
        ]:
            rk_s = get_ranks(pos_strict, fn, known_pos)
            rk_v = get_ranks(pos_ver, fn, known_pos)
            rk_t = rk_v[therapeutic_mask]
            out[mname] = {"S_strict": summarize_ranks(rk_s), "S_therapeutic": summarize_ranks(rk_t)}
            rks[mname] = rk_v
        return out, rks

    controls = {}
    rks_by_reg = {}
    for reg_name, dt_e, ts_e in [
        ("G0", dt_t0, ts_g0),
        ("G1", dt_t0, ts_g1),
        ("G2a_DirectCirc", dt_t0, ts_g2a),
        ("G2b_OtherDrugChEMBL", dt_t0, ts_g2b),
        ("G4_RandomMatched", dt_t0, ts_g4),
        ("G3_minus_DirectCirc", dt_t1, ts_g3m),
        ("G3_Unmodified", dt_t1, ts_g3),
    ]:
        print("Evaluating", reg_name)
        controls[reg_name], rks_by_reg[reg_name] = eval_regime(dt_e, ts_e)

    # Find genuine S_verified candidate flips strictly within [2021-05, 2023-02] using HistGB_GraphML or ResourceAlloc
    ot_dis = pd.read_parquet(DATA_DIR / "25.03_disease.parquet")
    dis_name = dict(zip(ot_dis["id"], ot_dis["name"]))
    kd_meta = pd.read_parquet(DATA_DIR / "23.02_kd_meta.parquet")
    drug_name = dict(zip(kd_meta["drugId"], kd_meta["prefName"]))

    flips = []
    for idx, (d, s) in enumerate(verified_list):
        sd, ns = verified_ncts[(d, s)]
        if not ("2021-05" <= sd <= "2023-02"):
            continue
        r3 = float(rks_by_reg["G3_Unmodified"]["HistGB_GraphML"][idx])
        r3m = float(rks_by_reg["G3_minus_DirectCirc"]["HistGB_GraphML"][idx])
        if r3 <= 50 and (r3m - r3) >= 150:
            role = NON_THERAPEUTIC_ROLES.get(idx, "therapeutic")
            flips.append({
                "idx": idx,
                "drugName": str(drug_name.get(d, d)),
                "diseaseName": str(dis_name.get(s, s)),
                "earliest_start": sd,
                "nct": ns[0],
                "title": nct_info.get(ns[0], {}).get("title", ""),
                "role": role,
                "rank_G3": r3,
                "rank_G3_minus_DirectCirc": r3m,
            })
    flips.sort(key=lambda x: -(x["rank_G3_minus_DirectCirc"] - x["rank_G3"]))

    out = {"controls": controls, "verified_window_flips": flips}
    with open(DATA_DIR / "controls_g1_g2a_g2b_g4.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved controls_g1_g2a_g2b_g4.json! Flips found:", len(flips))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

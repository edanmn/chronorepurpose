import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})
DATA_DIR = Path("data/audit")


def fetch_with_retry(url: str, max_tries: int = 8, timeout: int = 60) -> bytes:
    for attempt in range(max_tries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 15))
                continue
            r.raise_for_status()
        except Exception:
            if attempt == max_tries - 1:
                raise
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Failed {url}")


def download_ot_table(release: str, table_relpath: str, out_name: str, cols: list[str] | None = None) -> pd.DataFrame:
    out_path = DATA_DIR / f"{release}_{out_name}.parquet"
    if out_path.exists():
        print(f"[cache] {out_path}")
        return pd.read_parquet(out_path)
    base_url = f"https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/{release}/{table_relpath}"
    html = fetch_with_retry(base_url).decode("utf-8", errors="ignore")
    parts = sorted(set(re.findall(r'href="([^"]+\.parquet)"', html)))
    if not parts:
        raise RuntimeError(f"No parquet parts at {base_url}")
    print(f"[fetch] {release}/{out_name}: {len(parts)} parts")

    def _get(p: str) -> pd.DataFrame:
        raw = fetch_with_retry(f"{base_url.rstrip('/')}/{p}")
        return pd.read_parquet(io.BytesIO(raw), columns=cols)

    dfs = [None] * len(parts)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_get, p): i for i, p in enumerate(parts)}
        for fut in as_completed(futs):
            dfs[futs[fut]] = fut.result()
    df = pd.concat(dfs, ignore_index=True)
    df.to_parquet(out_path, index=False)
    print(f"[saved] {out_path} ({len(df):,} rows)")
    return df


def filtered_rank_eval(
    pos_idx: list[tuple[int, int]],
    score_fn,
    known_pos_by_disease: dict[int, set[int]],
    n_cand: int,
    seed: int = 42,
    n_boot: int = 500,
) -> dict:
    ranks = np.empty(len(pos_idx), dtype=float)
    zero_ties = 0
    by_dis: dict[int, list[tuple[int, int]]] = {}
    for idx_p, (d, s) in enumerate(pos_idx):
        by_dis.setdefault(s, []).append((idx_p, d))

    pos_drugs = np.array([d for d, _ in pos_idx])
    for s, items in by_dis.items():
        scores = score_fn(s).copy()
        known = known_pos_by_disease.get(s, set())
        test_d_set = {d for _, d in items}
        # Mask other known positives for this disease (filtered ranking!)
        mask_idx = [kd for kd in known if kd not in test_d_set]
        if mask_idx:
            scores[mask_idx] = -np.inf
        for idx_p, d in items:
            # Also mask other test positives for same disease when ranking d
            ts = scores[d]
            if ts == 0.0:
                zero_ties += 1
            other_test = [od for od in test_d_set if od != d]
            sc_vec = scores
            if other_test:
                sc_vec = scores.copy()
                sc_vec[other_test] = -np.inf
            strictly_better = int(np.sum(sc_vec > ts))
            tied = int(np.sum(sc_vec == ts))
            ranks[idx_p] = strictly_better + (tied + 1) / 2.0

    mrr = float(np.mean(1.0 / ranks))
    h10 = float(np.mean(ranks <= 10))
    h50 = float(np.mean(ranks <= 50))

    # Drug-clustered bootstrap
    rng = np.random.default_rng(seed)
    unique_drugs = np.unique(pos_drugs)
    drug_idx = [np.where(pos_drugs == d)[0] for d in unique_drugs]
    n_u = len(unique_drugs)
    boot_mrr = np.empty(n_boot)
    boot_h10 = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(0, n_u, size=n_u)
        idx = np.concatenate([drug_idx[c] for c in chosen])
        rb = ranks[idx]
        boot_mrr[b] = np.mean(1.0 / rb)
        boot_h10[b] = np.mean(rb <= 10)

    return {
        "n_pairs": len(pos_idx),
        "n_drugs": int(n_u),
        "n_cand_universe": n_cand,
        "pct_zero_score": round(100.0 * zero_ties / max(len(pos_idx), 1), 1),
        "MRR": round(mrr, 4),
        "MRR_95CI": [round(float(np.percentile(boot_mrr, 2.5)), 4), round(float(np.percentile(boot_mrr, 97.5)), 4)],
        "Hits@10": round(h10, 4),
        "Hits@10_95CI": [round(float(np.percentile(boot_h10, 2.5)), 4), round(float(np.percentile(boot_h10, 97.5)), 4)],
        "Hits@50": round(h50, 4),
    }


def audit_window(t0: str, t1: str, kd_t0: pd.DataFrame, kd_t1: pd.DataFrame, as_t0: pd.DataFrame, as_t1: pd.DataFrame) -> dict:
    print(f"\n================ WINDOW {t0} -> {t1} ================")
    pairs_t0 = set(zip(kd_t0["drugId"], kd_t0["diseaseId"]))
    drugs_t0 = set(kd_t0["drugId"])
    dis_t0 = set(kd_t0["diseaseId"]) | set(as_t0["diseaseId"])

    # Build drug -> all t0 diseases and their ancestors
    drug_t0_dis: dict[str, set[str]] = {}
    for d, s in zip(kd_t0["drugId"], kd_t0["diseaseId"]):
        drug_t0_dis.setdefault(d, set()).add(s)
    # Also map disease -> ancestors from t1 (and t0)
    dis_ancestors: dict[str, set[str]] = {}
    for df in (kd_t0, kd_t1):
        if "ancestors" in df.columns:
            for s, ancs in zip(df["diseaseId"], df["ancestors"]):
                if ancs is not None:
                    dis_ancestors.setdefault(s, set()).update(str(a) for a in ancs)

    kd_t1_p34 = kd_t1[kd_t1["phase"] >= 3]
    novel_p34 = sorted({(d, s) for d, s in zip(kd_t1_p34["drugId"], kd_t1_p34["diseaseId"]) if (d, s) not in pairs_t0})

    # Issue B breakdown
    n_new_drug = 0
    n_new_dis = 0
    n_ont_overlap = 0
    strict_p34 = []
    for d, s in novel_p34:
        if d not in drugs_t0:
            n_new_drug += 1
            continue
        if s not in dis_t0:
            n_new_dis += 1
            continue
        t0_ds = drug_t0_dis.get(d, set())
        s_ancs = dis_ancestors.get(s, set())
        # Check if s is an ancestor of any t0 disease of d, or any t0 disease of d is an ancestor of s
        overlap = bool(t0_ds & s_ancs) or any(s in dis_ancestors.get(td, set()) for td in t0_ds)
        if overlap:
            n_ont_overlap += 1
            continue
        strict_p34.append((d, s))

    integrity = {
        "total_novel_p34": len(novel_p34),
        "excluded_new_drug_not_in_t0": n_new_drug,
        "excluded_new_disease_not_in_t0": n_new_dis,
        "excluded_ontology_ancestor_overlap": n_ont_overlap,
        "strict_repurposing_pairs": len(strict_p34),
    }
    print("  Integrity breakdown:", integrity)

    # Candidate universe = strictly drugs present in t0 with >= 1 target in t0
    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))

    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_idx = [(d_map[d], s_map[s]) for d, s in strict_p34]
    known_pos_by_dis: dict[int, set[int]] = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_pos_by_dis.setdefault(s_map[s], set()).add(d_map[d])

    # Build DT_t0 and DT_t1 (restricted to cand_drugs so candidate universe is fixed at |D_t0|)
    def make_dt(kd_df: pd.DataFrame) -> sparse.csr_matrix:
        pts = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_df["drugId"], kd_df["targetId"]) if d in d_map})
        r, c = zip(*pts)
        return sparse.csr_matrix((np.ones(len(pts), dtype=np.float32), (r, c)), shape=(nD, nT))

    def make_ts(pairs: set[tuple[str, str]]) -> sparse.csr_matrix:
        pts = sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})
        if not pts:
            return sparse.csr_matrix((nT, nS), dtype=np.float32)
        r, c = zip(*pts)
        return sparse.csr_matrix((np.ones(len(pts), dtype=np.float32), (r, c)), shape=(nT, nS))

    DT_t0 = make_dt(kd_t0)
    DT_t1 = make_dt(kd_t1)

    # Issue A: Natural leakage in unmodified G3 vs (G3 \ Direct_Circ) vs G1 vs G0
    ts_g0 = set(zip(as_t0[as_t0["datasourceId"] != "chembl"]["targetId"], as_t0[as_t0["datasourceId"] != "chembl"]["diseaseId"]))
    ts_g1 = set(zip(as_t1[as_t1["datasourceId"] != "chembl"]["targetId"], as_t1[as_t1["datasourceId"] != "chembl"]["diseaseId"]))
    ts_g3 = set(zip(as_t1["targetId"], as_t1["diseaseId"]))

    # Identify (t, s) derived from strict_p34 in t1
    idx_strict = pd.MultiIndex.from_tuples(strict_p34, names=["drugId", "diseaseId"])
    kd_t1_idx = kd_t1.set_index(["drugId", "diseaseId"])
    kd_strict = kd_t1_idx.loc[kd_t1_idx.index.intersection(idx_strict)].reset_index()
    ts_strict_chembl = set(zip(kd_strict["targetId"], kd_strict["diseaseId"]))

    # Also check (t, s) derived from other t1 chembl drugs (non-strict test)
    kd_other_chembl = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    ts_other_chembl = set(zip(kd_other_chembl["targetId"], kd_other_chembl["diseaseId"]))

    # G3 \ Direct_Circ: keep non-chembl t1 + chembl from other drugs; remove ONLY chembl edges solely derived from strict_p34!
    ts_g3_minus_direct = ts_g1 | ts_other_chembl

    # Train supervised ML on t0
    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"]) if d in d_map})
    train_pos_set = set(train_pos)
    rng = np.random.default_rng(42)
    train_neg = []
    while len(train_neg) < len(train_pos) * 3:
        ds = rng.integers(0, nD, size=len(train_pos))
        ss = rng.integers(0, nS, size=len(train_pos))
        for d, s in zip(ds, ss):
            if (int(d), int(s)) not in train_pos_set:
                train_neg.append((int(d), int(s)))
                if len(train_neg) >= len(train_pos) * 3:
                    break
    train_pairs = train_pos + train_neg
    y_tr = np.array([1] * len(train_pos) + [0] * len(train_neg))

    def eval_env(DT: sparse.csr_matrix, TS: sparse.csr_matrix, env_name: str) -> dict:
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

        def feat_pairs(pairs):
            ds = np.array([p[0] for p in pairs])
            ss = np.array([p[1] for p in pairs])
            f2 = np.asarray(M_2hop[ds, ss]).ravel()
            fra = np.asarray(M_ra[ds, ss]).ravel()
            fcos = f2 * inv_d[ds] * inv_s[ss]
            fsvd = np.sum(emb_D_n[ds] * emb_S_n[ss], axis=1)
            return np.column_stack([np.log1p(f2), np.log1p(fra), fcos, fsvd, np.log1p(d_deg[ds]), np.log1p(s_deg[ss])])

        def feat_dis(s: int):
            f2 = M_2hop[:, s].toarray().ravel()
            fra = M_ra[:, s].toarray().ravel()
            fcos = f2 * inv_d * inv_s[s]
            fsvd = emb_D_n @ emb_S_n[s]
            return np.column_stack([np.log1p(f2), np.log1p(fra), fcos, fsvd, np.log1p(d_deg), np.full(nD, np.log1p(s_deg[s]), dtype=np.float32)])

        X_tr = feat_pairs(train_pairs)
        lr = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(X_tr, y_tr)

        scorers = {
            "2Hop": lambda s: M_2hop[:, s].toarray().ravel(),
            "ResourceAlloc": lambda s: M_ra[:, s].toarray().ravel(),
            "LogReg_GraphML": lambda s: lr.predict_proba(feat_dis(s))[:, 1],
            "HistGB_GraphML": lambda s: gb.predict_proba(feat_dis(s))[:, 1],
        }
        out_env = {}
        for mname, fn in scorers.items():
            out_env[mname] = filtered_rank_eval(pos_idx, fn, known_pos_by_dis, nD)
            r = out_env[mname]
            print(f"    [{env_name:15s}] {mname:15s}: MRR={r['MRR']} {r['MRR_95CI']} | H@10={r['Hits@10']} {r['Hits@10_95CI']} | zero%={r['pct_zero_score']}")
        return out_env

    # Random baseline expectation on filtered universe
    rand_h10 = round(10.0 / nD, 4)
    rand_mrr = round(float(np.mean(1.0 / np.arange(1, nD + 1))), 4)

    return {
        "integrity": integrity,
        "random_baseline": {"n_cand": nD, "MRR": rand_mrr, "Hits@10": rand_h10},
        "G0_clean_hist": eval_env(DT_t0, make_ts(ts_g0), "G0_clean_hist"),
        "G1_indep_new_bio": eval_env(DT_t0, make_ts(ts_g1), "G1_indep_new_bio"),
        "G3_minus_DirectCirc": eval_env(DT_t1, make_ts(ts_g3_minus_direct), "G3_minus_Direct"),
        "G3_unmodified": eval_env(DT_t1, make_ts(ts_g3), "G3_unmodified"),
    }


def main():
    # Download full-metadata known_drug for 21.04, 23.02, 25.03, 25.12 (separate cache name _meta.parquet)
    kd_21 = download_ot_table("21.04", "output/etl/parquet/knownDrugsAggregated", "kd_meta",
                              cols=["drugId", "targetId", "diseaseId", "phase", "ancestors", "prefName", "drugType"])
    kd_23 = download_ot_table("23.02", "output/etl/parquet/knownDrugsAggregated", "kd_meta",
                              cols=["drugId", "targetId", "diseaseId", "phase", "ancestors", "prefName", "drugType"])
    kd_2503 = download_ot_table("25.03", "output/known_drug", "kd_meta",
                                cols=["drugId", "targetId", "diseaseId", "phase", "ancestors", "prefName", "drugType"])
    kd_2512 = download_ot_table("25.12", "output/known_drug", "kd_meta",
                                cols=["drugId", "targetId", "diseaseId", "phase", "ancestors", "prefName", "drugType"])

    as_21 = pd.read_parquet(DATA_DIR / "21.04_assoc_ds.parquet")
    as_23 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    as_2503 = pd.read_parquet(DATA_DIR / "25.03_assoc_ds.parquet")
    as_2512 = download_ot_table("25.12", "output/association_by_datasource_direct", "assoc_ds",
                                cols=["datasourceId", "targetId", "diseaseId"])

    results = {
        "21.04_to_23.02": audit_window("21.04", "23.02", kd_21, kd_23, as_21, as_23),
        "23.02_to_25.03": audit_window("23.02", "25.03", kd_23, kd_2503, as_23, as_2503),
        "25.03_to_25.12": audit_window("25.03", "25.12", kd_2503, kd_2512, as_2503, as_2512),
    }
    with open(DATA_DIR / "integrity_and_natural_leakage.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

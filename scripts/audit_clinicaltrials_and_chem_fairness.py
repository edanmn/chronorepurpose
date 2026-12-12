import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD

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


def load_strict_window(t0: str, t1: str):
    kd_t0 = pd.read_parquet(DATA_DIR / f"{t0}_kd_meta.parquet")
    kd_t1 = pd.read_parquet(DATA_DIR / f"{t1}_kd_meta.parquet")
    as_t0 = pd.read_parquet(DATA_DIR / f"{t0}_assoc_ds.parquet")

    pairs_t0 = set(zip(kd_t0["drugId"], kd_t0["diseaseId"]))
    drugs_t0 = set(kd_t0["drugId"])
    dis_t0 = set(kd_t0["diseaseId"]) | set(as_t0["diseaseId"])

    drug_t0_dis = {}
    for d, s in zip(kd_t0["drugId"], kd_t0["diseaseId"]):
        drug_t0_dis.setdefault(d, set()).add(s)
    dis_ancestors = {}
    for df in (kd_t0, kd_t1):
        for s, ancs in zip(df["diseaseId"], df["ancestors"]):
            if ancs is not None:
                dis_ancestors.setdefault(s, set()).update(str(a) for a in ancs)

    kd_t1_p34 = kd_t1[kd_t1["phase"] >= 3]
    novel_p34 = sorted({(d, s) for d, s in zip(kd_t1_p34["drugId"], kd_t1_p34["diseaseId"]) if (d, s) not in pairs_t0})

    strict_p34 = []
    for d, s in novel_p34:
        if d not in drugs_t0 or s not in dis_t0:
            continue
        t0_ds = drug_t0_dis.get(d, set())
        s_ancs = dis_ancestors.get(s, set())
        if bool(t0_ds & s_ancs) or any(s in dis_ancestors.get(td, set()) for td in t0_ds):
            continue
        strict_p34.append((d, s))

    return kd_t0, kd_t1, as_t0, strict_p34, pairs_t0


def audit_clinicaltrials_dates():
    print("\n=== CONCERN B: CLINICALTRIALS.GOV DATE AUDIT (21.04 -> 23.02 S_strict) ===")
    kd23_urls = download_ot_table("23.02", "output/etl/parquet/knownDrugsAggregated", "kd_urls",
                                  cols=["drugId", "diseaseId", "phase", "urls", "prefName"])
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("21.04", "23.02")
    strict_set = set(strict_p34)

    sub = kd23_urls[kd23_urls["phase"] >= 3].copy()
    sub["pair"] = list(zip(sub["drugId"], sub["diseaseId"]))
    sub = sub[sub["pair"].isin(strict_set)]

    pair_ncts: dict[tuple[str, str], set[str]] = {}
    for pair, urls in zip(sub["pair"], sub["urls"]):
        if urls is not None:
            for u in urls:
                if isinstance(u, dict):
                    m = re.search(r"(NCT\d{8})", str(u.get("url", "")))
                    if m:
                        pair_ncts.setdefault(pair, set()).add(m.group(1))

    # Sample 150 strict pairs + ensure the 6 case studies are included
    case_studies = [
        ("CHEMBL4297711", "EFO_0008496"),  # Bulevirtide -> chronic hepatitis
        ("CHEMBL1743087", "EFO_0003921"),  # Vedolizumab -> pouchitis
        ("CHEMBL2108709", "EFO_1000466"),  # Collagenase -> Penile Fibromatosis
        ("CHEMBL1201564", "EFO_0007147"),  # IFN gamma-1b -> anogenital wart
        ("CHEMBL2367706", "EFO_0004607"),  # Sucralfate -> duodenal ulcer
        ("CHEMBL95889", "EFO_0009869"),    # Betaine -> xerostomia
    ]
    rng = np.random.default_rng(42)
    with_nct = sorted([p for p in strict_p34 if p in pair_ncts])
    sample_idx = rng.choice(len(with_nct), size=min(150, len(with_nct)), replace=False)
    sample_pairs = sorted(set([with_nct[i] for i in sample_idx]) | {p for p in case_studies if p in pair_ncts})

    all_ncts = sorted({nct for p in sample_pairs for nct in pair_ncts[p]})
    print(f"  Strict pairs with NCT IDs: {len(with_nct)}/{len(strict_p34)}; querying {len(all_ncts)} NCTs for {len(sample_pairs)} pairs...")

    nct_dates: dict[str, tuple[str, str]] = {}

    def _fetch_nct(nct: str):
        url = f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields=NCTId,StartDateStruct,StudyFirstPostDateStruct"
        try:
            r = SESSION.get(url, timeout=15)
            if r.status_code == 200:
                ps = r.json().get("protocolSection", {})
                sd = ps.get("statusModule", {}).get("startDateStruct", {}).get("date", "")
                fp = ps.get("statusModule", {}).get("studyFirstPostDateStruct", {}).get("date", "")
                return nct, sd, fp
        except Exception:
            pass
        return nct, "", ""

    with ThreadPoolExecutor(max_workers=8) as ex:
        for nct, sd, fp in ex.map(_fetch_nct, all_ncts):
            nct_dates[nct] = (sd, fp)

    def earliest_ym(ncts):
        dates = []
        for n in ncts:
            sd, fp = nct_dates.get(n, ("", ""))
            d = sd or fp
            if d and len(d) >= 7:
                dates.append(d[:7])
        return min(dates) if dates else None

    post_t0, pre_t0, unknown = 0, 0, 0
    for p in sample_pairs:
        if p not in [with_nct[i] for i in sample_idx]:
            continue
        ym = earliest_ym(pair_ncts[p])
        if ym is None:
            unknown += 1
        elif ym >= "2021-04":
            post_t0 += 1
        else:
            pre_t0 += 1

    cs_out = []
    for p in case_studies:
        ncts = sorted(pair_ncts.get(p, set()))
        cs_out.append({"pair": p, "ncts": ncts[:5], "earliest_trial_date": earliest_ym(ncts)})

    ct_res = {
        "strict_pairs_with_nct": len(with_nct),
        "strict_pairs_total": len(strict_p34),
        "random_sample_n": post_t0 + pre_t0 + unknown,
        "post_2021_04_truly_new_trials": post_t0,
        "pre_2021_04_residual_backfill": pre_t0,
        "unknown_date": unknown,
        "pct_residual_backfill_among_dated": round(100.0 * pre_t0 / max(post_t0 + pre_t0, 1), 1),
        "case_studies_earliest_dates": cs_out,
    }
    print("  ClinicalTrials.gov audit:", json.dumps(ct_res, indent=2))
    return ct_res


def audit_chem_sim_fairness(t0="21.04", t1="23.02"):
    print(f"\n=== CONCERN A: FAIR CHEMICAL SIMILARITY & SCAFFOLD AUDIT ({t0} -> {t1}) ===")
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window(t0, t1)
    as_t1 = pd.read_parquet(DATA_DIR / f"{t1}_assoc_ds.parquet")
    dm = pd.read_parquet(DATA_DIR / "25.03_drug_molecule.parquet")
    drug_smiles = dict(zip(dm["id"], dm["canonicalSmiles"]))

    cand_drugs = sorted(set(kd_t0["drugId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    nD = len(cand_drugs)

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = np.zeros((nD, 1024), dtype=np.float32)
    scaffolds = [None] * nD
    has_fp = np.zeros(nD, dtype=bool)
    for i, d in enumerate(cand_drugs):
        sm = drug_smiles.get(d)
        if sm and isinstance(sm, str):
            mol = Chem.MolFromSmiles(sm)
            if mol is not None:
                fps[i] = mfg.GetFingerprintAsNumPy(mol)
                has_fp[i] = True
                try:
                    scaffolds[i] = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
                except Exception:
                    scaffolds[i] = None

    smiles_cand_idx = set(np.where(has_fp)[0])

    inter = fps @ fps.T
    norms = fps.sum(axis=1, keepdims=True)
    union = norms + norms.T - inter
    tanimoto = np.where(union > 0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)
    np.fill_diagonal(tanimoto, 0.0)

    # Build KG features on G0 and G3 for comparison on SMILES-only catalog
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nT, nS = len(all_targets), len(all_diseases)

    def make_dt(kd_df):
        pts = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_df["drugId"], kd_df["targetId"]) if d in d_map})
        r, c = zip(*pts)
        return sparse.csr_matrix((np.ones(len(pts), dtype=np.float32), (r, c)), shape=(nD, nT))

    def make_ts(pairs):
        pts = sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})
        r, c = zip(*pts)
        return sparse.csr_matrix((np.ones(len(pts), dtype=np.float32), (r, c)), shape=(nT, nS))

    DT_t0 = make_dt(kd_t0)
    DT_t1 = make_dt(kd_t1)
    ts_g0 = set(zip(as_t0[as_t0["datasourceId"] != "chembl"]["targetId"], as_t0[as_t0["datasourceId"] != "chembl"]["diseaseId"]))
    ts_g3 = set(zip(as_t1["targetId"], as_t1["diseaseId"]))
    TS_g0 = make_ts(ts_g0)
    TS_g3 = make_ts(ts_g3)

    def ra_mat(DT, TS):
        t_deg = np.asarray(DT.sum(axis=0)).ravel() + np.asarray(TS.sum(axis=1)).ravel()
        inv_deg = np.where(t_deg > 0, 1.0 / np.maximum(t_deg, 1.0), 0.0).astype(np.float32)
        return (DT @ sparse.diags(inv_deg) @ TS).tocsc()

    RA_g0 = ra_mat(DT_t0, TS_g0)
    RA_g3 = ra_mat(DT_t1, TS_g3)

    known_t0_p34_by_dis = {}
    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"]):
        if d in d_map:
            known_t0_p34_by_dis.setdefault(s_map[s], []).append(d_map[d])

    known_all_t0 = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_all_t0.setdefault(s_map[s], set()).add(d_map[d])

    pos_all = [(d_map[d], s_map[s]) for d, s in strict_p34]
    pos_smiles = [(d, s) for d, s in pos_all if d in smiles_cand_idx]
    pos_nosmiles = [(d, s) for d, s in pos_all if d not in smiles_cand_idx]

    def eval_subset(pos_sub, score_fn, restrict_to_smiles=False):
        ranks = []
        by_dis = {}
        for idx_p, (d, s) in enumerate(pos_sub):
            by_dis.setdefault(s, []).append((idx_p, d))
        non_smiles_mask = np.where(~has_fp)[0] if restrict_to_smiles else None
        for s, items in by_dis.items():
            sc = score_fn(s).copy()
            if non_smiles_mask is not None:
                sc[non_smiles_mask] = -np.inf
            known = known_all_t0.get(s, set())
            test_d = {d for _, d in items}
            mask = [kd for kd in known if kd not in test_d]
            if mask:
                sc[mask] = -np.inf
            for _, d in items:
                other = [od for od in test_d if od != d]
                v = sc.copy() if other else sc
                if other:
                    v[other] = -np.inf
                ts = v[d]
                ranks.append(int(np.sum(v > ts)) + (int(np.sum(v == ts)) + 1) / 2.0)
        r = np.array(ranks)
        return {"n": len(r), "MRR": round(float(np.mean(1.0 / r)), 4), "Hits@10": round(float(np.mean(r <= 10)), 4)}

    def score_ecfp(s):
        ref = known_t0_p34_by_dis.get(s, [])
        return tanimoto[:, ref].max(axis=1) if ref else np.zeros(nD, dtype=np.float32)

    # Stratify ECFP4 Hits@10 by MaxSim bin & Murcko scaffold
    sim_bins = {"ge_0.7": [0, 0], "0.4_to_0.7": [0, 0], "lt_0.4": [0, 0]}
    scaf_bins = {"same_scaffold": [0, 0], "novel_scaffold": [0, 0]}
    for d, s in pos_smiles:
        ref = known_t0_p34_by_dis.get(s, [])
        max_sim = float(tanimoto[d, ref].max()) if ref else 0.0
        same_scaf = bool(scaffolds[d] and any(scaffolds[r] == scaffolds[d] for r in ref))
        sc = score_ecfp(s).copy()
        mask = [kd for kd in known_all_t0.get(s, set()) if kd != d]
        if mask:
            sc[mask] = -np.inf
        rk = int(np.sum(sc > sc[d])) + (int(np.sum(sc == sc[d])) + 1) / 2.0
        hit = 1 if rk <= 10 else 0
        b = "ge_0.7" if max_sim >= 0.7 else ("0.4_to_0.7" if max_sim >= 0.4 else "lt_0.4")
        sim_bins[b][0] += 1
        sim_bins[b][1] += hit
        sb = "same_scaffold" if same_scaf else "novel_scaffold"
        scaf_bins[sb][0] += 1
        scaf_bins[sb][1] += hit

    res = {
        "smiles_only_catalog": {
            "ECFP4_MaxSim": eval_subset(pos_smiles, score_ecfp, True),
            "RA_G0": eval_subset(pos_smiles, lambda s: RA_g0[:, s].toarray().ravel(), True),
            "RA_G3": eval_subset(pos_smiles, lambda s: RA_g3[:, s].toarray().ravel(), True),
        },
        "full_catalog_has_smiles_pairs": {
            "ECFP4_MaxSim": eval_subset(pos_smiles, score_ecfp, False),
            "RA_G0": eval_subset(pos_smiles, lambda s: RA_g0[:, s].toarray().ravel(), False),
        },
        "full_catalog_no_smiles_pairs_biologics": {
            "ECFP4_MaxSim": eval_subset(pos_nosmiles, score_ecfp, False),
            "RA_G0": eval_subset(pos_nosmiles, lambda s: RA_g0[:, s].toarray().ravel(), False),
            "RA_G3": eval_subset(pos_nosmiles, lambda s: RA_g3[:, s].toarray().ravel(), False),
        },
        "ecfp4_stratified_sim_bins": {k: {"n": v[0], "hits10": v[1], "rate": round(v[1] / max(v[0], 1), 4)} for k, v in sim_bins.items()},
        "ecfp4_stratified_scaffold": {k: {"n": v[0], "hits10": v[1], "rate": round(v[1] / max(v[0], 1), 4)} for k, v in scaf_bins.items()},
    }
    print(json.dumps(res, indent=2))
    return res


def fix_top10_replacement():
    print("\n=== CONCERN F: EXACT TOP-10 REPLACEMENT FRACTION ===")
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("21.04", "23.02")
    as_t1 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pts_dt1 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t1["drugId"], kd_t1["targetId"]) if d in d_map})
    r_dt, c_dt = zip(*pts_dt1)
    DT_t1 = sparse.csr_matrix((np.ones(len(pts_dt1), dtype=np.float32), (r_dt, c_dt)), shape=(nD, nT))

    def make_ts(pairs):
        pts = sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})
        r, c = zip(*pts)
        return sparse.csr_matrix((np.ones(len(pts), dtype=np.float32), (r, c)), shape=(nT, nS))

    ts_g1 = set(zip(as_t1[as_t1["datasourceId"] != "chembl"]["targetId"], as_t1[as_t1["datasourceId"] != "chembl"]["diseaseId"]))
    ts_g3 = set(zip(as_t1["targetId"], as_t1["diseaseId"]))
    idx_strict = pd.MultiIndex.from_tuples(strict_p34, names=["drugId", "diseaseId"])
    kd_other = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    ts_g3_minus = ts_g1 | set(zip(kd_other["targetId"], kd_other["diseaseId"]))

    def ra_mat(DT, TS):
        t_deg = np.asarray(DT.sum(axis=0)).ravel() + np.asarray(TS.sum(axis=1)).ravel()
        inv_deg = np.where(t_deg > 0, 1.0 / np.maximum(t_deg, 1.0), 0.0).astype(np.float32)
        return (DT @ sparse.diags(inv_deg) @ TS).tocsc()

    M_g3 = ra_mat(DT_t1, make_ts(ts_g3))
    M_cl = ra_mat(DT_t1, make_ts(ts_g3_minus))
    eval_diseases = sorted({s_map[s] for _, s in strict_p34})
    repl = []
    for s in eval_diseases:
        t1 = set(np.argsort(-M_g3[:, s].toarray().ravel())[:10])
        t2 = set(np.argsort(-M_cl[:, s].toarray().ravel())[:10])
        repl.append(1.0 - len(t1 & t2) / 10.0)
    out = {"mean_top10_replacement_frac": round(float(np.mean(repl)), 4), "pct_top10_replaced": round(100.0 * float(np.mean(repl)), 2)}
    print(" ", out)
    return out


def main():
    ct_res = audit_clinicaltrials_dates()
    chem_res = audit_chem_sim_fairness("21.04", "23.02")
    top10_res = fix_top10_replacement()
    with open(DATA_DIR / "reviewer_concerns_abf.json", "w") as f:
        json.dump({"ct_dates": ct_res, "chem_fairness": chem_res, "top10_replacement": top10_res}, f, indent=2)


if __name__ == "__main__":
    main()

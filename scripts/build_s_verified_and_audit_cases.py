import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path("data/audit")
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})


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


def main():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("21.04", "23.02")
    kd23_urls = pd.read_parquet(DATA_DIR / "23.02_kd_urls.parquet")
    strict_set = set(strict_p34)

    sub = kd23_urls[kd23_urls["phase"] >= 3].copy()
    sub["pair"] = list(zip(sub["drugId"], sub["diseaseId"]))
    sub = sub[sub["pair"].isin(strict_set)]

    pair_ncts: dict[tuple[str, str], set[str]] = {}
    for p, urls in zip(sub["pair"], sub["urls"]):
        if urls is not None:
            for u in urls:
                if isinstance(u, dict):
                    m = re.search(r"(NCT\d{8})", str(u.get("url", "")))
                    if m:
                        pair_ncts.setdefault(p, set()).add(m.group(1))

    all_ncts = sorted({n for ns in pair_ncts.values() for n in ns})
    print(f"Total S_strict pairs: {len(strict_p34)}; with NCTs: {len(pair_ncts)}; unique NCTs: {len(all_ncts)}")

    nct_info = {}

    def _fetch(nct: str):
        url = f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields=NCTId,BriefTitle,StartDateStruct,StudyFirstPostDateStruct,ConditionsModule,ArmsInterventionsModule"
        try:
            r = SESSION.get(url, timeout=15)
            if r.status_code == 200:
                ps = r.json().get("protocolSection", {})
                sd = ps.get("statusModule", {}).get("startDateStruct", {}).get("date", "")
                fp = ps.get("statusModule", {}).get("studyFirstPostDateStruct", {}).get("date", "")
                title = ps.get("identificationModule", {}).get("briefTitle", "")
                conds = ps.get("conditionsModule", {}).get("conditions", [])
                intervs = [i.get("name", "") for i in ps.get("armsInterventionsModule", {}).get("interventions", [])]
                return nct, {"start": sd, "first_post": fp, "title": title, "conditions": conds, "interventions": intervs}
        except Exception:
            pass
        return nct, None

    with ThreadPoolExecutor(max_workers=12) as ex:
        for nct, info in ex.map(_fetch, all_ncts):
            if info:
                nct_info[nct] = info

    s_verified = []
    s_backfill = []
    s_undated = []
    for d, s in strict_p34:
        ns = sorted(pair_ncts.get((d, s), set()))
        if not ns:
            s_undated.append((d, s))
            continue
        dates = []
        for n in ns:
            inf = nct_info.get(n)
            if inf:
                dt = inf["start"] or inf["first_post"]
                if dt and len(dt) >= 7:
                    dates.append(dt[:7])
        if not dates:
            s_undated.append((d, s))
        elif min(dates) >= "2021-05":  # Strictly post-21.04 release!
            s_verified.append((d, s, min(dates), ns))
        else:
            s_backfill.append((d, s, min(dates), ns))

    summary = {
        "S_strict": len(strict_p34),
        "S_with_NCT": len(pair_ncts),
        "S_verified_post_2021_04": len(s_verified),
        "S_backfill_pre_2021_05": len(s_backfill),
        "S_undated_or_no_NCT": len(s_undated),
        "pct_backfill_among_dated": round(100.0 * len(s_backfill) / max(len(s_verified) + len(s_backfill), 1), 1),
    }
    print("Cohort hierarchy:", json.dumps(summary, indent=2))

    # Save S_verified and NCT metadata
    with open(DATA_DIR / "s_verified_21_23.json", "w") as f:
        json.dump({"summary": summary, "verified_pairs": s_verified, "nct_info": nct_info}, f, indent=2)


if __name__ == "__main__":
    main()

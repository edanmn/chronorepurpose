import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from audit_clinicaltrials_and_chem_fairness import download_ot_table
from build_s_verified_and_audit_cases import load_strict_window

DATA_DIR = Path("data/audit")
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})


def main():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("23.02", "25.03")
    try:
        kd25_urls = download_ot_table("25.03", "output/known_drug", "kd_urls", cols=["drugId", "diseaseId", "phase", "urls"])
    except Exception:
        kd25_urls = download_ot_table("25.03", "output/etl/parquet/known_drug", "kd_urls", cols=["drugId", "diseaseId", "phase", "urls"])

    strict_set = set(strict_p34)
    sub = kd25_urls[kd25_urls["phase"] >= 3].copy()
    sub["pair"] = list(zip(sub["drugId"], sub["diseaseId"]))
    sub = sub[sub["pair"].isin(strict_set)]

    pair_ncts = {}
    for p, urls in zip(sub["pair"], sub["urls"]):
        if urls is not None:
            for u in urls:
                if isinstance(u, dict):
                    m = re.search(r"(NCT\d{8})", str(u.get("url", "")))
                    if m:
                        pair_ncts.setdefault(p, set()).add(m.group(1))

    all_ncts = sorted({n for ns in pair_ncts.values() for n in ns})
    print(f"Window 2 (23.02->25.03) S_strict: {len(strict_p34)}; with NCTs: {len(pair_ncts)}; unique NCTs: {len(all_ncts)}")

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

    s_verified, s_backfill, s_undated = [], [], []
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
        elif min(dates) >= "2023-03":  # Strictly post-23.02 release!
            s_verified.append((d, s, min(dates), ns))
        else:
            s_backfill.append((d, s, min(dates), ns))

    summary = {
        "S_strict": len(strict_p34),
        "S_with_NCT": len(pair_ncts),
        "S_verified_post_2023_02": len(s_verified),
        "S_backfill_pre_2023_03": len(s_backfill),
        "S_undated_or_no_NCT": len(s_undated),
        "pct_backfill_among_dated": round(100.0 * len(s_backfill) / max(len(s_verified) + len(s_backfill), 1), 1),
    }
    print("Window 2 summary:", json.dumps(summary, indent=2))

    dis = pd.read_parquet(DATA_DIR / "25.03_disease.parquet")
    dname = dict(zip(kd_t1["drugId"], kd_t1["prefName"]))
    sname = dict(zip(dis["id"], dis["name"]))
    for i, (d, s, dt, ns) in enumerate(s_verified):
        inf = nct_info.get(ns[0], {})
        print(f"[{i:03d}] {dname.get(d, d)} -> {sname.get(s, s)} | {ns[0]} ({dt}) | {inf.get('title', '')[:85]}")

    with open(DATA_DIR / "s_verified_23_25.json", "w") as f:
        json.dump({"summary": summary, "verified_pairs": s_verified, "nct_info": nct_info}, f, indent=2)


if __name__ == "__main__":
    main()

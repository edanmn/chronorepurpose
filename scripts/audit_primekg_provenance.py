import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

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


def main():
    ot_dis = download_ot_table("25.03", "output/disease", "disease", cols=["id", "name", "dbXRefs"])
    ot_tgt = download_ot_table("25.03", "output/target", "target", cols=["id", "approvedSymbol", "dbXrefs"])
    as_21 = pd.read_parquet(DATA_DIR / "21.04_assoc_ds.parquet")

    # Build MONDO_xxxxxxx -> OT diseaseId(s)
    mondo_to_ot: dict[str, set[str]] = {}
    for did, xrefs in zip(ot_dis["id"], ot_dis["dbXRefs"]):
        if str(did).startswith("MONDO_"):
            mondo_to_ot.setdefault(did, set()).add(did)
        if xrefs is not None:
            for x in xrefs:
                xs = str(x)
                if xs.startswith("MONDO:"):
                    m_norm = xs.replace(":", "_")
                    mondo_to_ot.setdefault(m_norm, set()).add(did)

    # Build symbol / entrez -> OT targetId(s)
    sym_to_ot: dict[str, set[str]] = {}
    entrez_to_ot: dict[str, set[str]] = {}
    for tid, sym, xrefs in zip(ot_tgt["id"], ot_tgt["approvedSymbol"], ot_tgt["dbXrefs"]):
        if pd.notna(sym):
            sym_to_ot.setdefault(str(sym).upper(), set()).add(tid)
        if xrefs is not None:
            for x in xrefs:
                if isinstance(x, dict) and x.get("source") == "EntrezGene":
                    entrez_to_ot.setdefault(str(x.get("id")), set()).add(tid)

    # Build OT 21.04 (targetId, diseaseId) -> set of datasources
    ot21_chembl: set[tuple[str, str]] = set()
    ot21_nonchembl: set[tuple[str, str]] = set()
    sub_c = as_21[as_21["datasourceId"] == "chembl"]
    for t, s in zip(sub_c["targetId"], sub_c["diseaseId"]):
        ot21_chembl.add((t, s))
    sub_nc = as_21[as_21["datasourceId"] != "chembl"]
    for t, s in zip(sub_nc["targetId"], sub_nc["diseaseId"]):
        ot21_nonchembl.add((t, s))

    print(f"OT 21.04 pairs: chembl={len(ot21_chembl):,}, non_chembl={len(ot21_nonchembl):,}")

    # Load PrimeKG
    nodes = pd.read_csv(DATA_DIR / "primekg_nodes.tab", sep="\t", low_memory=False)
    edges = pd.read_csv(DATA_DIR / "primekg_edges.csv", low_memory=False)

    # Map PrimeKG disease node_index -> set of OT diseaseIds
    pkg_dis_to_ot: dict[int, set[str]] = {}
    dis_nodes = nodes[nodes["node_type"] == "disease"]
    for nidx, nid in zip(dis_nodes["node_index"], dis_nodes["node_id"]):
        ot_ids = set()
        for part in str(nid).split("_"):
            if part.isdigit():
                m_id = f"MONDO_{int(part):07d}"
                ot_ids |= mondo_to_ot.get(m_id, set())
        if ot_ids:
            pkg_dis_to_ot[int(nidx)] = ot_ids

    # Map PrimeKG gene node_index -> set of OT targetIds
    pkg_gene_to_ot: dict[int, set[str]] = {}
    gene_nodes = nodes[nodes["node_type"] == "gene/protein"]
    for nidx, nid, nname in zip(gene_nodes["node_index"], gene_nodes["node_id"], gene_nodes["node_name"]):
        t_ids = set(entrez_to_ot.get(str(nid), set()))
        if not t_ids and pd.notna(nname):
            t_ids = set(sym_to_ot.get(str(nname).upper(), set()))
        if t_ids:
            pkg_gene_to_ot[int(nidx)] = t_ids

    print(f"PrimeKG mapped diseases: {len(pkg_dis_to_ot):,}/{len(dis_nodes):,}")
    print(f"PrimeKG mapped genes: {len(pkg_gene_to_ot):,}/{len(gene_nodes):,}")

    # Extract undirected PrimeKG relations
    node_type_map = dict(zip(nodes["node_index"], nodes["node_type"]))

    def get_pairs(rel: str, left_type: str, right_type: str, display_filter: str | None = None) -> set[tuple[int, int]]:
        sub = edges[edges["relation"] == rel]
        if display_filter is not None:
            sub = sub[sub["display_relation"] == display_filter]
        pairs = set()
        for x, y in zip(sub["x_index"], sub["y_index"]):
            tx, ty = node_type_map.get(x), node_type_map.get(y)
            if tx == left_type and ty == right_type:
                pairs.add((int(x), int(y)))
            elif tx == right_type and ty == left_type:
                pairs.add((int(y), int(x)))
        return pairs

    ind_pairs = get_pairs("indication", "drug", "disease")
    off_pairs = get_pairs("off-label use", "drug", "disease")
    dp_all = get_pairs("drug_protein", "drug", "gene/protein")
    dp_target = get_pairs("drug_protein", "drug", "gene/protein", display_filter="target")
    sp_pairs = get_pairs("disease_protein", "disease", "gene/protein")

    # Classify every PrimeKG disease_protein edge against OT 21.04
    sp_class: dict[tuple[int, int], str] = {}
    sp_counts = {"chembl_only_21": 0, "mixed_21": 0, "non_chembl_21": 0, "not_in_ot_21": 0, "unmapped": 0}
    for s_idx, g_idx in sp_pairs:
        ot_s = pkg_dis_to_ot.get(s_idx)
        ot_g = pkg_gene_to_ot.get(g_idx)
        if not ot_s or not ot_g:
            cls = "unmapped"
        else:
            has_c = any((t, s) in ot21_chembl for t in ot_g for s in ot_s)
            has_nc = any((t, s) in ot21_nonchembl for t in ot_g for s in ot_s)
            if has_c and not has_nc:
                cls = "chembl_only_21"
            elif has_c and has_nc:
                cls = "mixed_21"
            elif has_nc:
                cls = "non_chembl_21"
            else:
                cls = "not_in_ot_21"
        sp_class[(s_idx, g_idx)] = cls
        sp_counts[cls] += 1

    # Adjacency for 2-hop triangles
    drug_to_genes: dict[int, set[int]] = {}
    for d, g in dp_all:
        drug_to_genes.setdefault(d, set()).add(g)
    dis_to_genes: dict[int, set[int]] = {}
    for s, g in sp_pairs:
        dis_to_genes.setdefault(s, set()).add(g)

    def analyze_indications(pairs: set[tuple[int, int]], label: str) -> dict:
        n_total = len(pairs)
        n_with_tri = 0
        tri_edge_classes = {"chembl_only_21": 0, "mixed_21": 0, "non_chembl_21": 0, "not_in_ot_21": 0, "unmapped": 0}
        pair_support_type = {
            "no_2hop_triangle": 0,
            "exclusively_chembl_only_21": 0,
            "has_chembl_or_mixed_no_clean": 0,
            "has_non_chembl_21_support": 0,
            "only_unmapped_or_not_in_ot": 0,
        }
        seen_tri_sp = set()
        for d, s in pairs:
            shared = drug_to_genes.get(d, set()) & dis_to_genes.get(s, set())
            if not shared:
                pair_support_type["no_2hop_triangle"] += 1
                continue
            n_with_tri += 1
            classes = set()
            for g in shared:
                c = sp_class[(s, g)]
                classes.add(c)
                if (s, g) not in seen_tri_sp:
                    seen_tri_sp.add((s, g))
                    tri_edge_classes[c] += 1
            if "non_chembl_21" in classes:
                pair_support_type["has_non_chembl_21_support"] += 1
            elif classes == {"chembl_only_21"}:
                pair_support_type["exclusively_chembl_only_21"] += 1
            elif "chembl_only_21" in classes or "mixed_21" in classes:
                pair_support_type["has_chembl_or_mixed_no_clean"] += 1
            else:
                pair_support_type["only_unmapped_or_not_in_ot"] += 1

        return {
            "label": label,
            "n_pairs": n_total,
            "n_with_2hop_triangle": n_with_tri,
            "pct_with_2hop_triangle": round(100 * n_with_tri / max(n_total, 1), 2),
            "unique_triangle_disease_protein_edges": len(seen_tri_sp),
            "triangle_disease_protein_edge_classes": tri_edge_classes,
            "pair_support_breakdown": pair_support_type,
        }

    res = {
        "primekg_counts": {
            "indication_pairs": len(ind_pairs),
            "off_label_pairs": len(off_pairs),
            "drug_protein_all": len(dp_all),
            "drug_protein_target_only": len(dp_target),
            "disease_protein_pairs": len(sp_pairs),
        },
        "all_disease_protein_edges_vs_ot21": sp_counts,
        "indication_audit": analyze_indications(ind_pairs, "indication"),
        "off_label_audit": analyze_indications(off_pairs, "off-label use"),
    }
    with open(DATA_DIR / "primekg_provenance_audit.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== PRIMEKG PROVENANCE AUDIT ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

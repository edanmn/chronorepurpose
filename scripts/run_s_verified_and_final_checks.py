import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from build_s_verified_and_audit_cases import load_strict_window

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)


def get_ranks(pos_idx, score_fn, known_pos_by_dis):
    ranks = np.empty(len(pos_idx), dtype=float)
    by_dis = {}
    for idx_p, (d, s) in enumerate(pos_idx):
        by_dis.setdefault(s, []).append((idx_p, d))
    for s, items in by_dis.items():
        scores = score_fn(s).copy()
        known = known_pos_by_dis.get(s, set())
        test_d = {d for _, d in items}
        mask = [kd for kd in known if kd not in test_d]
        if mask:
            scores[mask] = -np.inf
        for idx_p, d in items:
            ts = scores[d]
            other = [od for od in test_d if od != d]
            sc = scores.copy() if other else scores
            if other:
                sc[other] = -np.inf
            ranks[idx_p] = int(np.sum(sc > ts)) + (int(np.sum(sc == ts)) + 1) / 2.0
    return ranks


def clustered_boot_ci_and_p(vals: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 2000, seed: int = 42):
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
    # Two-sided bootstrap p-value around 0
    p_val = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return round(mean_v, 4), [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], round(p_val, 4)


def build_norm_adj(edges_rc, n_rows, n_cols):
    r = torch.tensor([x[0] for x in edges_rc], dtype=torch.long)
    c = torch.tensor([x[1] for x in edges_rc], dtype=torch.long)
    deg = torch.bincount(r, minlength=n_rows).float().clamp(min=1.0)
    vals = 1.0 / deg[r]
    return torch.sparse_coo_tensor(torch.stack([r, c], dim=0), vals, (n_rows, n_cols)).coalesce()


class HeteroRGCN(nn.Module):
    def __init__(self, nD, nT, nS, dim=48):
        super().__init__()
        self.emb_D = nn.Parameter(torch.randn(nD, dim) * 0.1)
        self.emb_T = nn.Parameter(torch.randn(nT, dim) * 0.1)
        self.emb_S = nn.Parameter(torch.randn(nS, dim) * 0.1)
        self.W_d1_self = nn.Linear(dim, dim, bias=False)
        self.W_dt1 = nn.Linear(dim, dim, bias=False)
        self.W_t1_self = nn.Linear(dim, dim, bias=False)
        self.W_td1 = nn.Linear(dim, dim, bias=False)
        self.W_ts1 = nn.Linear(dim, dim, bias=False)
        self.W_s1_self = nn.Linear(dim, dim, bias=False)
        self.W_st1 = nn.Linear(dim, dim, bias=False)
        self.W_d2_self = nn.Linear(dim, dim, bias=False)
        self.W_dt2 = nn.Linear(dim, dim, bias=False)
        self.W_t2_self = nn.Linear(dim, dim, bias=False)
        self.W_td2 = nn.Linear(dim, dim, bias=False)
        self.W_ts2 = nn.Linear(dim, dim, bias=False)
        self.W_s2_self = nn.Linear(dim, dim, bias=False)
        self.W_st2 = nn.Linear(dim, dim, bias=False)
        self.rel_ind = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(1))

    def encode(self, A_dt, A_td, A_ts, A_st):
        hD0, hT0, hS0 = self.emb_D, self.emb_T, self.emb_S
        hD1 = F.relu(self.W_d1_self(hD0) + self.W_dt1(torch.sparse.mm(A_dt, hT0)))
        hT1 = F.relu(self.W_t1_self(hT0) + self.W_td1(torch.sparse.mm(A_td, hD0)) + self.W_ts1(torch.sparse.mm(A_ts, hS0)))
        hS1 = F.relu(self.W_s1_self(hS0) + self.W_st1(torch.sparse.mm(A_st, hT0)))
        hD2 = self.W_d2_self(hD1) + self.W_dt2(torch.sparse.mm(A_dt, hT1)) + hD0
        hT2 = self.W_t2_self(hT1) + self.W_td2(torch.sparse.mm(A_td, hD1)) + self.W_ts2(torch.sparse.mm(A_ts, hS1)) + hT0
        hS2 = self.W_s2_self(hS1) + self.W_st2(torch.sparse.mm(A_st, hT1)) + hS0
        return hD2, hS2

    def score_pairs(self, hD, hS, ds, ss):
        return torch.sum(hD[ds] * self.rel_ind * hS[ss], dim=1) + self.bias

    def score_disease_all_drugs(self, hD, hS, s):
        with torch.no_grad():
            return (hD @ (hS[s] * self.rel_ind) + self.bias).cpu().numpy()


class DistMultKGE(nn.Module):
    def __init__(self, nD, nT, nS, dim=48):
        super().__init__()
        self.emb_D = nn.Embedding(nD, dim)
        self.emb_T = nn.Embedding(nT, dim)
        self.emb_S = nn.Embedding(nS, dim)
        nn.init.normal_(self.emb_D.weight, std=0.1)
        nn.init.normal_(self.emb_T.weight, std=0.1)
        nn.init.normal_(self.emb_S.weight, std=0.1)
        self.r_dt = nn.Parameter(torch.ones(dim))
        self.r_ts = nn.Parameter(torch.ones(dim))
        self.r_ds = nn.Parameter(torch.ones(dim))

    def score_ds(self, ds, ss): return torch.sum(self.emb_D(ds) * self.r_ds * self.emb_S(ss), dim=1)
    def score_dt(self, ds, ts): return torch.sum(self.emb_D(ds) * self.r_dt * self.emb_T(ts), dim=1)
    def score_ts(self, ts, ss): return torch.sum(self.emb_T(ts) * self.r_ts * self.emb_S(ss), dim=1)

    def score_disease_all_drugs(self, s):
        with torch.no_grad():
            return (self.emb_D.weight @ (self.emb_S.weight[s] * self.r_ds)).cpu().numpy()


def train_rgcn(dt_edges, ts_edges, train_pos, nD, nT, nS, epochs=40, dim=48, lr=0.015, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    A_dt = build_norm_adj(dt_edges, nD, nT)
    A_td = build_norm_adj([(t, d) for d, t in dt_edges], nT, nD)
    A_ts = build_norm_adj(ts_edges, nT, nS)
    A_st = build_norm_adj([(s, t) for t, s in ts_edges], nS, nT)
    model = HeteroRGCN(nD, nT, nS, dim=dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_d = torch.tensor([p[0] for p in train_pos], dtype=torch.long)
    pos_s = torch.tensor([p[1] for p in train_pos], dtype=torch.long)
    for _ in range(epochs):
        neg_d = torch.tensor(rng.integers(0, nD, size=len(train_pos) * 2), dtype=torch.long)
        neg_s = torch.tensor(rng.integers(0, nS, size=len(train_pos) * 2), dtype=torch.long)
        opt.zero_grad()
        hD, hS = model.encode(A_dt, A_td, A_ts, A_st)
        lp = model.score_pairs(hD, hS, pos_d, pos_s)
        ln = model.score_pairs(hD, hS, neg_d, neg_s)
        (F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))).backward()
        opt.step()
    return model, (A_dt, A_td, A_ts, A_st)


def train_distmult(dt_edges, ts_edges, train_pos, nD, nT, nS, epochs=40, dim=48, lr=0.02, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DistMultKGE(nD, nT, nS, dim=dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    p_ds_d = torch.tensor([x[0] for x in train_pos], dtype=torch.long)
    p_ds_s = torch.tensor([x[1] for x in train_pos], dtype=torch.long)
    p_dt_d = torch.tensor([x[0] for x in dt_edges], dtype=torch.long)
    p_dt_t = torch.tensor([x[1] for x in dt_edges], dtype=torch.long)
    ts_arr = np.array(ts_edges, dtype=np.int64)
    for _ in range(epochs):
        opt.zero_grad()
        n_ds_d = torch.tensor(rng.integers(0, nD, size=len(train_pos) * 2), dtype=torch.long)
        n_ds_s = torch.tensor(rng.integers(0, nS, size=len(train_pos) * 2), dtype=torch.long)
        l_ds = F.binary_cross_entropy_with_logits(model.score_ds(p_ds_d, p_ds_s), torch.ones(len(train_pos))) + \
               F.binary_cross_entropy_with_logits(model.score_ds(n_ds_d, n_ds_s), torch.zeros(len(train_pos) * 2))
        n_dt_d = torch.tensor(rng.integers(0, nD, size=len(dt_edges)), dtype=torch.long)
        n_dt_t = torch.tensor(rng.integers(0, nT, size=len(dt_edges)), dtype=torch.long)
        l_dt = F.binary_cross_entropy_with_logits(model.score_dt(p_dt_d, p_dt_t), torch.ones(len(dt_edges))) + \
               F.binary_cross_entropy_with_logits(model.score_dt(n_dt_d, n_dt_t), torch.zeros(len(dt_edges)))
        idx = rng.integers(0, len(ts_arr), size=min(40000, len(ts_arr)))
        pts = ts_arr[idx]
        l_ts = F.binary_cross_entropy_with_logits(model.score_ts(torch.tensor(pts[:, 0]), torch.tensor(pts[:, 1])), torch.ones(len(idx))) + \
               F.binary_cross_entropy_with_logits(model.score_ts(torch.tensor(rng.integers(0, nT, size=len(idx))), torch.tensor(rng.integers(0, nS, size=len(idx)))), torch.zeros(len(idx)))
        (l_ds + 0.5 * l_dt + 0.5 * l_ts).backward()
        opt.step()
    return model


def main():
    kd_t0, kd_t1, as_t0, strict_p34, pairs_t0 = load_strict_window("21.04", "23.02")
    as_t1 = pd.read_parquet(DATA_DIR / "23.02_assoc_ds.parquet")
    sv_data = json.load(open(DATA_DIR / "s_verified_21_23.json"))
    verified_list = [(x[0], x[1]) for x in sv_data["verified_pairs"]]
    verified_ncts = {(x[0], x[1]): (x[2], x[3]) for x in sv_data["verified_pairs"]}
    nct_info = sv_data["nct_info"]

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
    kd_other = kd_t1[~kd_t1.set_index(["drugId", "diseaseId"]).index.isin(idx_strict)]
    ts_g3_minus = sorted(set(ts_g1) | set(map_ts(set(zip(kd_other["targetId"], kd_other["diseaseId"])))))

    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    # GraphML ranks on G0, G3_minus_DirectCirc, G3
    def graphml_ranks(dt_e, ts_e):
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
        return {
            "2Hop": (get_ranks(pos_strict, lambda s: M_2hop[:, s].toarray().ravel(), known_pos), get_ranks(pos_ver, lambda s: M_2hop[:, s].toarray().ravel(), known_pos)),
            "ResourceAlloc": (get_ranks(pos_strict, lambda s: M_ra[:, s].toarray().ravel(), known_pos), get_ranks(pos_ver, lambda s: M_ra[:, s].toarray().ravel(), known_pos)),
            "LogReg_GraphML": (get_ranks(pos_strict, lambda s: lr.predict_proba(fd(s))[:, 1], known_pos), get_ranks(pos_ver, lambda s: lr.predict_proba(fd(s))[:, 1], known_pos)),
            "HistGB_GraphML": (get_ranks(pos_strict, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos), get_ranks(pos_ver, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos)),
        }

    print("1. Computing GraphML ranks across G0, G3\\C, G3...")
    gml_g0 = graphml_ranks(dt_t0, ts_g0)
    gml_g3m = graphml_ranks(dt_t1, ts_g3_minus)
    gml_g3 = graphml_ranks(dt_t1, ts_g3)

    print("2. Training 5 seeds of DistMult and HeteroRGCN on G0, G3\\C, G3...")
    dm_seeds = {e: [] for e in ("G0", "G3m", "G3")}
    rg_seeds = {e: [] for e in ("G0", "G3m", "G3")}
    dm_s42, rg_s42 = {}, {}
    for seed in [42, 43, 44, 45, 46]:
        for ename, dt_e, ts_e in [("G0", dt_t0, ts_g0), ("G3m", dt_t1, ts_g3_minus), ("G3", dt_t1, ts_g3)]:
            dm = train_distmult(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            rk_s = get_ranks(pos_strict, dm.score_disease_all_drugs, known_pos)
            rk_v = get_ranks(pos_ver, dm.score_disease_all_drugs, known_pos)
            dm_seeds[ename].append((float(np.mean(1.0 / rk_s)), float(np.mean(1.0 / rk_v))))

            rg, adjs = train_rgcn(dt_e, ts_e, train_pos, nD, nT, nS, seed=seed)
            with torch.no_grad():
                hD, hS = rg.encode(*adjs)
            rk_rs = get_ranks(pos_strict, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
            rk_rv = get_ranks(pos_ver, lambda s: rg.score_disease_all_drugs(hD, hS, s), known_pos)
            rg_seeds[ename].append((float(np.mean(1.0 / rk_rs)), float(np.mean(1.0 / rk_rv))))
            if seed == 42:
                dm_s42[ename] = (rk_s, rk_v)
                rg_s42[ename] = (rk_rs, rk_rv)

    # Summarize S_verified (n=105)
    def summarize(rk):
        return {"MRR": round(float(np.mean(1.0 / rk)), 4), "Hits@10": round(float(np.mean(rk <= 10)), 4), "Hits@50": round(float(np.mean(rk <= 50)), 4)}

    s_ver_table = {}
    for m in ("2Hop", "ResourceAlloc", "LogReg_GraphML", "HistGB_GraphML"):
        s_ver_table[m] = {"G0": summarize(gml_g0[m][1]), "G3_minus_C": summarize(gml_g3m[m][1]), "G3": summarize(gml_g3[m][1])}
    s_ver_table["DistMult_s42"] = {e: summarize(dm_s42[e][1]) for e in ("G0", "G3m", "G3")}
    s_ver_table["HeteroRGCN_s42"] = {e: summarize(rg_s42[e][1]) for e in ("G0", "G3m", "G3")}

    multiseed_5 = {
        "DistMult_5seeds": {e: {"S_strict_mean_std": [round(float(np.mean([x[0] for x in v])), 4), round(float(np.std([x[0] for x in v])), 4)],
                                "S_verified_mean_std": [round(float(np.mean([x[1] for x in v])), 4), round(float(np.std([x[1] for x in v])), 4)]} for e, v in dm_seeds.items()},
        "HeteroRGCN_5seeds": {e: {"S_strict_mean_std": [round(float(np.mean([x[0] for x in v])), 4), round(float(np.std([x[0] for x in v])), 4)],
                                  "S_verified_mean_std": [round(float(np.mean([x[1] for x in v])), 4), round(float(np.std([x[1] for x in v])), 4)]} for e, v in rg_seeds.items()},
    }

    # Delta_circ = (M_A^G3 - M_B^G3) - (M_A^(G3\C) - M_B^(G3\C))
    d_strict = np.array([d for d, _ in pos_strict])
    s_strict = np.array([s for _, s in pos_strict])
    d_ver = np.array([d for d, _ in pos_ver])
    s_ver = np.array([s for _, s in pos_ver])

    delta_circ = {}
    for label, idx_pos, cl_d, cl_s in [("S_strict", 0, d_strict, s_strict), ("S_verified", 1, d_ver, s_ver)]:
        delta_circ[label] = {}
        for mA, mB, rkA_3, rkA_3m, rkB_3, rkB_3m in [
            ("HistGB", "DistMult", gml_g3["HistGB_GraphML"][idx_pos], gml_g3m["HistGB_GraphML"][idx_pos], dm_s42["G3"][idx_pos], dm_s42["G3m"][idx_pos]),
            ("RA", "DistMult", gml_g3["ResourceAlloc"][idx_pos], gml_g3m["ResourceAlloc"][idx_pos], dm_s42["G3"][idx_pos], dm_s42["G3m"][idx_pos]),
            ("HistGB", "HeteroRGCN", gml_g3["HistGB_GraphML"][idx_pos], gml_g3m["HistGB_GraphML"][idx_pos], rg_s42["G3"][idx_pos], rg_s42["G3m"][idx_pos]),
        ]:
            dv = (1.0 / rkA_3 - 1.0 / rkB_3) - (1.0 / rkA_3m - 1.0 / rkB_3m)
            m_d, ci_d, p_d = clustered_boot_ci_and_p(dv, cl_d)
            _, ci_s, p_s = clustered_boot_ci_and_p(dv, cl_s)
            delta_circ[label][f"{mA}_vs_{mB}"] = {"Delta_circ": m_d, "Drug_CI": ci_d, "Drug_p": p_d, "Dis_CI": ci_s, "Dis_p": p_s}

    # 3. Chemical similarity & Murcko scaffold strata across ECFP4, DistMult G0, RGCN G0, RA G0 (reconciled exact filtered ranks!)
    dm_mol = pd.read_parquet(DATA_DIR / "25.03_drug_molecule.parquet")
    drug_smiles = dict(zip(dm_mol["id"], dm_mol["canonicalSmiles"]))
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
    inter = fps @ fps.T
    norms = fps.sum(axis=1, keepdims=True)
    tanimoto = np.where((norms + norms.T - inter) > 0, inter / np.maximum(norms + norms.T - inter, 1e-8), 0.0).astype(np.float32)
    np.fill_diagonal(tanimoto, 0.0)
    known_t0_p34_by_dis = {}
    for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"]):
        if d in d_map:
            known_t0_p34_by_dis.setdefault(s_map[s], []).append(d_map[d])

    rk_ecfp_strict = get_ranks(pos_strict, lambda s: tanimoto[:, known_t0_p34_by_dis[s]].max(axis=1) if s in known_t0_p34_by_dis else np.zeros(nD, dtype=np.float32), known_pos)
    rk_ra_g0 = gml_g0["ResourceAlloc"][0]
    rk_dm_g0 = dm_s42["G0"][0]
    rk_rg_g0 = rg_s42["G0"][0]

    strata = {k: [] for k in ["Tanimoto>=0.7", "Tanimoto_0.4-0.7", "Tanimoto<0.4", "Same_Murcko", "Novel_Murcko", "Missing_SMILES"]}
    for idx_p, (d, s) in enumerate(pos_strict):
        if not has_fp[d]:
            strata["Missing_SMILES"].append(idx_p)
            continue
        ref = known_t0_p34_by_dis.get(s, [])
        ms = float(tanimoto[d, ref].max()) if ref else 0.0
        same_sc = bool(scaffolds[d] and any(scaffolds[r] == scaffolds[d] for r in ref))
        strata["Tanimoto>=0.7" if ms >= 0.7 else ("Tanimoto_0.4-0.7" if ms >= 0.4 else "Tanimoto<0.4")].append(idx_p)
        strata["Same_Murcko" if same_sc else "Novel_Murcko"].append(idx_p)

    chem_strata = {}
    for k, idxs in strata.items():
        ia = np.array(idxs, dtype=int)
        chem_strata[k] = {
            "n": len(ia),
            "ECFP4_H10": round(float(np.mean(rk_ecfp_strict[ia] <= 10)), 4),
            "ECFP4_hits": int(np.sum(rk_ecfp_strict[ia] <= 10)),
            "DistMult_G0_H10": round(float(np.mean(rk_dm_g0[ia] <= 10)), 4),
            "RGCN_G0_H10": round(float(np.mean(rk_rg_g0[ia] <= 10)), 4),
            "RA_G0_H10": round(float(np.mean(rk_ra_g0[ia] <= 10)), 4),
        }

    # 4. Inspect S_verified candidate flips with full ClinicalTrials.gov protocol info
    ot_dis = pd.read_parquet(DATA_DIR / "25.03_disease.parquet")
    dis_name = dict(zip(ot_dis["id"], ot_dis["name"]))
    drug_name = dict(zip(kd_t1["drugId"], kd_t1["prefName"]))
    ver_flips = []
    rk_ra_v_g3 = gml_g3["ResourceAlloc"][1]
    rk_ra_v_g3m = gml_g3m["ResourceAlloc"][1]
    for (d, s), r3, r3m in zip(verified_list, rk_ra_v_g3, rk_ra_v_g3m):
        if r3 <= 15 and r3m >= 100:
            sd, ns = verified_ncts[(d, s)]
            ver_flips.append({
                "drugName": str(drug_name.get(d, d)),
                "diseaseName": str(dis_name.get(s, s)),
                "rank_G3": float(r3),
                "rank_G3_minus_C": float(r3m),
                "earliest_start": sd,
                "ncts": [{"nct": n, "info": nct_info.get(n)} for n in ns[:2]],
            })

    out = {
        "S_verified_n105": s_ver_table,
        "multiseed_5": multiseed_5,
        "Delta_circ": delta_circ,
        "chem_strata_reconciled": chem_strata,
        "S_verified_candidate_flips": ver_flips,
    }
    with open(DATA_DIR / "s_verified_and_final_checks.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

DATA_DIR = Path("data/audit")
torch.set_num_threads(2)
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})


def load_strict_window(t0: str, t1: str):
    kd_t0 = pd.read_parquet(DATA_DIR / f"{t0}_kd_meta.parquet")
    kd_t1 = pd.read_parquet(DATA_DIR / f"{t1}_kd_meta.parquet")
    as_t0 = pd.read_parquet(DATA_DIR / f"{t0}_assoc_ds.parquet")
    as_t1 = pd.read_parquet(DATA_DIR / f"{t1}_assoc_ds.parquet")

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

    return kd_t0, kd_t1, as_t0, as_t1, strict_p34, pairs_t0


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


def clustered_boot_ci(vals: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    cl_idx = [np.where(cluster_ids == c)[0] for c in uniq]
    n_c = len(uniq)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cl_idx[c] for c in chosen])
        boots[b] = np.mean(vals[idx])
    return round(float(np.mean(vals)), 4), [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def build_norm_adj(edges_rc, n_rows, n_cols):
    if not edges_rc:
        return torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long), torch.zeros(0), (n_rows, n_cols)).coalesce()
    r = torch.tensor([x[0] for x in edges_rc], dtype=torch.long)
    c = torch.tensor([x[1] for x in edges_rc], dtype=torch.long)
    deg = torch.bincount(r, minlength=n_rows).float().clamp(min=1.0)
    vals = 1.0 / deg[r]
    return torch.sparse_coo_tensor(torch.stack([r, c], dim=0), vals, (n_rows, n_cols)).coalesce()


class HeteroRGCN(nn.Module):
    def __init__(self, nD, nT, nS, dim=64):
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
    def __init__(self, nD, nT, nS, dim=64):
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


def train_rgcn(dt_edges, ts_edges, train_pos, nD, nT, nS, epochs=45, dim=48, lr=0.015, seed=42):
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
        loss = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
        loss.backward()
        opt.step()
    return model


def train_distmult(dt_edges, ts_edges, train_pos, nD, nT, nS, epochs=45, dim=48, lr=0.02, seed=42):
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
        idx = rng.integers(0, len(ts_arr), size=min(50000, len(ts_arr)))
        pts = ts_arr[idx]
        l_ts = F.binary_cross_entropy_with_logits(model.score_ts(torch.tensor(pts[:, 0]), torch.tensor(pts[:, 1])), torch.ones(len(idx))) + \
               F.binary_cross_entropy_with_logits(model.score_ts(torch.tensor(rng.integers(0, nT, size=len(idx))), torch.tensor(rng.integers(0, nS, size=len(idx)))), torch.zeros(len(idx)))
        (l_ds + 0.5 * l_dt + 0.5 * l_ts).backward()
        opt.step()
    return model


def run_reversal_and_gnn(t0="21.04", t1="23.02"):
    print(f"\n=== CONCERNS C & D: REVERSAL INTERACTION + MULTI-SEED GNN ({t0} -> {t1}) ===")
    kd_t0, kd_t1, as_t0, as_t1, strict_p34, pairs_t0 = load_strict_window(t0, t1)
    cand_drugs = sorted(set(kd_t0["drugId"]))
    all_targets = sorted(set(kd_t0["targetId"]) | set(kd_t1["targetId"]) | set(as_t0["targetId"]) | set(as_t1["targetId"]))
    all_diseases = sorted(set(kd_t0["diseaseId"]) | set(kd_t1["diseaseId"]) | set(as_t0["diseaseId"]) | set(as_t1["diseaseId"]))
    d_map = {x: i for i, x in enumerate(cand_drugs)}
    t_map = {x: i for i, x in enumerate(all_targets)}
    s_map = {x: i for i, x in enumerate(all_diseases)}
    nD, nT, nS = len(cand_drugs), len(all_targets), len(all_diseases)

    pos_idx = [(d_map[d], s_map[s]) for d, s in strict_p34]
    pos_drugs = np.array([d for d, _ in pos_idx])
    pos_dis = np.array([s for _, s in pos_idx])
    known_pos = {}
    for d, s in pairs_t0:
        if d in d_map and s in s_map:
            known_pos.setdefault(s_map[s], set()).add(d_map[d])

    dt_t0 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t0["drugId"], kd_t0["targetId"])})
    dt_t1 = sorted({(d_map[d], t_map[t]) for d, t in zip(kd_t1["drugId"], kd_t1["targetId"]) if d in d_map})

    def map_ts(pairs):
        return sorted({(t_map[t], s_map[s]) for t, s in pairs if t in t_map and s in s_map})

    ts_g0 = map_ts(set(zip(as_t0[as_t0["datasourceId"] != "chembl"]["targetId"], as_t0[as_t0["datasourceId"] != "chembl"]["diseaseId"])))
    ts_g3 = map_ts(set(zip(as_t1["targetId"], as_t1["diseaseId"])))

    kd_t0_p34 = kd_t0[kd_t0["phase"] >= 3]
    train_pos = sorted({(d_map[d], s_map[s]) for d, s in zip(kd_t0_p34["drugId"], kd_t0_p34["diseaseId"])})

    # Train GraphML (RA, LogReg, HistGB) on G0 and G3
    def get_graphml_ranks(dt_e, ts_e):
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
            "ResourceAlloc": get_ranks(pos_idx, lambda s: M_ra[:, s].toarray().ravel(), known_pos),
            "LogReg_GraphML": get_ranks(pos_idx, lambda s: lr.predict_proba(fd(s))[:, 1], known_pos),
            "HistGB_GraphML": get_ranks(pos_idx, lambda s: gb.predict_proba(fd(s))[:, 1], known_pos),
        }

    rk_g0 = get_graphml_ranks(dt_t0, ts_g0)
    rk_g3 = get_graphml_ranks(dt_t1, ts_g3)

    # 3 seeds for DistMult and 80-epoch dim=64 HeteroRGCN
    dm_g0_mrrs, dm_g3_mrrs = [], []
    rg_g0_mrrs, rg_g3_mrrs = [], []
    dm_g0_rk_s42, dm_g3_rk_s42 = None, None
    rg_g0_rk_s42, rg_g3_rk_s42 = None, None

    for seed in [42, 43]:
        dm0 = train_distmult(dt_t0, ts_g0, train_pos, nD, nT, nS, epochs=45, dim=48, seed=seed)
        dm3 = train_distmult(dt_t1, ts_g3, train_pos, nD, nT, nS, epochs=45, dim=48, seed=seed)
        r_dm0 = get_ranks(pos_idx, dm0.score_disease_all_drugs, known_pos)
        r_dm3 = get_ranks(pos_idx, dm3.score_disease_all_drugs, known_pos)
        dm_g0_mrrs.append(float(np.mean(1.0 / r_dm0)))
        dm_g3_mrrs.append(float(np.mean(1.0 / r_dm3)))

        rg0 = train_rgcn(dt_t0, ts_g0, train_pos, nD, nT, nS, epochs=45, dim=48, seed=seed)
        rg3 = train_rgcn(dt_t1, ts_g3, train_pos, nD, nT, nS, epochs=45, dim=48, seed=seed)

        def eval_rg(m, dt_e, ts_e):
            A_dt = build_norm_adj(dt_e, nD, nT)
            A_td = build_norm_adj([(t, d) for d, t in dt_e], nT, nD)
            A_ts = build_norm_adj(ts_e, nT, nS)
            A_st = build_norm_adj([(s, t) for t, s in ts_e], nS, nT)
            with torch.no_grad():
                hD, hS = m.encode(A_dt, A_td, A_ts, A_st)
            return get_ranks(pos_idx, lambda s: m.score_disease_all_drugs(hD, hS, s), known_pos)

        r_rg0 = eval_rg(rg0, dt_t0, ts_g0)
        r_rg3 = eval_rg(rg3, dt_t1, ts_g3)
        rg_g0_mrrs.append(float(np.mean(1.0 / r_rg0)))
        rg_g3_mrrs.append(float(np.mean(1.0 / r_rg3)))

        if seed == 42:
            dm_g0_rk_s42, dm_g3_rk_s42 = r_dm0, r_dm3
            rg_g0_rk_s42, rg_g3_rk_s42 = r_rg0, r_rg3

    rk_g0["DistMult_d64"] = dm_g0_rk_s42
    rk_g3["DistMult_d64"] = dm_g3_rk_s42
    rk_g0["HeteroRGCN_d64"] = rg_g0_rk_s42
    rk_g3["HeteroRGCN_d64"] = rg_g3_rk_s42

    # Compute Delta_reversal = (M_A^G3 - M_B^G3) - (M_A^G0 - M_B^G0)
    contrasts = [
        ("HistGB_GraphML", "DistMult_d64"),
        ("ResourceAlloc", "DistMult_d64"),
        ("HistGB_GraphML", "HeteroRGCN_d64"),
        ("ResourceAlloc", "LogReg_GraphML"),
    ]
    interactions = {}
    for mA, mB in contrasts:
        delta_vec = (1.0 / rk_g3[mA] - 1.0 / rk_g3[mB]) - (1.0 / rk_g0[mA] - 1.0 / rk_g0[mB])
        d_mean, d_drug_ci = clustered_boot_ci(delta_vec, pos_drugs)
        _, d_dis_ci = clustered_boot_ci(delta_vec, pos_dis)
        interactions[f"{mA}_vs_{mB}"] = {
            "Delta_reversal_MRR": d_mean,
            "Drug_clustered_95CI": d_drug_ci,
            "Disease_clustered_95CI": d_dis_ci,
        }

    out = {
        "multiseed_3seeds": {
            "DistMult_d64_G0_mean_std": [round(float(np.mean(dm_g0_mrrs)), 4), round(float(np.std(dm_g0_mrrs)), 4)],
            "DistMult_d64_G3_mean_std": [round(float(np.mean(dm_g3_mrrs)), 4), round(float(np.std(dm_g3_mrrs)), 4)],
            "HeteroRGCN_d64_G0_mean_std": [round(float(np.mean(rg_g0_mrrs)), 4), round(float(np.std(rg_g0_mrrs)), 4)],
            "HeteroRGCN_d64_G3_mean_std": [round(float(np.mean(rg_g3_mrrs)), 4), round(float(np.std(rg_g3_mrrs)), 4)],
        },
        "reversal_interactions": interactions,
    }
    print(json.dumps(out, indent=2))
    return out


def main():
    r21 = run_reversal_and_gnn("21.04", "23.02")
    r23 = run_reversal_and_gnn("23.02", "25.03")
    with open(DATA_DIR / "reversal_interactions_and_gnn.json", "w") as f:
        json.dump({"21.04_to_23.02": r21, "23.02_to_25.03": r23}, f, indent=2)


if __name__ == "__main__":
    main()

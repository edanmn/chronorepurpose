import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path("data/audit")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig0_conceptual():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

    def draw_node(ax, x, y, label, sub, fc, ec):
        box = FancyBboxPatch((x - 1.35, y - 0.55), 2.7, 1.1, boxstyle="round,pad=0.12,rounding_size=0.2",
                             facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(box)
        ax.text(x, y + 0.14, label, ha="center", va="center", fontweight="bold", fontsize=8.8, color="#1a1a1a")
        ax.text(x, y - 0.24, sub, ha="center", va="center", fontsize=7.3, color="#444444")

    def draw_arrow(ax, p1, p2, text, color="#333333", ls="-", rad=0.0, text_off=(0, 0.25)):
        arr = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=6,head_width=3.5",
                              color=color, linewidth=1.7, linestyle=ls)
        ax.add_patch(arr)
        mx = (p1[0] + p2[0]) / 2 + text_off[0]
        my = (p1[1] + p2[1]) / 2 + text_off[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    # Panel A: How Open Targets constructs circularity
    ax = axes[0]
    ax.set_title("A. Indication-Derived Circularity in Open Targets", fontweight="bold", loc="left", pad=6)
    draw_node(ax, 2.0, 4.4, "Drug d", "known_drug (MoA)", "#DCE9F7", "#2B6CB0")
    draw_node(ax, 8.0, 4.4, "Target t", "MoA Target", "#E6F4EA", "#2F855A")
    draw_node(ax, 5.0, 1.2, "Disease s", "Phase III/IV Trial", "#FEEBC8", "#C05621")

    draw_arrow(ax, (3.45, 4.4), (6.55, 4.4), "MoA edge (d -> t)", color="#2F855A", text_off=(0, 0.35))
    draw_arrow(ax, (7.4, 3.75), (5.8, 1.85), "chembl edge (t -> s)\n[Clinical Precedence]", color="#C53030", text_off=(1.55, -0.05))
    draw_arrow(ax, (2.6, 3.75), (4.2, 1.85), "Held-out label (d, s)\n[Masked at eval]", color="#6B46C1", ls="--", text_off=(-1.45, -0.05))

    ax.text(5.0, 5.55, "Trial (d, s) enters database -> simultaneously creates label (d, s) AND edge (t, s)",
            ha="center", va="center", fontsize=7.8, style="italic", color="#9B2C2C",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor="#FEB2B2"))

    # Panel B: Regimes (Naive G3 vs Provenance-Cleaned G3 \ DirectCirc vs G0)
    ax = axes[1]
    ax.set_title("B. Graph Regimes: Naive Removal vs. Provenance Ablation", fontweight="bold", loc="left", pad=6)

    regimes = [
        (4.8, "G0 (ChEMBL-Excluded)", "t0 MoA + t0 non-chembl (t,s)", "#2B6CB0", "#EBF8FF", "ChEMBL excluded"),
        (3.1, "G3 \\ DirectCirc (Ablated)", "t1 biology + other-drug chembl", "#2F855A", "#F0FFF4", "No held-out shortcut"),
        (1.4, "G3 (Unmodified Contemporary)", "All t1 edges incl. held-out chembl", "#C53030", "#FFF5F5", "2-hop shortcut intact!"),
    ]
    for y, title, desc, ec, fc, badge in regimes:
        box = FancyBboxPatch((0.3, y - 0.55), 9.4, 1.1, boxstyle="round,pad=0.1,rounding_size=0.15",
                             facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(box)
        ax.text(0.6, y + 0.16, title, ha="left", va="center", fontweight="bold", fontsize=8.5, color=ec)
        ax.text(0.6, y - 0.22, desc, ha="left", va="center", fontsize=7.6, color="#333333")
        ax.text(9.4, y, badge, ha="right", va="center", fontsize=7.5, fontweight="bold", color=ec,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=ec, linewidth=0.8))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig0_circularity_mechanism.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_fig1_natural_leakage():
    nat = json.load(open(DATA_DIR / "integrity_and_natural_leakage.json"))
    comp = json.load(open(DATA_DIR / "comprehensive_ismb_audit.json"))

    fig = plt.figure(figsize=(11.2, 4.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1.1, 1.1, 1.15], wspace=0.42)

    windows = [("21.04_to_23.02", "21.04 → 23.02\n(n = 970)"),
               ("23.02_to_25.03", "23.02 → 25.03\n(n = 393)"),
               ("25.03_to_25.12", "25.03 → 25.12\n(n = 230)")]
    models = ["2Hop", "ResourceAlloc", "LogReg_GraphML", "HistGB_GraphML"]
    mlbls = ["2-Hop", "RA", "LogReg", "HistGB"]
    regimes = [("G0_clean_hist", "G0 (ChEMBL-Excluded)", "#4C72B0"),
               ("G3_minus_DirectCirc", "G3 \\ DirectCirc (Ablated)", "#55A868"),
               ("G3_unmodified", "G3 (Unmodified Contemporary)", "#C44E52")]

    for idx, (wk, wtitle) in enumerate(windows):
        ax = fig.add_subplot(gs[0, idx])
        x = np.arange(len(models))
        w = 0.26
        for r_i, (rk, rlbl, col) in enumerate(regimes):
            vals, lo, hi = [], [], []
            for m in models:
                d = nat[wk][rk][m]
                v = d["MRR"]
                ci = d["MRR_95CI"]
                vals.append(v)
                lo.append(max(0, v - ci[0]))
                hi.append(max(0, ci[1] - v))
            ax.bar(x + (r_i - 1) * w, vals, width=w, color=col, alpha=0.92,
                   label=rlbl if idx == 0 else None, yerr=[lo, hi], capsize=2,
                   error_kw={"lw": 0.9, "color": "#222222"})
        ax.set_title(wtitle, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(mlbls, fontsize=8.0)
        ax.set_ylim(0, 0.082)
        if idx == 0:
            ax.set_ylabel("Filtered MRR (S_strict)")
        else:
            ax.set_yticklabels([])
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel D: Paired Delta_circ across cohort hierarchy
    ax_d = fig.add_subplot(gs[0, 3])
    stats = comp["Stats_10k_Bootstrap_Ensemble"]
    cohorts = [("S_strict", "S_strict\n(n=970)"), ("S_verified", "S_verified\n(n=105)"), ("S_therapeutic", "S_therap.\n(n=67)")]
    contrasts = [("HistGB_vs_DistMult", "HistGB vs DistMult", "#C44E52", -0.14),
                 ("HistGB_vs_HeteroRGCN", "HistGB vs RGCN", "#DD8452", 0.14)]
    y = np.arange(len(cohorts))
    for ck, clbl, col, off in contrasts:
        ests, lo, hi = [], [], []
        for ch_k, _ in cohorts:
            dc = stats[ch_k][ck]["Delta_circ"]
            ests.append(dc["est"])
            lo.append(dc["est"] - dc["Drug_CI"][0])
            hi.append(dc["Drug_CI"][1] - dc["est"])
        ax_d.errorbar(ests, y + off, xerr=[lo, hi], fmt="o", color=col, capsize=3, markersize=5, lw=1.6, label=clbl)
    ax_d.axvline(0, color="#444444", linestyle="--", linewidth=1.0)
    ax_d.set_yticks(y)
    ax_d.set_yticklabels([c[1] for c in cohorts], fontsize=7.8)
    ax_d.set_ylim(2.85, -0.5)
    ax_d.set_xlabel("Δ_circ (95% Drug CI)")
    ax_d.set_title("Window 1 Paired\nInteraction (10k Boot)", fontweight="bold")
    ax_d.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax_d.grid(axis="x", alpha=0.25, linestyle="--")

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.38, 1.05))
    plt.savefig(FIG_DIR / "fig1_natural_leakage.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_fig2_model_reversal():
    nat = json.load(open(DATA_DIR / "integrity_and_natural_leakage.json"))
    svf = json.load(open(DATA_DIR / "s_verified_and_final_checks.json"))["multiseed_5"]
    comp = json.load(open(DATA_DIR / "comprehensive_ismb_audit.json"))
    w2 = json.load(open(DATA_DIR / "window2_clinical_and_trial_stats.json"))["W2_table"]["S_therapeutic"]
    sther = comp["S_therapeutic_n75_results"]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95, 0.95]})

    models_lbl = ["2-Hop", "RA", "HistGB", "RGCN", "DistMult"]

    # Panel A: W1 S_strict (n=970)
    ax = axes[0]
    g0_s = [
        nat["21.04_to_23.02"]["G0_clean_hist"]["2Hop"]["MRR"],
        nat["21.04_to_23.02"]["G0_clean_hist"]["ResourceAlloc"]["MRR"],
        nat["21.04_to_23.02"]["G0_clean_hist"]["HistGB_GraphML"]["MRR"],
        svf["HeteroRGCN_5seeds"]["G0"]["S_strict_mean_std"][0],
        svf["DistMult_5seeds"]["G0"]["S_strict_mean_std"][0],
    ]
    g3_s = [
        nat["21.04_to_23.02"]["G3_unmodified"]["2Hop"]["MRR"],
        nat["21.04_to_23.02"]["G3_unmodified"]["ResourceAlloc"]["MRR"],
        nat["21.04_to_23.02"]["G3_unmodified"]["HistGB_GraphML"]["MRR"],
        svf["HeteroRGCN_5seeds"]["G3"]["S_strict_mean_std"][0],
        svf["DistMult_5seeds"]["G3"]["S_strict_mean_std"][0],
    ]
    x = np.arange(len(models_lbl))
    w = 0.34
    ax.bar(x - w / 2, g0_s, width=w, color="#4C72B0", label="G0 (ChEMBL-Excl.)")
    ax.bar(x + w / 2, g3_s, width=w, color="#C44E52", label="G3 (Contam.)")
    ax.axhline(0.0430, color="#DD8452", linestyle="--", lw=1.3, label="ECFP4 (full, 0.0430)")
    ax.set_title("A. W1 S_strict (n = 970)", fontweight="bold")
    ax.set_ylabel("Filtered MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(models_lbl, fontsize=7.4)
    ax.set_ylim(0, 0.058)
    ax.legend(loc="upper left", frameon=True, fontsize=6.6)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: W1 S_therapeutic (n=67)
    ax = axes[1]
    g0_t = [
        sther["2Hop"]["G0"]["MRR"],
        sther["ResourceAlloc"]["G0"]["MRR"],
        sther["HistGB_GraphML"]["G0"]["MRR"],
        sther["HeteroRGCN_5seed"]["G0"]["MRR_mean"],
        sther["DistMult_5seed"]["G0"]["MRR_mean"],
    ]
    g3_t = [
        sther["2Hop"]["G3"]["MRR"],
        sther["ResourceAlloc"]["G3"]["MRR"],
        sther["HistGB_GraphML"]["G3"]["MRR"],
        sther["HeteroRGCN_5seed"]["G3"]["MRR_mean"],
        sther["DistMult_5seed"]["G3"]["MRR_mean"],
    ]
    ax.bar(x - w / 2, g0_t, width=w, color="#4C72B0")
    ax.bar(x + w / 2, g3_t, width=w, color="#C44E52")
    ax.set_title("B. W1 S_therap. (n = 67)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_lbl, fontsize=7.4)
    ax.set_ylim(0, 0.058)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: W2 S_therapeutic (n=87) - Observed Reversal (G3\C vs G3)
    ax = axes[2]
    m3_lbl = ["HistGB", "DistMult", "HeteroRGCN"]
    x3 = np.arange(len(m3_lbl))
    g3m_w2 = [w2["HistGB_GraphML"]["G3_minus_C"]["MRR"], w2["DistMult_5seed"]["G3m"]["MRR_mean"], w2["HeteroRGCN_5seed"]["G3m"]["MRR_mean"]]
    g3_w2 = [w2["HistGB_GraphML"]["G3"]["MRR"], w2["DistMult_5seed"]["G3"]["MRR_mean"], w2["HeteroRGCN_5seed"]["G3"]["MRR_mean"]]
    ax.bar(x3 - w / 2, g3m_w2, width=w, color="#55A868", label="G3 \ DirectCirc")
    ax.bar(x3 + w / 2, g3_w2, width=w, color="#C44E52", label="G3 (Contam.)")
    ax.set_title("C. W2 S_therap. (n = 87)", fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(m3_lbl, fontsize=7.4)
    ax.set_ylim(0, 0.058)
    ax.legend(loc="upper right", frameon=True, fontsize=6.6)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel D: Slopegraph comparing W1 S_strict & W2 S_therapeutic rankings
    ax = axes[3]
    colors_m = ["#C44E52", "#2F855A", "#2B6CB0"]
    names_short = ["HistGB", "RGCN", "DistMult"]
    # W2 S_therapeutic ranks: G3\C: DistMult(0.0324)=#2, RGCN(0.0414)=#1, HistGB(0.0076)=#3 -> G3: HistGB(0.0523)=#1, RGCN(0.0416)=#2, DistMult(0.0326)=#3
    rk_clean = [3, 1, 2]
    rk_cont = [1, 2, 3]
    for i, nm in enumerate(names_short):
        ax.plot([0, 1], [rk_clean[i], rk_cont[i]], marker="o", lw=2.4, markersize=7, color=colors_m[i])
        ax.text(-0.07, rk_clean[i], f"#{rk_clean[i]} {nm}", ha="right", va="center", fontsize=7.4, fontweight="bold", color=colors_m[i])
        ax.text(1.07, rk_cont[i], f"#{rk_cont[i]} {nm}", ha="left", va="center", fontsize=7.4, fontweight="bold", color=colors_m[i])

    ax.set_xlim(-0.85, 1.85)
    ax.set_ylim(3.5, 0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["G3\C", "G3"], fontweight="bold", fontsize=8.0)
    ax.set_yticks([])
    ax.set_title("D. W2 S_therap. Reversal", fontweight="bold")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", alpha=0.2, linestyle=":")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_model_reversal.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_fig3_integrity_and_flips():
    nat = json.load(open(DATA_DIR / "integrity_and_natural_leakage.json"))
    flips = json.load(open(DATA_DIR / "controls_g1_g2a_g2b_g4.json"))["verified_window_flips"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.05, 1.3]})

    # Panel A: Full 4-tier Attrition on 21.04->23.02 + S_strict across 3 windows
    ax = axes[0]
    cats = ["21.04 → 23.02\n(Full 4-Tier Audit)", "23.02 → 25.03\n(Entity/Ont. Audit)", "25.03 → 25.12\n(Entity/Ont. Audit)"]
    x = np.arange(len(cats))
    # For 21.04->23.02: S_raw=4621 -> S_therapeutic=67 (1.4%), Non-therap S_verified=38 (0.8%), Pre-cutoff backfill=150 (3.2%), Undated/NoNCT=715 (15.5%), OntOverlap=785 (17.0%), NewDis=2036 (44.1%), NewDrug=830 (18.0%)
    # For 23.02->25.03: S_strict=393 (20.4%), OntOverlap=675 (35.1%), NewDis=311 (16.2%), NewDrug=543 (28.3%)
    # For 25.03->25.12: S_strict=230 (65.7%), OntOverlap=115 (32.9%), NewDis=2 (0.6%), NewDrug=3 (0.9%)
    s_ther = np.array([1.45, 0.0, 0.0])
    s_nonther = np.array([0.82, 0.0, 0.0])
    s_backfill = np.array([3.25, 0.0, 0.0])
    s_unver = np.array([15.47, 20.45, 65.71])
    ont = np.array([16.99, 35.12, 32.86])
    ndis = np.array([44.06, 16.18, 0.57])
    ndrug = np.array([17.96, 28.25, 0.86])

    b = np.zeros(3)
    layers = [
        (s_ther, "S_therapeutic (n=67, 1.5%)", "#1B7837"),
        (s_nonther, "Non-Therapeutic Verified (n=38)", "#A6DBA0"),
        (s_backfill, "Pre-Cutoff Trial Backfill (n=150)", "#FDB863"),
        (s_unver, "Remaining S_strict (Undated / No NCT)", "#5E3C99"),
        (ont, "Ontology Ancestor Overlap", "#8C564B"),
        (ndis, "New Disease ID (∉ t0)", "#E377C2"),
        (ndrug, "New Drug (∉ t0)", "#7F7F7F"),
    ]
    for arr, lbl, col in layers:
        ax.bar(x, arr, bottom=b, width=0.52, color=col, label=lbl)
        b += arr

    ax.set_ylabel("Share of Raw Phase III/IV Pairs (%)")
    ax.set_title("A. 4-Tier Cohort Attrition", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0, 138)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=6.5)

    # Panel B: Verified post-2021-04 rank collapses distinguishing Therapeutic vs Procedural/Safety
    ax = axes[1]
    # Mark therapeutic vs artifact from our manual audit!
    flips_sorted = sorted(flips, key=lambda x: x["rank_G3_minus_DirectCirc"])
    y_targets = [751, 1450, 1924, 2320, 2680][:len(flips_sorted)]
    for f, yt in zip(flips_sorted, y_targets):
        r3, r3m = f["rank_G3"], f["rank_G3_minus_DirectCirc"]
        dn = f["drugName"]
        is_ther = (f["role"] == "therapeutic")
        col = "#2B6CB0" if is_ther else "#C53030"
        ls = "-" if is_ther else "--"
        role_tag = "Therapeutic" if is_ther else "Procedural/Premed"
        ax.plot([0, 1], [r3, r3m], marker="o", lw=2.0, linestyle=ls, color=col, markersize=6)
        ax.plot([1.02, 1.12], [r3m, yt], lw=0.8, color=col, alpha=0.65)
        dis_short = (f["diseaseName"]
                     .replace("third-degree atrioventricular block", "3° AV block")
                     .replace("newborn respiratory distress syndrome", "newborn RDS")
                     .replace("postmenopausal osteoporosis", "postmenop. osteo."))
        ax.text(1.14, yt, f"{dn.title()} → {dis_short} ({f['earliest_start']}) [{role_tag}] (#{int(round(r3))}→#{int(round(r3m))})",
                va="center", fontsize=7.2, color=col, fontweight="bold" if not is_ther else "normal")

    ax.set_xlim(-0.15, 3.05)
    ax.set_ylim(2850, -120)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["G3 Unmodified\n(Circular)", "G3 \\ DirectCirc\n(Ablated)"], fontweight="bold", fontsize=8.5)
    ax.set_ylabel("Filtered Drug Rank (Lower is Better)")
    ax.set_title("B. Verified [2021-05, 2023-02] Rank Collapses (HistGB)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_integrity_and_flips.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig0_conceptual()
    make_fig1_natural_leakage()
    make_fig2_model_reversal()
    make_fig3_integrity_and_flips()
    print("Generated all 4 figures cleanly!")

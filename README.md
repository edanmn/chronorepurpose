# ChronoRepurpose: Quantifying Indication-Derived Circularity in Biomedical Knowledge Graphs

Companion repository for the ISMB/ECCB 2027 submission *"When Knowledge Graphs Know the Answer: Quantifying Indication-Derived Circularity and Model-Ranking Reversals in Drug Repurposing"*.

## 1. Environment Setup
Tested on Python 3.11+ with the pinned dependencies in `requirements.txt`:
```bash
pip install -r requirements.txt
```

## 2. Data Acquisition
Place downloaded source tables under `data/audit/`:
- **Open Targets Platform releases** (`21.04`, `23.02`, `25.03`, `25.12`): Download `associationByDatasourceDirect`, `knownDrugAggregated`, `diseases`, `targets`, and `molecule` Parquet tables from the Open Targets FTP (`ftp://ftp.ebi.ac.uk/pub/databases/opentargets/platform/<RELEASE>/output/etl/parquet/`).
- **PrimeKG**: Download `kg.csv` / `nodes.tab` from Harvard Dataverse (`doi:10.7910/DVN/IXA7BM`) into `data/audit/primekg_edges.csv` and `data/audit/primekg_nodes.tab`.
- **ClinicalTrials.gov API v2**: Queried live via `https://clinicaltrials.gov/api/v2/studies/{NCTId}` (cached date/role manifests for all 214 $\mathcal{S}_{\text{verified}}$ pairs are included in `manifests/`).

## 3. Repository Structure
- `scripts/audit_integrity_and_natural_leakage.py`: Four-tier cohort filtering ($\mathcal{S}_{\text{raw}} \rightarrow \mathcal{S}_{\text{strict}}$) and multi-cutoff circularity inflation ($G_0, G_3 \setminus \text{DirectCirc}, G_3$).
- `scripts/build_s_verified_and_audit_cases.py` & `scripts/validate_window2_clinical.py`: ClinicalTrials.gov API v2 `StartDate` / `StudyFirstPostDate` verification ($\mathcal{S}_{\text{verified}}$).
- `scripts/run_clinical_agreement_and_sensitivity.py` & `scripts/run_w2_consensus_inclusive.py`: Inter-annotator agreement ($\kappa$) and Consensus/Inclusive sensitivity analyses.
- `scripts/run_s_verified_and_final_checks.py` & `scripts/run_window2_and_stats_update.py`: Multi-seed `DistMult` and 2-layer `HeteroRGCN` training (Seeds 42--46 in Window 1; 42--44 in Window 2) and Settings A/B fairness evaluation.
- `scripts/run_final_abcd_checks.py`: Algorithm 1 provenance reconstruction validation and Holm--Bonferroni-adjusted 10,000-replicate clustered bootstraps.
- `scripts/run_final_reviewer_abc.py` & `scripts/run_g0_hist_chembl_baseline.py`: Strictly historical $t_0$ vocabulary checks, per-seed Window 2 $\Delta_{\text{circ}}$, and $G_0^{\text{+hist-chembl}}$ baseline.
- `scripts/audit_clinicaltrials_and_chem_fairness.py`: `ECFP4` Tanimoto and Murcko scaffold stratification.
- `scripts/audit_primekg_provenance.py`: PrimeKG flattened-schema and overlap-sensitivity audit.
- `scripts/make_figures.py`: Reproduces all four manuscript figures.
- `manifests/`: Cached ClinicalTrials.gov date-verified cohorts and manual role annotations.
- `expected_outputs/`: Reference JSON outputs for all tables and statistical tests.

## 4. Execution Order
Run from the repository root (with `data/audit/` populated):
```bash
python3 scripts/audit_integrity_and_natural_leakage.py
python3 scripts/build_s_verified_and_audit_cases.py
python3 scripts/validate_window2_clinical.py
python3 scripts/run_s_verified_and_final_checks.py
python3 scripts/run_window2_and_stats_update.py
python3 scripts/run_final_abcd_checks.py
python3 scripts/run_final_reviewer_abc.py
python3 scripts/run_clinical_agreement_and_sensitivity.py
python3 scripts/run_w2_consensus_inclusive.py
python3 scripts/run_g0_hist_chembl_baseline.py
python3 scripts/audit_clinicaltrials_and_chem_fairness.py
python3 scripts/audit_primekg_provenance.py
python3 scripts/make_figures.py
```

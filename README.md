# DeepECG_Evaluation_HEEDB

Analysis code for **"Large-Scale External Evaluation of DeepECG-SL and DeepECG-SSL Against Automated Report-Derived Labels in the Harvard-Emory ECG Database"** (Dostie et al., manuscript under review).

We applied two open ECG interpretation models, DeepECG-SL and DeepECG-SSL, without retraining to 11.2 million 12-lead ECGs from Massachusetts General Hospital (MGH) and Emory University Hospital. We scored 77 American Heart Association diagnostic patterns against labels derived from the Marquette 12SL statements. This repository holds the code that built the cohort, computed performance, compared the two models with each other and with two open foundation models (ECG-FM and ECGFounder), and ran the subgroup and acquisition-era analyses.

> **No data are included.** HEEDB is a restricted, credentialed-access dataset. Every script reads files you must obtain yourself under a data use agreement (see [Data access](#data-access)).

---

## Contents

| Folder | Script | What it does | Used for |
|---|---|---|---|
| `cohort/` | `Sample_40k.py` | Draws 1,000- and 40,000-ECG samples used to debug the pipeline before the full run | — |
| | `scan_npy.py` | Lists the recordings that have a preprocessed waveform | Figure 1 |
| | `convert_probs.py` | Converts the DeepECG probability exports (CSV, ~44 GB) to parquet | — |
| | `build_cohort.py` | Joins demographics, harmonizes sex, race and age (site-specific age top-coding), assigns 5-year acquisition bins | Table 1 |
| | `summarize_cohort.py` | Cohort characteristics by site and pooled | Table 1 |
| | `mgh_exclusion_reasons.py` | Checks the WFDB headers of released MGH recordings that were never converted | Results (cohort) |
| `performance/` | `compute_pooled_metrics.py` | Per-pattern AUROC, AUPRC, with 95% CIs from 100 subsamples of 80% (runs inside the DeepECG_Docker container) | Table 2, Figure 3 |
| | `fixed_threshold_metrics.py` | Sensitivity, specificity, PPV, NPV and flag counts at the published per-pattern thresholds | Table 2, Discussion |
| | `domain_ci_rescaled.py` | Domain macro-AUROC and micro-AUPRC with subsampling CIs rescaled to full-sample width; pooled micro-AUROC | Table 2 |
| `sl_vs_ssl/` | `paired_delong.py` | Paired DeLong per pattern, Benjamini-Hochberg, equivalence against a ±0.01 AUROC margin | Results (equivalence) |
| | `domain_bootstrap.py` | Paired domain-level SL-minus-SSL difference | Results |
| `subgroups/` | `validate_gt_proxy.py` | Checks that the Emory label (thresholded classifier score) matches the MGH label definition | Methods |
| | `fairness.py` | Per pattern, site and model: AUROC (DeLong CI), sensitivity, specificity by sex, race, age band and acquisition bin | Results (subgroups) |
| | `subgroup_tables.py` | Domain-level subgroup AUROC and pattern-level spreads | Table 3 |
| | `spread_null.py` | Spread expected from sampling error alone (simulation under no heterogeneity) | Results |
| `acquisition_era/` | `spectral_by_era.py` | Signal power and spectral edge by 5-year bin; Spearman correlation with era AUROC | Results (era) |
| | `spectral_within_era.py` | Within-era test of amplitude against label drift | Results |
| | `flat_leads_scan.py`, `flat_leads_summary.py` | Leads without signal by era, crossed with the 12SL poor-data-quality flag | Results |
| `foundation_models/` | `run_fm.sh`, `run_fm_inference.py`, `fm_common.py` | Runs ECG-FM and ECGFounder on HEEDB and stores their full native outputs (`selftest`, `calibrate`, `infer`) | — |
| | `make_emory_manifest.py` | Emory manifest with local waveform paths | — |
| | `deepecg_labels.py` | The 77-, 47- and 14-label sets of the DeepECG study | — |
| | `compare_models.py` | Four-model AUROC on the 14 shared diagnoses (11,027,773 ECGs) | Figure 4 |
| | `fm_paired.py` | Paired DeLong, DeepECG vs each foundation model; AUPRC CIs | Figure 4 p values |
| | `fm_name_mapping.py` | Sensitivity analysis with the name-based output mapping of the development study | Results |
| `reference/` | `aha_taxonomy_77_patterns.csv` | Assignment of the 77 patterns to six domains | Domains |

Not included: figure, table-formatting and manuscript-building scripts.

---

## Data access

HEEDB ([Koscova et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12083575/)) is distributed by the Brain Data Science Platform to credentialed users. Access required:

1. Approval as a credentialed user by the data host.
2. CITI "Data or Specimens Only Research" training.
3. A signed data use agreement and local institutional approval. Our analysis ran on secure servers at the Montreal Heart Institute.

The files were then mirrored from the HEEDB S3 bucket with the AWS CLI (`aws s3 sync s3://<heedb-bucket>/<prefix>/ /secure/heedb_raw/ --profile heedb`). Do not commit any waveform, label or patient-level file to this repository.

The development-study supplementary workbook (Nolin-Lapalme et al., Supplementary Tables 11, 16 and 24) supplies the published decision thresholds and historical domain AUROCs. Download it from the publisher and save it as `$HEEDB_ROOT/Inputs/ref9_supplementary_tables.xlsx`.

---

## Workflow

### 1. DeepECG inference

The models were run with the released pipeline, [HeartWise-AI/DeepECG_Docker](https://github.com/HeartWise-AI/DeepECG_Docker), in `full_run` mode with frozen weights. It preprocesses the waveforms to 12 × 2,500 samples (250 Hz, 10 s) and writes, for every ECG and pattern:

- the model probability (`*_sig_model`)
- the BERT classifier label from the 12SL statement (`*_bert_model`, and `*_bert_gt` for MGH)

The data exploration and sampling steps that preceded the full run are documented in the [earlier validation repository](https://github.com/nicolasdostie/DeepECG_Validation_HEEDB). The full run took about 10 days for MGH.

Copy `utils/constants.py` from DeepECG_Docker to `$HEEDB_ROOT/Inputs/constants.py`. Several scripts read the 77 pattern names and BERT thresholds from it.

### 2. Set up

```bash
git clone https://github.com/HeartWise-AI/DeepECG_Evaluation_HEEDB.git
pip install -r requirements.txt
export HEEDB_ROOT=/secure/heedb_work      # working directory, see layout below
```

Expected layout under `$HEEDB_ROOT`:

```
preprocessed/ecg_npy/                    preprocessed waveforms (.npy, 250 Hz)
preprocessed/*.parquet                   HEEDB record manifests (MGH, Emory)
outputs/*_ecg_machine_diagnosis_probabilities.csv   DeepECG_Docker outputs
outputs/tables/TableS1_AHA_taxonomy.csv  = reference/aha_taxonomy_77_patterns.csv
Inputs/constants.py                      from DeepECG_Docker
Inputs/ref9_supplementary_tables.xlsx    development-study supplement
demographics_analysis/cache/             written by cohort/ (parquet caches)
analyses/                                written by several analysis scripts
```

Scripts write their outputs under `$HEEDB_ROOT`; the path of each output is in the script's docstring.

### 3. Run order

```bash
# cohort
python cohort/scan_npy.py
python cohort/convert_probs.py
python cohort/build_cohort.py
python cohort/summarize_cohort.py
python cohort/mgh_exclusion_reasons.py

# performance (compute_pooled_metrics.py runs inside the DeepECG_Docker container, /app)
python performance/compute_pooled_metrics.py
python performance/fixed_threshold_metrics.py
python performance/domain_ci_rescaled.py

# DeepECG-SL vs DeepECG-SSL
python sl_vs_ssl/paired_delong.py
python sl_vs_ssl/domain_bootstrap.py

# subgroups
python subgroups/validate_gt_proxy.py
python subgroups/fairness.py
python subgroups/subgroup_tables.py
python subgroups/spread_null.py

# acquisition era
python acquisition_era/spectral_by_era.py
python acquisition_era/spectral_within_era.py
python acquisition_era/flat_leads_scan.py e1
python acquisition_era/flat_leads_summary.py

# foundation models (GPU)
export CKPT_ECGFM=/path/mimic_iv_ecg_finetuned.pt
export CKPT_FOUNDER=/path/12_lead_ECGFounder.pth
export FAIRSEQ_SIGNALS=/path/fairseq-signals
python foundation_models/make_emory_manifest.py
for c in mgh emory; do
  bash foundation_models/run_fm.sh $c selftest
  bash foundation_models/run_fm.sh $c calibrate
  bash foundation_models/run_fm.sh $c infer
done
python foundation_models/compare_models.py
python foundation_models/fm_paired.py            # add 'ap' for AUPRC CIs
FM_REF_DIR=/path/to/development_study_fm_files python foundation_models/fm_name_mapping.py
```

Several steps scan 11 million recordings and take hours. Run them detached (`nohup` or `setsid`).

---

## Methods notes

- **Labels.** The reference standard is the DeepECG BERT text classifier applied to the automated 12SL statements, at the thresholds in the DeepECG code. It is not a cardiologist label. At MGH it is the exported `*_bert_gt`; at Emory it is `*_bert_model` thresholded identically (checked by `validate_gt_proxy.py`).
- **Unit of analysis.** The recording. Repeated recordings from a patient are treated as independent.
- **Confidence intervals.** These are 2.5th and 97.5th percentiles over 100 subsamples of 80% of recordings, drawn without replacement (seed 42). Such a subsample has about one quarter of the full-sample variance, so the reported half-widths are doubled (`domain_ci_rescaled.py`). Subgroup CIs use DeLong standard errors.
- **Foundation models.** Both were run as released, on the 250 Hz waveforms linearly upsampled to their native 500 Hz (`--input-sample-rate 250`). Output columns were assigned to DeepECG labels by a one-to-one assignment that maximizes AUROC on a calibration sample of up to 100,000 recordings per site. That sample is excluded from the comparison. `fm_name_mapping.py` repeats the comparison with the released label names. ECGFounder was trained in part on HEEDB.
- **Known limitation.** For ECG-FM, the two 5 s segments of each recording were combined with mean or max according to a provisional column order. Three columns received the other rule; the main one is ventricular paced (mean instead of max).

---

## Requirements

Python 3.10. Statistical analyses: `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `joblib`, `openpyxl`. Foundation-model inference also needs PyTorch with CUDA, [fairseq-signals](https://github.com/Jwoo5/fairseq-signals) (ECG-FM) and `omegaconf`. `foundation_models/vendor/net1d.py` is the ECGFounder architecture, vendored from [PKUDigitalHealth/ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) (MIT License).

## Related repositories

- [HeartWise-AI/DeepECG_Docker](https://github.com/HeartWise-AI/DeepECG_Docker): models and inference pipeline
- [nicolasdostie/DeepECG_Validation_HEEDB](https://github.com/nicolasdostie/DeepECG_Validation_HEEDB): data exploration and pilot runs

## Citation

Please cite the DeepECG development study:

> Nolin-Lapalme A, Sowa A, Delfrate J, et al. Foundation models for electrocardiogram interpretation: clinical implications. *Eur Heart J.* 2026.

The citation for this evaluation will be added on publication.

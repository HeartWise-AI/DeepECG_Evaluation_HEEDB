# DeepECG_Evaluation_HEEDB

**Last updated: 2026-12-30**

Analysis code for the large-scale external evaluation of DeepECG-SL and DeepECG-SSL against automated report-derived labels in the Harvard-Emory ECG Database (HEEDB).

We applied two open ECG interpretation models, DeepECG-SL and DeepECG-SSL, without retraining to 11.2 million 12-lead ECGs from Massachusetts General Hospital (MGH) and Emory University Hospital. We scored 77 American Heart Association diagnostic patterns against labels derived from the Marquette 12SL statements. This repository holds the code that built the cohort, computed performance, compared the two models with each other and with two open foundation models (ECG-FM and ECGFounder), and ran the subgroup, acquisition-era, sampling-rate and adult-only analyses.

> **No data are included.** HEEDB is a restricted, credentialed-access dataset. Every script reads files you must obtain yourself under a data use agreement (see [Data access](#data-access)).

---

## Change log

| Date | Change |
|---|---|
| **2026-12-30** | Emory limb-lead correction (aVL, aVF) for all four models and the signal analyses. Patient-clustered bootstrap as the primary DeepECG-SL versus DeepECG-SSL comparison. Sampling-rate, adult-only, common-pattern and missing-statement sensitivity analyses. In the stricter adult-only analysis, top-coded ages (85 or older at MGH, 90 or older at Emory) now count as documented adult ages. ECG-FM segment aggregation corrected. 95% CIs by diagnostic category. Development-study domain AUROCs as macro-averages. `performance/pooled_metrics.py` replaces `compute_pooled_metrics.py`. Output files renamed descriptively. |
| 2026-12-07 | First release of the analysis code. |

Results produced with the 2026-12-07 version differ from the current ones for Emory and for the pooled cohort.

---

## Contents

| Folder | Script | What it does |
|---|---|---|
| `cohort/` | `Sample_40k.py` | Draws 1,000- and 40,000-ECG samples used to debug the pipeline before the full run |
| | `scan_npy.py` | Lists the recordings that have a preprocessed waveform |
| | `convert_probs.py` | Converts the DeepECG probability exports (CSV, ~44 GB) to parquet |
| | `build_cohort.py` | Joins demographics, harmonizes sex, race and age (site-specific age top-coding), assigns 5-year acquisition bins |
| | `summarize_cohort.py` | Cohort characteristics by site and pooled |
| | `mgh_exclusion_reasons.py` | Checks the WFDB headers of released MGH recordings that were never converted |
| `inference/` | `emory_leads.py` | Recomputes Emory aVL and aVF from leads I and II |
| | `run_deepecg_emory.py` | Scores Emory with DeepECG-SL and DeepECG-SSL on the corrected leads (GPU) |
| | `assemble_emory_scores.py` | Puts the corrected Emory scores in the parquet cache and reports the effect of the correction |
| `performance/` | `pooled_metrics.py` | Per-pattern and domain AUROC, AUPRC and threshold metrics; AUROC by acquisition bin |
| | `fixed_threshold_metrics.py` | Sensitivity, specificity, PPV, NPV and flag counts at the published per-pattern thresholds |
| | `domain_ci_rescaled.py` | Domain macro-AUROC and micro-AUPRC with subsampling CIs rescaled to full-sample width; pooled micro-AUROC |
| | `development_study_macro.py` | Development-study domain AUROCs, macro-averaged over the same patterns as HEEDB |
| `sl_vs_ssl/` | `build_arrays.py` | Caches labels, scores and patient clusters as arrays |
| | `clustered_bootstrap.py` | **Primary comparison.** Paired per-pattern and domain differences with patient-clustered bootstrap CIs and a ±0.01 AUROC equivalence margin; also runs the adult-only, missing-statement and sampling-rate subsets |
| | `paired_delong.py` | Paired DeLong per pattern with Benjamini-Hochberg correction (recordings treated as independent) |
| | `domain_bootstrap.py` | Domain-level differences from 80% subsamples of recordings (recordings treated as independent) |
| `sampling_rate/` | `scan_mgh.py`, `scan_emory.py`, `align_sampling_rate.py` | Native sampling rate (250 or 500 Hz) of every recording, from file size |
| | `era_by_sampling_rate.py` | AUROC by acquisition era within each native sampling rate, and at MGH within the Emory years |
| `subgroups/` | `validate_gt_proxy.py` | Checks that the Emory label (thresholded classifier score) matches the MGH label definition |
| | `fairness.py` | Per pattern, site and model: AUROC (DeLong CI), sensitivity, specificity by sex, race, age band and acquisition bin |
| | `subgroup_tables.py` | Domain-level subgroup AUROC and pattern-level gaps |
| | `spread_null.py` | Gap expected from sampling error alone (simulation under no heterogeneity) |
| | `suppression.py` | Suppressed subgroup results, and subgroup AUROC on patterns evaluable in every subgroup |
| `acquisition_era/` | `spectral_by_era.py` | Signal power and spectral edge by 5-year bin; Spearman correlation with era AUROC |
| | `spectral_within_era.py` | Within-era test of amplitude against label drift |
| | `flat_leads_scan.py`, `flat_leads_summary.py` | Leads without signal by era, crossed with the 12SL poor-data-quality flag |
| `foundation_models/` | `run_fm.sh`, `run_fm_inference.py`, `fm_common.py` | Runs ECG-FM and ECGFounder on HEEDB and stores their full native outputs (`selftest`, `calibrate`, `infer`) |
| | `make_emory_manifest.py` | Emory manifest with local waveform paths |
| | `deepecg_labels.py` | The 77-, 47- and 14-label sets of the DeepECG study |
| | `compare_models.py` | Four-model AUROC on the 14 shared diagnoses (11,027,773 ECGs) |
| | `category_ci.py`, `category_ci_summarize.py` | 95% CIs per diagnosis, per category and overall |
| | `fm_paired.py` | Paired DeLong, DeepECG vs each foundation model; AUPRC CIs |
| | `fm_name_mapping.py` | Sensitivity analysis with the name-based output mapping of the development study |
| | `sensitivity_subsets.py` | Four-model comparison in adults, without recordings lacking a 12SL statement, and by native sampling rate |
| `reference/` | `aha_taxonomy_77_patterns.csv` | Assignment of the 77 patterns to six domains |

---

## Data access

HEEDB ([Koscova et al., Sci Data 2026](https://doi.org/10.1038/s41597-026-06861-9)) is distributed by the Brain Data Science Platform to credentialed users. Access required:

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

**Emory is scored a second time.** The Emory files store leads aVL and aVF as -III/2 and III/2. Both are recomputed from leads I and II (aVL = I - II/2, aVF = II - I/2) and all 998,843 Emory recordings are rescored with `inference/run_deepecg_emory.py`, which follows the steps of the released pipeline. The labels do not depend on the signal and are kept from the first run. This rescoring used DeepECG_Docker commit `405e7da`, with one loader argument renamed to match the installed fairseq-signals version (`arg_overrides` to `model_overrides` in `models/wcr_ecg_transformer.py`). MGH files store both leads correctly and were not rescored.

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
outputs/tables/aha_taxonomy_77_patterns.csv         copy of reference/aha_taxonomy_77_patterns.csv
Inputs/constants.py                      from DeepECG_Docker
Inputs/ref9_supplementary_tables.xlsx    development-study supplement
demographics_analysis/cache/             written by cohort/ (parquet caches)
outputs/deepecg_emory/                   corrected Emory scores (inference/)
analyses/                                written by several analysis scripts
analyses/clustered/                      arrays and outputs of the clustered and sampling-rate analyses
I0001/WFDB/, I0006/WFDB/                 original HEEDB files (sampling-rate scan only)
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

# corrected Emory scores (GPU); always after convert_probs.py, which writes the uncorrected ones
export DEEPECG_DOCKER=/path/DeepECG_Docker
export DEEPECG_SL_WEIGHTS=/path/efficientnet_deepecg_unscaled.pt
export FAIRSEQ_SIGNALS=/path/fairseq-signals
python foundation_models/make_emory_manifest.py
PYTHONPATH=$FAIRSEQ_SIGNALS python inference/run_deepecg_emory.py $HEEDB_ROOT/outputs/deepecg_emory --fix 1
python inference/assemble_emory_scores.py

# performance
python performance/pooled_metrics.py
python performance/fixed_threshold_metrics.py
python performance/domain_ci_rescaled.py
python performance/development_study_macro.py

# sampling rate and DeepECG-SL vs DeepECG-SSL
python sampling_rate/scan_mgh.py
python sampling_rate/scan_emory.py
python sl_vs_ssl/build_arrays.py
python sampling_rate/align_sampling_rate.py
python sl_vs_ssl/clustered_bootstrap.py full 500
for s in adult adult_known with_statement mgh250 mgh500 emory250 emory500; do python sl_vs_ssl/clustered_bootstrap.py $s 200; done
python sampling_rate/era_by_sampling_rate.py
python sl_vs_ssl/paired_delong.py
python sl_vs_ssl/domain_bootstrap.py

# subgroups
python subgroups/validate_gt_proxy.py
python subgroups/fairness.py
python subgroups/subgroup_tables.py
python subgroups/spread_null.py
python subgroups/suppression.py

# acquisition era
python acquisition_era/spectral_by_era.py
python acquisition_era/spectral_within_era.py
python acquisition_era/flat_leads_scan.py e1
python acquisition_era/flat_leads_summary.py

# foundation models (GPU); run_fm.sh applies the lead correction to Emory
export CKPT_ECGFM=/path/mimic_iv_ecg_finetuned.pt
export CKPT_FOUNDER=/path/12_lead_ECGFounder.pth
for c in mgh emory; do
  bash foundation_models/run_fm.sh $c selftest
  bash foundation_models/run_fm.sh $c calibrate
  bash foundation_models/run_fm.sh $c infer
done
python foundation_models/compare_models.py
python foundation_models/category_ci.py
python foundation_models/category_ci_summarize.py
python foundation_models/fm_paired.py            # add 'ap' for AUPRC CIs
python foundation_models/sensitivity_subsets.py
FM_REF_DIR=/path/to/development_study_fm_files python foundation_models/fm_name_mapping.py
```

Several steps scan 11 million recordings and take hours. Run them detached (`nohup` or `setsid`).

---

## Methods notes

- **Labels.** The reference standard is the DeepECG BERT text classifier applied to the automated 12SL statements, at the thresholds in the DeepECG code. It is not a cardiologist label. At MGH it is the exported `*_bert_gt`; at Emory it is `*_bert_model` thresholded identically (checked by `validate_gt_proxy.py`).
- **Recordings without a 12SL statement.** HEEDB gives no statement ("No codes found") for 146,821 analyzed recordings (1.3%: 116,658 at MGH, 30,163 at Emory). The classifier labels them negative for all 77 patterns. They are kept in the main analysis, and the `with_statement` subset repeats it without them.
- **Unit of analysis.** The recording. In the primary DeepECG-SL versus DeepECG-SSL comparison, recordings are clustered by patient. The 27,328 Emory recordings without a patient identifier each form their own cluster. DeLong tests, subgroup CIs and subsampling CIs treat recordings as independent.
- **Primary comparison.** `clustered_bootstrap.py` draws one Poisson(1) weight per patient and replicate and applies the same weights to both models and all patterns, so differences are paired (500 replicates for the full cohort, 200 for the subsets). Models are called equivalent when the 95% CI of the AUROC difference lies within ±0.01.
- **Other confidence intervals.** Percentiles over 100 subsamples of 80% of recordings, drawn without replacement (seed 42). Such a subsample has about one quarter of the full-sample variance, so the reported half-widths are doubled (`domain_ci_rescaled.py`, `category_ci_summarize.py`). Subgroup CIs use DeLong standard errors.
- **DeepECG-SSL dropout.** The released pipeline does not switch DeepECG-SSL to evaluation mode, so dropout is active during scoring. The analyses use the scores as released. `run_deepecg_emory.py` also stores scores with dropout disabled: mean Emory AUROC was 0.948 either way. The effect at MGH was not measured.
- **Foundation models.** Both were run as released, on the 250 Hz waveforms linearly upsampled to their native 500 Hz (`--input-sample-rate 250`). Output columns were assigned to DeepECG labels by a one-to-one assignment that maximizes AUROC on a calibration sample of up to 100,000 recordings per site. That sample is excluded from the comparison. `fm_name_mapping.py` repeats the comparison with the released label names. ECGFounder was trained in part on HEEDB.
- **ECG-FM segments.** The two 5 s segments of each recording are combined with the mean or maximum prescribed for each output, following ECG-FM's released output order. The 2026-12-07 version used a provisional order and applied the wrong rule to two outputs used here, 1st degree AV block and ventricular paced.

---

## Requirements

Python 3.10. Statistical analyses: `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `joblib`, `openpyxl`. Foundation-model inference also needs PyTorch with CUDA, [fairseq-signals](https://github.com/Jwoo5/fairseq-signals) (ECG-FM) and `omegaconf`. `foundation_models/vendor/net1d.py` is the ECGFounder architecture, vendored from [PKUDigitalHealth/ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) (MIT License).

## Related repositories

- [HeartWise-AI/DeepECG_Docker](https://github.com/HeartWise-AI/DeepECG_Docker): models and inference pipeline
- [nicolasdostie/DeepECG_Validation_HEEDB](https://github.com/nicolasdostie/DeepECG_Validation_HEEDB): data exploration and pilot runs

## Citation

Please cite the DeepECG development study:

> Nolin-Lapalme A, Sowa A, Delfrate J, et al. Foundation models for electrocardiogram interpretation: clinical implications. *Eur Heart J.* 2026;47(18):2174-2186. https://doi.org/10.1093/eurheartj/ehaf1119

A citation for this evaluation will be added when available.

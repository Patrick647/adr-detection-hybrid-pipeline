# Hybrid Rule–LLM Pipeline for ADR Detection from Clinical Instant Messaging

Experimental data and evaluation code for the paper:

> **A Hybrid Rule–Large Language Model Pipeline for Automated Adverse Drug Reaction Detection and Structured Reporting from Clinical Instant Messaging**
>
> Dongxu Wang†, Zihong Lu†, Wenbo Yuan, Gong Yuan, Di Yin, Ying Yao\*, Sunmin Jiang\*
>
> Submitted to *Drug Safety*

## Repository Structure

```
├── data/
│   ├── test_dataset_v2.json              # Simulated clinical IM dataset (450 messages)
│   ├── test_dataset.json                 # Original dataset (v1)
│   ├── gold_standard_majority.json       # Majority-vote gold standard labels
│   └── annotations/                      # Independent pharmacist annotations
│       ├── annotation_药师A.xlsx
│       ├── annotation_药师B.xlsx
│       ├── annotation_药师C.xlsx
│       ├── annotation_药师D.xlsx
│       └── annotation_药师E.xlsx
├── results/
│   ├── results_combined.json             # Rules-only pipeline results
│   ├── results_llm.json                  # LLM-only pipeline results
│   ├── results_hybrid_v2.json            # Hybrid v2 pipeline results (primary)
│   ├── results_bert_baseline.json        # BERT 5-fold CV baseline
│   ├── results_multi_model.json          # Multi-model comparison (4 cloud LLMs)
│   ├── results_component_ablation.json   # Component ablation study
│   ├── results_prompt_ablation.json      # Prompt strategy ablation
│   ├── results_error_taxonomy.json       # Error taxonomy analysis
│   ├── results_stability_hybrid_v2.json  # Temperature stability (4 temps × 10–30 runs)
│   ├── results_iaa.json                  # Inter-annotator agreement (Fleiss' κ)
│   └── ...                               # Per-model and per-config detail files
├── scripts/
│   ├── evaluate.py                       # Main evaluation pipeline
│   ├── generate_figures.py               # Figure generation (PDF + PNG)
│   ├── error_taxonomy.py                 # Error categorization analysis
│   ├── iaa_calculator.py                 # Inter-annotator agreement computation
│   ├── finetune_baseline.py              # BERT fine-tuning baseline
│   ├── chps_evaluation.py                # CHPS report evaluation
│   └── ...                               # Data preparation utilities
├── figures/                              # Generated figures (PDF vector + PNG)
└── config/
    ├── models_config.json                # Local model configurations
    └── models_config_cloud_only.json     # Cloud API model configurations
```

## Dataset

The dataset (`data/test_dataset_v2.json`) contains 450 simulated clinical instant messaging records in Chinese, stratified by difficulty:

| Difficulty | Count | Description |
|:-----------|------:|:------------|
| Easy       |   110 | Clear drug–symptom co-occurrence |
| Medium     |   165 | Partial matches, abbreviations |
| Hard       |   175 | Colloquial language, implicit causality |

Each message was independently annotated by five licensed pharmacists. The gold standard was established by majority vote (≥3/5 agreement).

### Data Schema

Each record in `test_dataset_v2.json` contains the following fields:

| Field | Type | Description |
|:------|:-----|:------------|
| `id` | string | Unique message identifier (e.g., "P001" for positive, "N001" for negative) |
| `text` | string | Simulated clinical IM message in Chinese |
| `is_adr` | boolean | Whether the message describes an ADR event |
| `drug_name` | string | Suspected drug name (empty if not applicable) |
| `symptoms` | string | Reported symptoms (empty if not applicable) |
| `patient_id` | string | Patient identifier mentioned in the message |
| `difficulty` | string | Annotation difficulty: "easy", "medium", or "hard" |
| `category` | string | Clinical scenario category |
| `source` | string | Data origin (all "simulated") |

### Examples

**Easy — ADR positive** (clear drug–symptom co-occurrence):
```json
{
  "id": "P001",
  "text": "P2024001 头孢曲松钠后出现皮疹",
  "is_adr": true,
  "drug_name": "头孢曲松钠",
  "symptoms": "皮疹",
  "patient_id": "P2024001",
  "difficulty": "easy",
  "category": "标准ADR报告"
}
```
> Translation: "P2024001 developed a rash after ceftriaxone sodium"

**Hard — ADR positive** (vague description, no specific drug or symptom):
```json
{
  "id": "P101",
  "text": "那个患者自己说吃药后不舒服 具体什么药不记得了",
  "is_adr": true,
  "drug_name": "",
  "symptoms": "",
  "patient_id": "",
  "difficulty": "hard",
  "category": "模糊描述—无具体药名症状"
}
```
> Translation: "That patient said they felt unwell after taking medication, can't remember which drug exactly"

**Medium — Negative** (drug name present but no ADR):
```json
{
  "id": "N041",
  "text": "P2027930的头孢曲松钠医嘱已经开了",
  "is_adr": false,
  "drug_name": "",
  "symptoms": "",
  "patient_id": "P2027930",
  "difficulty": "medium",
  "category": "医嘱通知—含药名非ADR"
}
```
> Translation: "The ceftriaxone sodium order for P2027930 has been placed"

## Key Results

| Pipeline | Precision | Recall | F1 |
|:---------|----------:|-------:|---:|
| Rules-only | 0.988 | 0.397 | 0.567 |
| LLM-only (Qwen2.5-7B) | 0.944 | 0.828 | 0.882 |
| **Hybrid v2** | **0.994** | **0.833** | **0.906** |
| BERT baseline (5-fold CV) | 0.958 | 0.971 | 0.965 |

## Requirements

- Python 3.10+
- PyTorch (with MPS/CUDA support for BERT baseline)
- matplotlib, numpy, scipy
- transformers (for BERT baseline)
- openpyxl (for annotation files)

## License

This repository is provided for academic peer review purposes. Please contact the corresponding authors for usage beyond review.

## Contact

- Ying Yao (Corresponding author) — Wuxi Maternity and Child Health Care Hospital
- Sunmin Jiang (Corresponding author) — Wuxi Maternity and Child Health Care Hospital

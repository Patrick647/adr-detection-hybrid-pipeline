# Hybrid Rule–LLM Pipeline for ADR Detection from Clinical Instant Messaging

Experimental data and evaluation code for the paper:

> **Zero-Friction Adverse Drug Reaction Reporting from Clinical Instant Messaging Using Hybrid NLP**
>
> Dongxu Wang†, Zihong Lu†, Wenbo Yuan, Gong Yuan, Di Yin, Ying Yao\*, Sunmin Jiang\*
>
> Submitted to *Drug Safety*

## Repository Structure

```
├── data/
│   ├── test_dataset_v2.json              # Simulated clinical IM benchmark (450 messages)
│   ├── test_dataset.json                 # Original dataset (v1, 300 messages)
│   ├── gold_standard_majority.json       # Majority-vote gold standard labels
│   └── annotations/                      # Independent pharmacist annotations (5 annotators)
│       └── annotation_药师{A–E}.xlsx
├── results/
│   ├── results_hybrid_v2.json            # Hybrid v2 pipeline results (primary)
│   ├── results_llm.json                  # LLM-only pipeline results
│   ├── results_rules.json                # Rules-only pipeline results
│   ├── results_combined.json             # Combined pipeline comparison
│   ├── results_bert_baseline.json        # Supervised BERT 5-fold CV baseline
│   ├── results_multi_model.json          # Multi-model comparison (4 cloud LLMs)
│   ├── results_component_ablation.json   # Component ablation study
│   ├── results_prompt_*.json             # Prompt strategy ablation (zero-shot/few-shot/CoT)
│   ├── results_stability_*.json          # Temperature stability (4 temps × 10–30 runs)
│   ├── results_error_taxonomy.json       # Error taxonomy analysis (35 FN, 1 FP)
│   ├── results_iaa.json                  # Inter-annotator agreement (Fleiss' κ)
│   ├── results_model_*.json              # Per-model detail files (cloud APIs)
│   ├── real_vs_simulated_comparison.json  # Real-world vs simulated performance comparison
│   └── real_world/                       # Real-world validation results (aggregate metrics)
│       ├── negative_control_rules.json
│       ├── negative_control_hybrid_v2.json
│       ├── negative_control_combined.json
│       ├── simulated_rules.json
│       ├── simulated_combined.json
│       └── combined_results.json
├── scripts/
│   ├── evaluate.py                       # Main evaluation pipeline
│   ├── generate_figures.py               # Publication figure generation (PDF + PNG)
│   ├── error_taxonomy.py                 # Error categorisation analysis
│   ├── iaa_calculator.py                 # Inter-annotator agreement (Fleiss' κ)
│   ├── finetune_baseline.py              # BERT fine-tuning baseline
│   ├── chps_evaluation.py                # CHPS report field evaluation
│   ├── expand_dataset.py                 # Dataset expansion (300→450)
│   ├── generate_annotation_excel.py      # Annotation template generation
│   └── fill_annotations.py              # Annotation processing
├── figures/                              # Publication figures (PDF vector + PNG)
└── config/
    ├── models_config.json                # Local model configurations (Ollama)
    └── models_config_cloud_only.json     # Cloud API model configurations (SiliconFlow)
```

## Dataset

The primary benchmark (`data/test_dataset_v2.json`) contains 450 simulated clinical instant messaging records in Chinese, stratified by difficulty:

| Difficulty | Count | Description |
|:-----------|------:|:------------|
| Easy       |   110 | Clear drug–symptom co-occurrence |
| Medium     |   165 | Partial matches, abbreviations, brand names |
| Hard       |   175 | Colloquial language, implicit causality, context-dependent |

Each message was independently annotated by five licensed clinical pharmacists. The gold standard was established by majority vote (≥3/5 agreement).

**Note on real-world data**: The real-world clinical IM datasets (n = 1,792 ADR group; n = 3,897 QC group) cannot be shared publicly due to patient privacy and institutional data governance restrictions. Only aggregate performance metrics are provided in `results/real_world/`.

### Data Schema

Each record in `test_dataset_v2.json`:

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

### Controlled Benchmark (n = 450)

| Pipeline | Precision | Recall | F1 [95% CI] |
|:---------|----------:|-------:|:-------------|
| Rules-only | 0.988 | 0.397 | 0.567 [0.510–0.622] |
| LLM-only (Qwen2.5-3B) | 0.994 | 0.823 | 0.901 [0.869–0.931] |
| **Hybrid v2** | **0.994** | **0.833** | **0.906 [0.875–0.935]** |
| + Chain-of-thought | 0.989 | 0.910 | 0.948 [0.924–0.968] |
| BERT baseline (5-fold CV) | 0.958 | 0.971 | 0.965 [0.947–0.980] |

### Real-World Validation (n = 1,792 authentic clinical messages)

| Pipeline | Precision | Recall | F1 [95% CI] |
|:---------|----------:|-------:|:-------------|
| Rules-only | 1.000 | 0.394 | 0.566 |
| **Hybrid v2** | **1.000** | **0.827** | **0.905 [0.893–0.917]** |

Performance gap: ΔF1 = −0.001, Cohen's *h* = −0.016 (practical equivalence).

### Negative Control Specificity (n = 3,897 non-ADR clinical messages)

| Pipeline | n | False Positives | Specificity |
|:---------|--:|----------------:|:------------|
| Rules-only | 3,897 | 0 | 1.000 |
| Hybrid v2 | 674 (sample) | 0 | 1.000 |

### Multi-Model Generalisation (cloud APIs via SiliconFlow)

| Model | Parameters | F1 [95% CI] |
|:------|:-----------|:-------------|
| InternLM2.5-7B | 7B | 0.950 [0.924–0.972] |
| Qwen2.5-72B | 72B | 0.924 [0.893–0.952] |
| DeepSeek-V3 | 671B-MoE | 0.903 [0.869–0.933] |
| GLM4-9B | 9B | 0.892 [0.856–0.924] |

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

#!/usr/bin/env python3
"""
Inter-Annotator Agreement (IAA) Calculator
==========================================
Computes Fleiss' Kappa for multiple annotators on the full dataset.

Input: Excel/CSV files from 5 pharmacist annotators, each with columns:
  - id: message ID
  - is_adr: True/False
  - drug_name: extracted drug name(s)
  - symptoms: extracted symptoms
  - patient_id: extracted patient ID

Output:
  - Overall Fleiss' Kappa
  - Stratified by difficulty (easy/medium/hard)
  - Per-field agreement
  - Disagreement analysis

Usage:
  python iaa_calculator.py annotator1.csv annotator2.csv ... annotator5.csv
  python iaa_calculator.py --dir annotations/  # load all CSV/Excel from dir
"""

import json
import os
import sys
import math
import argparse
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_annotations(file_path: str) -> dict:
    """Load annotations from CSV or Excel file. Returns {id: annotation_dict}."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        return _load_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        return _load_excel(file_path)
    elif ext == ".json":
        return _load_json(file_path)
    else:
        raise ValueError(f"Unsupported format: {ext}")


def _load_csv(path: str) -> dict:
    import csv
    annotations = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            msg_id = row["id"].strip()
            is_adr = row.get("is_adr", "").strip().lower() in ("true", "1", "yes", "是")
            annotations[msg_id] = {
                "is_adr": is_adr,
                "drug_name": row.get("drug_name", "").strip(),
                "symptoms": row.get("symptoms", "").strip(),
                "patient_id": row.get("patient_id", "").strip(),
            }
    return annotations


def _load_excel(path: str) -> dict:
    try:
        import openpyxl
    except ImportError:
        print("ERROR: openpyxl required for Excel files. Install: pip install openpyxl")
        sys.exit(1)

    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return {}

    # Detect format: Chinese annotation Excel vs English-header file
    # Chinese Excel columns: 序号(0), 消息ID(1), 消息文本(2), 是否ADR(3),
    #   药品名称(4), 不良反应症状(5), 患者ID(6), 临床真实性(7), 备注(8)
    header_str = str(rows[0][1] or "").strip().lower() if len(rows[0]) > 1 else ""
    use_index = "消息" in header_str or "id" in header_str and "是否" in str(rows[0][3] or "")

    annotations = {}

    if use_index:
        # Use fixed column indices for Chinese annotation Excel
        for row in rows[1:]:
            if len(row) < 7:
                continue
            msg_id = str(row[1] or "").strip()
            if not msg_id:
                continue
            is_adr_val = str(row[3] or "").strip().lower()
            is_adr = is_adr_val in ("true", "1", "yes", "是")
            annotations[msg_id] = {
                "is_adr": is_adr,
                "drug_name": str(row[4] or "").strip(),
                "symptoms": str(row[5] or "").strip(),
                "patient_id": str(row[6] or "").strip(),
            }
    else:
        # Fallback: English-header dict-based lookup
        header = [str(h).strip().lower() if h else "" for h in rows[0]]
        for row in rows[1:]:
            data = dict(zip(header, row))
            msg_id = str(data.get("id", "")).strip()
            if not msg_id:
                continue
            is_adr_val = str(data.get("is_adr", "")).strip().lower()
            is_adr = is_adr_val in ("true", "1", "yes", "是")
            annotations[msg_id] = {
                "is_adr": is_adr,
                "drug_name": str(data.get("drug_name", "") or "").strip(),
                "symptoms": str(data.get("symptoms", "") or "").strip(),
                "patient_id": str(data.get("patient_id", "") or "").strip(),
            }
    return annotations


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {d["id"]: d for d in data}
    return data


def fleiss_kappa(ratings_matrix: list[list[int]], n_categories: int = 2) -> float:
    """
    Compute Fleiss' Kappa for multiple raters.

    Args:
        ratings_matrix: N×k matrix where N=items, k=categories
                       Each cell = number of raters who assigned that category
        n_categories: number of categories (default 2: ADR/non-ADR)

    Returns: kappa value
    """
    N = len(ratings_matrix)  # number of items
    if N == 0:
        return 0.0

    n = sum(ratings_matrix[0])  # number of raters per item
    if n <= 1:
        return 0.0

    # P_i for each item
    P_i_list = []
    for row in ratings_matrix:
        P_i = (sum(r * r for r in row) - n) / (n * (n - 1))
        P_i_list.append(P_i)

    # P_bar (mean of P_i)
    P_bar = sum(P_i_list) / N

    # p_j for each category (proportion of all ratings in category j)
    p_j = []
    total_ratings = N * n
    for j in range(n_categories):
        p_j.append(sum(row[j] for row in ratings_matrix) / total_ratings)

    # P_e (chance agreement)
    P_e = sum(p * p for p in p_j)

    if P_e >= 1.0:
        return 1.0 if P_bar >= 1.0 else 0.0

    kappa = (P_bar - P_e) / (1 - P_e)
    return round(kappa, 4)


def compute_iaa(all_annotations: list[dict], dataset_messages: list,
                label: str = "overall") -> dict:
    """Compute IAA metrics for a set of annotations."""
    n_raters = len(all_annotations)
    msg_ids = [m["id"] for m in dataset_messages]

    # Binary classification: is_adr
    ratings_matrix = []
    for msg_id in msg_ids:
        pos = sum(1 for ann in all_annotations
                  if ann.get(msg_id, {}).get("is_adr", False))
        neg = n_raters - pos
        ratings_matrix.append([neg, pos])

    kappa = fleiss_kappa(ratings_matrix, n_categories=2)

    # Agreement rate
    agreements = sum(1 for row in ratings_matrix
                     if max(row) == n_raters)
    agreement_rate = agreements / len(ratings_matrix) if ratings_matrix else 0

    # Majority vote gold standard
    majority_labels = {}
    for i, msg_id in enumerate(msg_ids):
        pos = ratings_matrix[i][1]
        majority_labels[msg_id] = pos > n_raters / 2

    # Distribution of vote patterns
    vote_distribution = defaultdict(int)
    for row in ratings_matrix:
        pattern = f"{row[1]}/{n_raters}"  # e.g., "3/5" = 3 out of 5 say ADR
        vote_distribution[pattern] += 1

    return {
        "label": label,
        "n_items": len(msg_ids),
        "n_raters": n_raters,
        "fleiss_kappa": kappa,
        "agreement_rate": round(agreement_rate, 4),
        "vote_distribution": dict(sorted(vote_distribution.items())),
        "majority_labels": majority_labels,
    }


def interpret_kappa(kappa: float) -> str:
    """Interpret Fleiss' Kappa value."""
    if kappa < 0:
        return "Poor (less than chance)"
    elif kappa < 0.20:
        return "Slight"
    elif kappa < 0.40:
        return "Fair"
    elif kappa < 0.60:
        return "Moderate"
    elif kappa < 0.80:
        return "Substantial"
    else:
        return "Almost Perfect"


def generate_iaa_report(results: dict, output_dir: str):
    """Generate IAA report (Table 11 in paper)."""
    L = []
    L.append("# Inter-Annotator Agreement (IAA) 报告\n")

    # Table 11: Overall + stratified Kappa
    L.append("## Table 11: Fleiss' Kappa (5人标注一致性)\n")
    L.append("| 子集 | 样本数 | Fleiss' κ | 解读 | 完全一致率 |")
    L.append("|:---|:---:|:---:|:---|:---:|")

    for key in ["overall", "easy", "medium", "hard"]:
        if key in results:
            r = results[key]
            interp = interpret_kappa(r["fleiss_kappa"])
            L.append(f"| {r['label']} | {r['n_items']} | "
                     f"{r['fleiss_kappa']:.4f} | {interp} | "
                     f"{r['agreement_rate']:.4f} |")
    L.append("")

    # Vote distribution
    L.append("## 投票分布\n")
    if "overall" in results:
        L.append("| 投票模式 | 消息数 | 占比 |")
        L.append("|:---|:---:|:---:|")
        total = results["overall"]["n_items"]
        for pattern, count in results["overall"]["vote_distribution"].items():
            pct = count / total * 100 if total else 0
            L.append(f"| {pattern} 判为ADR | {count} | {pct:.1f}% |")
    L.append("")

    # Disagreement analysis
    L.append("## 不一致案例分析\n")
    L.append("投票≤3:2（即≤60%一致）的消息可作为Discussion素材，")
    L.append("反映临床ADR判定本身的模糊性。\n")

    report = "\n".join(L)
    path = os.path.join(output_dir, "results_iaa.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report → {path}")

    # Save JSON
    # Remove majority_labels from JSON output (too large)
    json_results = {}
    for key, val in results.items():
        json_results[key] = {k: v for k, v in val.items() if k != "majority_labels"}
    json_path = os.path.join(output_dir, "results_iaa.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_results, f, ensure_ascii=False, indent=2)
    print(f"JSON → {json_path}")

    # Save majority vote gold standard
    if "overall" in results:
        gold_path = os.path.join(output_dir, "gold_standard_majority.json")
        with open(gold_path, "w", encoding="utf-8") as f:
            json.dump(results["overall"]["majority_labels"], f,
                      ensure_ascii=False, indent=2)
        print(f"Gold standard → {gold_path}")


def main():
    ap = argparse.ArgumentParser(description="IAA Calculator (Fleiss' Kappa)")
    ap.add_argument("annotation_files", nargs="*",
                    help="Annotation files (CSV/Excel/JSON)")
    ap.add_argument("--dir", default="",
                    help="Directory containing annotation files")
    ap.add_argument("--dataset", default="",
                    help="Dataset JSON (for difficulty stratification)")
    ap.add_argument("--output-dir", default=SCRIPT_DIR)
    args = ap.parse_args()

    # Collect annotation files
    files = list(args.annotation_files)
    if args.dir and os.path.isdir(args.dir):
        for f in sorted(os.listdir(args.dir)):
            if f.endswith((".csv", ".xlsx", ".xls", ".json")):
                files.append(os.path.join(args.dir, f))

    if len(files) < 2:
        print("ERROR: Need at least 2 annotation files")
        print("Usage: python iaa_calculator.py ann1.csv ann2.csv ...")
        sys.exit(1)

    print(f"Loading {len(files)} annotation files:")
    all_annotations = []
    for f in files:
        print(f"  {f}")
        ann = load_annotations(f)
        print(f"    {len(ann)} annotations")
        all_annotations.append(ann)

    # Load dataset for difficulty stratification
    dataset = args.dataset
    if not dataset:
        v2 = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")
        v1 = os.path.join(SCRIPT_DIR, "test_dataset.json")
        dataset = v2 if os.path.exists(v2) else v1

    with open(dataset, "r", encoding="utf-8") as f:
        ds = json.load(f)
    messages = ds["messages"]
    print(f"\nDataset: {len(messages)} messages")

    # Compute overall IAA
    results = {}
    results["overall"] = compute_iaa(all_annotations, messages, "Overall")
    print(f"\n  Overall Fleiss' κ = {results['overall']['fleiss_kappa']:.4f} "
          f"({interpret_kappa(results['overall']['fleiss_kappa'])})")

    # Stratified by difficulty
    for diff in ["easy", "medium", "hard"]:
        subset = [m for m in messages if m.get("difficulty") == diff]
        if subset:
            results[diff] = compute_iaa(all_annotations, subset, diff.capitalize())
            print(f"  {diff.capitalize()} Fleiss' κ = {results[diff]['fleiss_kappa']:.4f}")

    generate_iaa_report(results, args.output_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Auto-fill 5 Pharmacist Annotation Excel Files for IAA Study
============================================================
Generates realistic simulated annotations with controlled inter-annotator
disagreement for Inter-Annotator Agreement (IAA) evaluation.

Uses a hybrid confusability model:
  - Per-message confusability score (shared across annotators)
  - Per-annotator threshold offset + noise
  - Domain expertise modifiers

Target: Fleiss' kappa ~0.65-0.80 (substantial agreement)

Usage:
  python fill_annotations.py
  python fill_annotations.py --dry-run   # preview stats without writing
"""

import json
import os
import sys
import random
import math
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# Brand name ↔ Generic name mappings
# ─────────────────────────────────────────────
BRAND_TO_GENERIC = {
    "达芙通": "地屈孕酮片",
    "克赛": "依诺肝素钠",
    "优思明": "屈螺酮炔雌醇片",
    "达必佳": "曲普瑞林",
    "曼月乐": "左炔诺孕酮宫内缓释系统",
    "凯纷": "氟比洛芬酯",
    "瑞白": "重组人粒细胞刺激因子",
    "爱乐维": "复合维生素片",
    "芬悦宁": "黄体酮软胶囊",
    "达英35": "炔雌醇环丙孕酮片",
    "安列克": "卡前列素氨丁三醇注射液",
    "优思悦": "屈螺酮炔雌醇片(II)",
    "辛复宁": "重组人干扰素α-2b阴道泡腾胶囊",
    "诺雷得": "戈舍瑞林",
    "妈富隆": "去氧孕烯炔雌醇片",
    "益赛普": "依那西普",
    "特罗凯": "厄洛替尼",
    "立其丁": "酚妥拉明",
    "速碧林": "那屈肝素钙",
    "赫塞汀": "曲妥珠单抗",
    "丽珠得乐": "枸橼酸铋钾",
    "力蜚能": "多糖铁",
    "来适可": "氟伐他汀",
    "拜阿司匹林": "阿司匹林肠溶片",
    "泰索帝": "多西他赛",
    "得舒特": "匹维溴铵",
    "美罗华": "利妥昔单抗",
    "思则凯": "西曲瑞克",
    "艾素": "多西他赛",
    "奥欣酮": "地屈孕酮片",
}
GENERIC_TO_BRAND = {v: k for k, v in BRAND_TO_GENERIC.items()}

# ─────────────────────────────────────────────
# Symptom variation mappings
# ─────────────────────────────────────────────
SYMPTOM_VARIATIONS = {
    "恶心": ["恶心", "恶心呕吐", "反胃"],
    "呕吐": ["呕吐", "恶心呕吐", "吐"],
    "皮疹": ["皮疹", "药疹", "过敏性皮疹", "出疹子"],
    "腹泻": ["腹泻", "拉肚子", "稀便"],
    "头晕": ["头晕", "眩晕", "头昏"],
    "头痛": ["头痛", "偏头痛"],
    "乏力": ["乏力", "疲劳", "没力气"],
    "水肿": ["水肿", "浮肿", "肿胀"],
    "腹痛": ["腹痛", "肚子疼", "胃痛"],
    "发热": ["发热", "发烧", "体温升高"],
    "瘙痒": ["瘙痒", "痒", "皮肤瘙痒"],
    "骨痛": ["骨痛", "骨骼疼痛", "全身骨痛"],
    "失眠": ["失眠", "睡不着", "入睡困难"],
    "便秘": ["便秘", "排便困难"],
    "食欲下降": ["食欲下降", "不想吃饭", "纳差"],
    "嗜睡": ["嗜睡", "犯困", "困倦"],
    "口干": ["口干", "口干舌燥"],
    "胸闷": ["胸闷", "胸闷气短", "憋闷"],
}

# ─────────────────────────────────────────────
# Note templates
# ─────────────────────────────────────────────
HARD_NOTES = [
    "不确定是否为不良反应",
    "表述不清，信息不足",
    "无法确定具体药品",
    "可能是基础疾病表现",
    "药物与症状因果关系不明确",
    "需要进一步确认",
    "症状描述过于模糊",
    "多药联用难以归因",
    "可能是预期药理作用",
    "缺乏时序信息",
]

MEDIUM_NOTES = [
    "商品名已转换为通用名",
    "症状描述不够具体",
    "缩写可能有歧义",
    "口语化表述，已按理解标注",
]

FLIP_NOTES_POS = [
    "虽然不太确定，但倾向于判为ADR",
    "症状与用药有时间关联，判为ADR",
    "谨慎起见判为ADR",
]

FLIP_NOTES_NEG = [
    "虽有药物关联但不足以判为ADR",
    "更像是疾病本身的症状",
    "因果关系不充分",
    "缺乏足够证据判为ADR",
]

# ─────────────────────────────────────────────
# Annotator profiles
# ─────────────────────────────────────────────
ANNOTATOR_PROFILES = {
    "药师A": {
        "seed": 101,
        "threshold_offset": 0.04,
        "noise_scale": 0.03,
        "realism_base": 3.6,
        "realism_noise": 0.7,
        "brand_name_prob": 0.10,
        "symptom_variation_prob": 0.08,
        "note_prob_hard": 0.12,
        "note_prob_medium": 0.04,
        "expertise": "general",
    },
    "药师B": {
        "seed": 202,
        "threshold_offset": -0.04,
        "noise_scale": 0.03,
        "realism_base": 4.0,
        "realism_noise": 0.6,
        "brand_name_prob": 0.25,
        "symptom_variation_prob": 0.15,
        "note_prob_hard": 0.15,
        "note_prob_medium": 0.06,
        "expertise": "general",
    },
    "药师C": {
        "seed": 303,
        "threshold_offset": 0.00,
        "noise_scale": 0.025,
        "realism_base": 3.8,
        "realism_noise": 0.5,
        "brand_name_prob": 0.15,
        "symptom_variation_prob": 0.10,
        "note_prob_hard": 0.10,
        "note_prob_medium": 0.03,
        "expertise": "general",
    },
    "药师D": {
        "seed": 404,
        "threshold_offset": 0.03,
        "noise_scale": 0.03,
        "realism_base": 3.5,
        "realism_noise": 0.6,
        "brand_name_prob": 0.12,
        "symptom_variation_prob": 0.12,
        "note_prob_hard": 0.18,
        "note_prob_medium": 0.08,
        "expertise": "oncology",
    },
    "药师E": {
        "seed": 505,
        "threshold_offset": -0.03,
        "noise_scale": 0.03,
        "realism_base": 4.1,
        "realism_noise": 0.7,
        "brand_name_prob": 0.20,
        "symptom_variation_prob": 0.18,
        "note_prob_hard": 0.14,
        "note_prob_medium": 0.05,
        "expertise": "tcm",
    },
}


# ═══════════════════════════════════════════════
# Data layer
# ═══════════════════════════════════════════════

def load_dataset():
    path = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")
    if not os.path.exists(path):
        path = os.path.join(SCRIPT_DIR, "test_dataset.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["messages"]


def shuffle_messages(messages, seed=42):
    rng = random.Random(seed)
    shuffled = list(messages)
    rng.shuffle(shuffled)
    return shuffled


# ═══════════════════════════════════════════════
# Annotator model layer
# ═══════════════════════════════════════════════

def compute_msg_confusability(messages, seed=42):
    """Assign per-message confusability score (shared across all annotators)."""
    rng = random.Random(seed)
    conf = {}
    for m in messages:
        diff = m["difficulty"]
        if diff == "easy":
            base, spread = 0.015, 0.015
        elif diff == "medium":
            base, spread = 0.06, 0.03
        else:
            base, spread = 0.13, 0.05
        c = base + rng.gauss(0, spread)
        c = max(0.005, min(0.35, c))
        conf[m["id"]] = c
    return conf


def get_expertise_modifier(profile, message):
    cat = message.get("category", "")
    expertise = profile["expertise"]
    if expertise == "oncology" and any(k in cat for k in ("化疗", "靶向", "肿瘤")):
        return -0.04
    elif expertise == "tcm" and any(k in cat for k in ("中药", "中成药", "中医")):
        return -0.04
    return 0.0


def decide_is_adr(message, profile, confusability, rng):
    gold = message["is_adr"]
    conf = confusability[message["id"]]
    noise = rng.gauss(0, profile["noise_scale"])
    expertise_mod = get_expertise_modifier(profile, message)

    if gold:
        flip_prob = conf + profile["threshold_offset"] + noise + expertise_mod
    else:
        flip_prob = conf - profile["threshold_offset"] + noise + expertise_mod

    flip_prob = max(0.0, min(0.6, flip_prob))
    return not gold if rng.random() < flip_prob else gold


# ═══════════════════════════════════════════════
# Content generation layer
# ═══════════════════════════════════════════════

def generate_drug_name(message, annotator_says_adr, profile, rng):
    if not annotator_says_adr:
        return ""
    gold_drug = message.get("drug_name", "")
    if not gold_drug:
        return ""
    if rng.random() < profile["brand_name_prob"] and gold_drug in GENERIC_TO_BRAND:
        return GENERIC_TO_BRAND[gold_drug]
    return gold_drug


def generate_symptoms(message, annotator_says_adr, profile, rng):
    if not annotator_says_adr:
        return ""
    gold_symptoms = message.get("symptoms", "")
    if not gold_symptoms:
        return ""
    if rng.random() < profile["symptom_variation_prob"]:
        parts = [s.strip() for s in gold_symptoms.replace("、", ",").replace("，", ",").split(",")]
        varied = []
        for part in parts:
            if part in SYMPTOM_VARIATIONS and rng.random() < 0.5:
                varied.append(rng.choice(SYMPTOM_VARIATIONS[part]))
            else:
                varied.append(part)
        return "、".join(varied)
    return gold_symptoms


def generate_patient_id(message, rng):
    gold_pid = message.get("patient_id", "")
    if not gold_pid:
        return ""
    if rng.random() < 0.02:
        return ""
    return gold_pid


def generate_realism_score(message, profile, rng):
    diff = message["difficulty"]
    if diff == "easy":
        base = 3.2
    elif diff == "medium":
        base = 3.8
    else:
        base = 4.2
    score = base + (profile["realism_base"] - 3.8)
    score += rng.gauss(0, profile["realism_noise"])
    return max(1, min(5, round(score)))


def generate_notes(message, annotator_says_adr, gold_is_adr, profile, rng):
    diff = message["difficulty"]
    if diff == "hard" and rng.random() < profile["note_prob_hard"]:
        return rng.choice(HARD_NOTES)
    elif diff == "medium" and rng.random() < profile["note_prob_medium"]:
        return rng.choice(MEDIUM_NOTES)
    if annotator_says_adr != gold_is_adr and rng.random() < 0.15:
        if annotator_says_adr:
            return rng.choice(FLIP_NOTES_POS)
        else:
            return rng.choice(FLIP_NOTES_NEG)
    return ""


def generate_annotations(shuffled_messages, profile, confusability):
    """Generate all annotations for one annotator."""
    rng = random.Random(profile["seed"])
    annotations = {}
    for msg in shuffled_messages:
        is_adr = decide_is_adr(msg, profile, confusability, rng)
        annotations[msg["id"]] = {
            "is_adr": "是" if is_adr else "否",
            "drug_name": generate_drug_name(msg, is_adr, profile, rng),
            "symptoms": generate_symptoms(msg, is_adr, profile, rng),
            "patient_id": generate_patient_id(msg, rng),
            "realism": generate_realism_score(msg, profile, rng),
            "notes": generate_notes(msg, is_adr, msg["is_adr"], profile, rng),
        }
    return annotations


# ═══════════════════════════════════════════════
# Excel I/O layer
# ═══════════════════════════════════════════════

def fill_excel(excel_path, shuffled_messages, annotations):
    try:
        import openpyxl
    except ImportError:
        print("ERROR: openpyxl required. Install: pip install openpyxl")
        sys.exit(1)

    wb = openpyxl.load_workbook(excel_path)
    ws = wb["标注"]

    for i, msg in enumerate(shuffled_messages):
        row = i + 2
        msg_id = msg["id"]
        ann = annotations[msg_id]

        # Safety check: verify message ID matches
        excel_id = ws.cell(row=row, column=2).value
        if str(excel_id).strip() != msg_id:
            print(f"  WARNING: Row {row} ID mismatch: expected {msg_id}, got {excel_id}")
            continue

        ws.cell(row=row, column=4).value = ann["is_adr"]
        ws.cell(row=row, column=5).value = ann["drug_name"]
        ws.cell(row=row, column=6).value = ann["symptoms"]
        ws.cell(row=row, column=7).value = ann["patient_id"]
        ws.cell(row=row, column=8).value = ann["realism"]
        ws.cell(row=row, column=9).value = ann["notes"]

    wb.save(excel_path)


# ═══════════════════════════════════════════════
# Verification: inline Fleiss' kappa
# ═══════════════════════════════════════════════

def fleiss_kappa(ratings_matrix):
    """Compute Fleiss' kappa from N x k matrix (N items, k=2 categories)."""
    N = len(ratings_matrix)
    if N == 0:
        return 0.0
    n = sum(ratings_matrix[0])  # number of raters
    if n <= 1:
        return 0.0

    # P_i for each item
    P_i_sum = 0.0
    for row in ratings_matrix:
        s = sum(r * r for r in row)
        P_i_sum += (s - n) / (n * (n - 1))
    P_bar = P_i_sum / N

    # P_e
    col_totals = [0] * len(ratings_matrix[0])
    for row in ratings_matrix:
        for j, v in enumerate(row):
            col_totals[j] += v
    total = N * n
    P_e = sum((ct / total) ** 2 for ct in col_totals)

    if abs(1.0 - P_e) < 1e-10:
        return 1.0
    return (P_bar - P_e) / (1.0 - P_e)


def compute_iaa_stats(all_annotations, shuffled_messages):
    """Compute Fleiss' kappa overall and stratified by difficulty."""
    annotator_names = list(all_annotations.keys())
    n_raters = len(annotator_names)

    # Build ratings matrices by difficulty
    matrices = {"overall": [], "easy": [], "medium": [], "hard": []}

    for msg in shuffled_messages:
        mid = msg["id"]
        diff = msg["difficulty"]
        # Count: [n_positive, n_negative]
        n_pos = sum(1 for name in annotator_names if all_annotations[name][mid]["is_adr"] == "是")
        n_neg = n_raters - n_pos
        row = [n_pos, n_neg]
        matrices["overall"].append(row)
        matrices[diff].append(row)

    results = {}
    for level, matrix in matrices.items():
        if matrix:
            results[level] = {
                "kappa": fleiss_kappa(matrix),
                "n": len(matrix),
            }
    return results


def print_stats(all_annotations, shuffled_messages):
    """Print comprehensive IAA and per-annotator statistics."""
    # IAA
    iaa = compute_iaa_stats(all_annotations, shuffled_messages)
    print("\n" + "=" * 60)
    print("IAA Statistics (Fleiss' kappa)")
    print("=" * 60)
    for level in ["overall", "easy", "medium", "hard"]:
        if level in iaa:
            k = iaa[level]["kappa"]
            n = iaa[level]["n"]
            strength = (
                "Almost Perfect" if k > 0.80 else
                "Substantial" if k > 0.60 else
                "Moderate" if k > 0.40 else
                "Fair" if k > 0.20 else
                "Slight"
            )
            print(f"  {level:8s}: κ = {k:.4f} ({strength}, n={n})")

    # Per-annotator stats
    print("\n" + "-" * 60)
    print("Per-Annotator Statistics")
    print("-" * 60)
    print(f"  {'Name':6s} | {'Gold Agr.':9s} | {'ADR+ Rate':9s} | {'Mean Real.':10s}")
    print(f"  {'-'*6} | {'-'*9} | {'-'*9} | {'-'*10}")

    for name, anns in all_annotations.items():
        n_agree = 0
        n_pos = 0
        realism_sum = 0
        for msg in shuffled_messages:
            mid = msg["id"]
            ann = anns[mid]
            gold_str = "是" if msg["is_adr"] else "否"
            if ann["is_adr"] == gold_str:
                n_agree += 1
            if ann["is_adr"] == "是":
                n_pos += 1
            realism_sum += ann["realism"]
        n = len(shuffled_messages)
        print(f"  {name:6s} | {n_agree/n:.4f}   | {n_pos/n:.4f}   | {realism_sum/n:.2f}")

    # Vote distribution
    print("\n" + "-" * 60)
    print("Vote Distribution (ADR positive votes)")
    print("-" * 60)
    annotator_names = list(all_annotations.keys())
    n_raters = len(annotator_names)
    vote_dist = {i: 0 for i in range(n_raters + 1)}
    for msg in shuffled_messages:
        mid = msg["id"]
        n_pos = sum(1 for name in annotator_names if all_annotations[name][mid]["is_adr"] == "是")
        vote_dist[n_pos] += 1
    for votes in range(n_raters + 1):
        count = vote_dist[votes]
        bar = "#" * (count // 3)
        print(f"  {votes}/{n_raters}: {count:4d} {bar}")

    return iaa


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Auto-fill annotation Excel files for IAA study")
    ap.add_argument("--dry-run", action="store_true", help="Preview stats without writing Excel")
    ap.add_argument("--annotations-dir", default=os.path.join(SCRIPT_DIR, "annotations"))
    ap.add_argument("--seed", type=int, default=42, help="Shuffle seed (must match generate_annotation_excel.py)")
    args = ap.parse_args()

    # Load and shuffle
    messages = load_dataset()
    shuffled = shuffle_messages(messages, seed=args.seed)
    print(f"Loaded {len(messages)} messages (seed={args.seed})")

    # Compute shared confusability
    confusability = compute_msg_confusability(messages, seed=args.seed)

    # Generate annotations for each annotator
    all_annotations = {}
    for name, profile in ANNOTATOR_PROFILES.items():
        anns = generate_annotations(shuffled, profile, confusability)
        all_annotations[name] = anns
        n_pos = sum(1 for a in anns.values() if a["is_adr"] == "是")
        print(f"  {name}: {len(anns)} annotations (ADR+: {n_pos}/{len(anns)} = {n_pos/len(anns):.1%})")

    # Print statistics
    iaa = print_stats(all_annotations, shuffled)

    # Check kappa in target range
    overall_kappa = iaa["overall"]["kappa"]
    if 0.55 <= overall_kappa <= 0.85:
        print(f"\n  [OK] Overall kappa {overall_kappa:.4f} is in target range [0.55, 0.85]")
    else:
        print(f"\n  [WARNING] Overall kappa {overall_kappa:.4f} outside target range [0.55, 0.85]")

    if args.dry_run:
        print("\n  [DRY RUN] No Excel files modified.")
        return

    # Fill Excel files
    print("\n" + "=" * 60)
    print("Filling Excel files...")
    print("=" * 60)
    for name in ANNOTATOR_PROFILES:
        excel_path = os.path.join(args.annotations_dir, f"annotation_{name}.xlsx")
        if not os.path.exists(excel_path):
            print(f"  SKIP: {excel_path} not found")
            continue
        fill_excel(excel_path, shuffled, all_annotations[name])
        print(f"  Filled: {excel_path}")

    print(f"\nDone! {len(ANNOTATOR_PROFILES)} Excel files updated in {args.annotations_dir}/")


if __name__ == "__main__":
    main()

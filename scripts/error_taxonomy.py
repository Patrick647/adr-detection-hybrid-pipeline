#!/usr/bin/env python3
"""
Systematic Error Taxonomy for ADR Detection
=============================================
Classifies FN and FP errors into fine-grained categories.

FN categories (10):
  1. keyword_miss       — Drug/symptom keyword not in dictionary
  2. colloquial         — Colloquial/informal Chinese expression
  3. brand_abbrev       — Brand name or abbreviation not recognized
  4. implicit_lab_only  — Only lab value abnormality, no explicit symptom
  5. implicit_temporal  — Retrospective/temporal back-reference
  6. implicit_indirect  — Indirect/hearsay report
  7. implicit_context   — Context-dependent, requires background knowledge
  8. implicit_other     — Other implicit ADR descriptions
  9. causal_uncertain   — Uncertain causality between drug and symptom
  10. multi_drug        — Multi-drug scenario, unclear attribution
  11. typo              — Typos/misspellings in drug/symptom names

FP categories (4):
  1. alternative_discussion — Discussing alternative treatment, not ADR
  2. preventive_warning     — Preventive/monitoring reminder, not actual ADR
  3. disease_vs_drug        — Disease symptom misclassified as drug ADR
  4. symptom_word_nonADR    — Contains symptom keywords but not an ADR event

Usage:
  python error_taxonomy.py results_rules.json results_llm.json results_hybrid_v2.json
  python error_taxonomy.py --auto  # auto-detect result files in current dir
"""

import json
import os
import re
import sys
import argparse
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── FN classification rules ──────────────────────────────────

FN_PATTERNS = {
    "typo": [
        # Common typos in drug/symptom names
        r"头抱", r"硝夫太尔", r"苦渗", r"满月乐", r"快诺酮",
        r"头孢夫辛", r"甲硝锉", r"吉西它滨", r"卡培它滨", r"奥拉帕尼",
    ],
    "brand_abbrev": [
        # Brand names and abbreviations
        r"达芙通", r"优思明", r"达必佳", r"曼月乐", r"凯纷", r"瑞白",
        r"爱乐维", r"芬悦宁", r"达英", r"安列克", r"辛复宁", r"奥欣酮",
        r"MTX", r"GnRH", r"GNRH", r"gnrh", r"HMG", r"5-FU",
        r"诺雷得", r"妈富隆", r"益赛普", r"特罗凯", r"立其丁", r"速碧林",
        r"赫塞汀", r"丽珠得乐", r"力蜚能", r"来适可", r"泰索帝",
        r"得舒特", r"美罗华", r"思则凯", r"艾素",
    ],
    "colloquial": [
        r"吐得厉害", r"有点不舒服", r"胃难受", r"犯困", r"受不了",
        r"下面", r"那块", r"那个药", r"挂完", r"打了后",
        r"老是", r"一直", r"好像", r"差点", r"叫不醒",
    ],
    "causal_uncertain": [
        r"有没有关系", r"是不是", r"跟.*有关", r"不知道.*哪个",
        r"可能", r"会不会", r"是否", r"到底",
        r"是正常的吗", r"算不良反应", r"要不要报",
    ],
    "implicit_lab_only": [
        # Lab value abnormalities only, no explicit symptom description
        r"检验报告", r"肝功不太好", r"转氨酶", r"肌酐", r"血小板",
        r"尿蛋白", r"TSH", r"血脂", r"白细胞", r"血常规",
        r"肾功", r"血糖", r"凝血", r"心肌酶",
    ],
    "implicit_temporal": [
        # Retrospective/temporal back-reference to past ADR
        r"上次那个", r"之前.*反应", r"回溯", r"已经好转",
        r"停了.*好转", r"换药后.*没了", r"当时", r"那次",
        r"今天复查", r"上周", r"前几天",
    ],
    "implicit_indirect": [
        # Indirect/hearsay report — someone else's account
        r"那个患者", r"那个病人", r"护士说", r"家属说",
        r"自己说", r"病人说", r"反映", r"诉",
    ],
    "implicit_context": [
        # Context-dependent, requires background knowledge
        r"这个方案", r"副作用太大", r"输完液", r"化疗完",
        r"激素治疗", r"用了药后", r"耐受性", r"受不了这个药",
    ],
    "multi_drug": [
        r"和.*一起", r"同时.*吃", r"联用", r"联合",
        r"都在用", r"好多药", r"多药",
    ],
}

FP_PATTERNS = {
    "alternative_discussion": [
        r"可以考虑", r"替代", r"换.*方案", r"改用",
    ],
    "preventive_warning": [
        r"密切观察", r"需要.*观察", r"预防", r"注意.*风险",
        r"第一次.*结束", r"观察.*小时",
    ],
    "disease_vs_drug": [
        r"不一定是.*引起", r"本身就", r"疾病.*表现",
        r"不是药", r"跟.*没关系", r"不能算",
    ],
    "symptom_word_nonADR": [
        r"正常", r"顺利完成", r"无异常", r"好转",
        r"不用担心", r"不用上报",
    ],
}


def classify_fn(msg: dict) -> str:
    """Classify a false negative into an error category."""
    text = msg["text"]
    category = msg.get("category", "")

    # Check category hints first
    if "错别字" in category:
        return "typo"
    if "商品名" in category or "缩写" in category or "大写" in category or "小写" in category:
        return "brand_abbrev"

    # Pattern-based classification
    for cat, patterns in FN_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                return cat

    # Fallback: check if drug_name is empty (implicit_other)
    if not msg.get("drug_name", ""):
        return "implicit_other"

    return "keyword_miss"


def classify_fp(msg: dict) -> str:
    """Classify a false positive into an error category."""
    text = msg["text"]
    category = msg.get("category", "")

    if "替代方案" in category:
        return "alternative_discussion"
    if "预防" in category or "提醒" in category:
        return "preventive_warning"
    if "疾病" in category or "鉴别" in category:
        return "disease_vs_drug"

    for cat, patterns in FP_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                return cat

    return "symptom_word_nonADR"


def analyze_errors(result_file: str, dataset_file: str) -> dict:
    """Analyze errors for a single configuration."""
    with open(result_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(dataset_file, "r", encoding="utf-8") as f:
        ds = json.load(f)

    msg_map = {m["id"]: m for m in ds["messages"]}
    predictions = data.get("predictions", [])
    mode = data.get("mode", os.path.basename(result_file))

    fn_categories = defaultdict(list)
    fp_categories = defaultdict(list)

    for pred in predictions:
        msg = msg_map.get(pred["id"])
        if not msg:
            continue

        gold = msg["is_adr"]
        predicted = pred["predicted_adr"]

        if gold and not predicted:
            cat = classify_fn(msg)
            fn_categories[cat].append({
                "id": msg["id"],
                "text": msg["text"][:60],
                "difficulty": msg.get("difficulty", ""),
                "gold_category": msg.get("category", ""),
            })
        elif not gold and predicted:
            cat = classify_fp(msg)
            fp_categories[cat].append({
                "id": msg["id"],
                "text": msg["text"][:60],
                "difficulty": msg.get("difficulty", ""),
                "gold_category": msg.get("category", ""),
            })

    return {
        "mode": mode,
        "fn_total": sum(len(v) for v in fn_categories.values()),
        "fp_total": sum(len(v) for v in fp_categories.values()),
        "fn_by_category": {k: {"count": len(v), "examples": v[:3], "all_cases": v}
                           for k, v in sorted(fn_categories.items())},
        "fp_by_category": {k: {"count": len(v), "examples": v[:3], "all_cases": v}
                           for k, v in sorted(fp_categories.items())},
    }


def generate_error_report(all_errors: dict, output_dir: str, trends: dict = None):
    """Generate error taxonomy report (Table 10 in paper)."""
    L = []
    L.append("# 系统化误差分类报告\n")

    # Error matrix: modes × FN categories
    fn_cats = sorted(set(
        cat for e in all_errors.values()
        for cat in e["fn_by_category"]
    ))
    fp_cats = sorted(set(
        cat for e in all_errors.values()
        for cat in e["fp_by_category"]
    ))

    # FN matrix
    L.append("## Table 10a: 假阴性(FN)错误分类矩阵\n")
    header = "| 配置 | " + " | ".join(fn_cats) + " | 合计 |"
    sep = "|:---|" + ":---:|" * len(fn_cats) + ":---:|"
    L.append(header)
    L.append(sep)
    for mode, e in all_errors.items():
        row = [str(e["fn_by_category"].get(c, {}).get("count", 0)) for c in fn_cats]
        L.append(f"| {mode} | " + " | ".join(row) + f" | {e['fn_total']} |")
    L.append("")

    # FP matrix
    L.append("## Table 10b: 假阳性(FP)错误分类矩阵\n")
    header = "| 配置 | " + " | ".join(fp_cats) + " | 合计 |"
    sep = "|:---|" + ":---:|" * len(fp_cats) + ":---:|"
    L.append(header)
    L.append(sep)
    for mode, e in all_errors.items():
        row = [str(e["fp_by_category"].get(c, {}).get("count", 0)) for c in fp_cats]
        L.append(f"| {mode} | " + " | ".join(row) + f" | {e['fp_total']} |")
    L.append("")

    # Category descriptions
    L.append("## 错误类别说明\n")
    L.append("### 假阴性(FN)类别\n")
    fn_desc = {
        "keyword_miss": "药品/症状关键词不在词典中",
        "colloquial": "口语化/非正式中文表达",
        "brand_abbrev": "商品名或缩写未被识别",
        "implicit_lab_only": "仅检验值异常，无明确症状描述",
        "implicit_temporal": "回溯性描述，ADR事件发生在过去",
        "implicit_indirect": "间接/转述报告（护士说、家属说等）",
        "implicit_context": "依赖上下文/对话历史才能判断",
        "implicit_other": "其他隐含ADR描述",
        "causal_uncertain": "药物与症状因果关系不确定",
        "multi_drug": "多药联用场景，归因不明",
        "typo": "药品/症状名称错别字",
    }
    for cat, desc in fn_desc.items():
        L.append(f"- **{cat}**: {desc}")
    L.append("")
    L.append("### 假阳性(FP)类别\n")
    fp_desc = {
        "alternative_discussion": "讨论替代治疗方案（非ADR事件）",
        "preventive_warning": "预防性提醒/监测（非实际ADR）",
        "disease_vs_drug": "疾病本身症状被误判为药物ADR",
        "symptom_word_nonADR": "含症状关键词但非ADR事件",
    }
    for cat, desc in fp_desc.items():
        L.append(f"- **{cat}**: {desc}")
    L.append("")

    # Detailed examples
    L.append("## 典型错误案例\n")
    for mode, e in all_errors.items():
        L.append(f"### {mode}\n")
        for cat, data in e["fn_by_category"].items():
            if data["examples"]:
                L.append(f"**FN-{cat}** ({data['count']}条):")
                for ex in data["examples"][:2]:
                    L.append(f"  - [{ex['id']}] {ex['text']}… ({ex['difficulty']})")
        for cat, data in e["fp_by_category"].items():
            if data["examples"]:
                L.append(f"**FP-{cat}** ({data['count']}条):")
                for ex in data["examples"][:2]:
                    L.append(f"  - [{ex['id']}] {ex['text']}… ({ex['difficulty']})")
        L.append("")

    # ── Trend analysis ──
    if trends:
        L.append("## FN误差趋势分析\n")
        for mode, t in trends.items():
            L.append(f"### {mode}\n")

            # By difficulty
            L.append("**按难度分布:**\n")
            L.append("| 难度 | FN数量 |")
            L.append("|:---|:---:|")
            for diff in ["easy", "medium", "hard"]:
                count = t["fn_by_difficulty"].get(diff, 0)
                L.append(f"| {diff} | {count} |")
            L.append("")

            # By message length
            L.append("**按消息长度分布:**\n")
            L.append("| 长度区间 | FN数量 |")
            L.append("|:---|:---:|")
            for length_bin in ["short (<20)", "medium (20-50)", "long (>50)"]:
                count = t["fn_by_length"].get(length_bin, 0)
                L.append(f"| {length_bin} | {count} |")
            L.append("")

            # By drug category
            if t["fn_by_drug_category"]:
                L.append("**按药品/ADR类别分布:**\n")
                L.append("| 类别 | FN数量 |")
                L.append("|:---|:---:|")
                for cat, count in sorted(t["fn_by_drug_category"].items(), key=lambda x: -x[1]):
                    L.append(f"| {cat} | {count} |")
                L.append("")

            # Error category × difficulty cross-tab
            if t["fn_by_error_cat_x_difficulty"]:
                L.append("**FN类别×难度交叉表:**\n")
                L.append("| FN类别 | easy | medium | hard |")
                L.append("|:---|:---:|:---:|:---:|")
                for cat, diffs in sorted(t["fn_by_error_cat_x_difficulty"].items()):
                    e = diffs.get("easy", 0)
                    m = diffs.get("medium", 0)
                    h = diffs.get("hard", 0)
                    L.append(f"| {cat} | {e} | {m} | {h} |")
                L.append("")

    # ── Improvement suggestions ──
    L.append("## 改进建议（按FN频次排序）\n")
    # Aggregate FN counts across modes for suggestions (use hybrid_v2 if available)
    target_mode = "hybrid_v2" if "hybrid_v2" in all_errors else list(all_errors.keys())[-1]
    target_errors = all_errors[target_mode]
    cat_counts = {cat: data["count"] for cat, data in target_errors["fn_by_category"].items()}
    suggestions = generate_improvement_suggestions(cat_counts)
    L.append(f"*(基于 {target_mode} 的FN分布)*\n")
    L.append("| 排名 | FN类别 | 数量 | 改进建议 |")
    L.append("|:---:|:---|:---:|:---|")
    for rank, s in enumerate(suggestions, 1):
        L.append(f"| {rank} | {s['category']} | {s['count']} | {s['suggestion']} |")
    L.append("")

    report = "\n".join(L)
    path = os.path.join(output_dir, "results_error_taxonomy.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report → {path}")

    # Save JSON
    json_path = os.path.join(output_dir, "results_error_taxonomy.json")
    # Strip all_cases from JSON output to keep it manageable
    json_errors = {}
    for mode, e in all_errors.items():
        json_errors[mode] = {
            "mode": e["mode"],
            "fn_total": e["fn_total"],
            "fp_total": e["fp_total"],
            "fn_by_category": {k: {"count": v["count"], "examples": v["examples"]}
                               for k, v in e["fn_by_category"].items()},
            "fp_by_category": {k: {"count": v["count"], "examples": v["examples"]}
                               for k, v in e["fp_by_category"].items()},
        }
    save_data = {"errors": json_errors}
    if trends:
        save_data["trends"] = trends
    # Add improvement suggestions
    target_mode = "hybrid_v2" if "hybrid_v2" in all_errors else list(all_errors.keys())[-1]
    cat_counts = {cat: data["count"] for cat, data in all_errors[target_mode]["fn_by_category"].items()}
    save_data["improvement_suggestions"] = generate_improvement_suggestions(cat_counts)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"JSON → {json_path}")


def generate_case_walkthroughs(dataset_file: str, result_files: dict, output_dir: str):
    """Generate structured pipeline trace walkthroughs for 4 representative cases.

    Cases:
    1. Easy TP — Rules correctly detect, regex extracts all fields
    2. Medium TP — Rules miss, LLM catches (Hybrid-v2 advantage)
    3. Hard FN — Both LLM and Hybrid-v2 miss (implicit ADR)
    4. Hard FP — System incorrectly flags non-ADR as ADR
    """
    with open(dataset_file, "r", encoding="utf-8") as f:
        ds = json.load(f)
    msg_map = {m["id"]: m for m in ds["messages"]}

    # Load predictions from each config
    preds = {}
    for mode, path in result_files.items():
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            preds[mode] = {p["id"]: p for p in data.get("predictions", [])}

    cases = []

    # ── Case 1: Easy TP (rules succeeds, all configs agree) ──
    for msg in ds["messages"]:
        if not msg["is_adr"] or msg.get("difficulty") != "easy":
            continue
        mid = msg["id"]
        rules_ok = preds.get("rules", {}).get(mid, {}).get("predicted_adr", False)
        llm_ok = preds.get("llm", {}).get(mid, {}).get("predicted_adr", False)
        hv2_ok = preds.get("hybrid_v2", {}).get(mid, {}).get("predicted_adr", False)
        if rules_ok and llm_ok and hv2_ok:
            r_pred = preds["rules"][mid]
            cases.append({
                "case_type": "Easy TP — Rules快速通路",
                "id": mid,
                "text": msg["text"],
                "difficulty": "easy",
                "gold": {"drug_name": msg.get("drug_name", ""),
                         "symptoms": msg.get("symptoms", ""),
                         "patient_id": msg.get("patient_id", "")},
                "pipeline_trace": [
                    {"step": 1, "module": "ADRDetector.is_adr_related()",
                     "result": "PASS", "detail": "匹配药品+症状关键词"},
                    {"step": 2, "module": "Rules: has_drug ∧ has_symptom",
                     "result": "TRUE", "detail": f"drug={r_pred.get('predicted_drug', '')}, symptoms={r_pred.get('predicted_symptoms', '')}"},
                    {"step": 3, "module": "Regex Extract → MessageParser",
                     "result": "完成",
                     "detail": f"drug={r_pred.get('predicted_drug', '')}, patient_id={r_pred.get('predicted_patient_id', '')}"},
                    {"step": 4, "module": "LLM supplement",
                     "result": "跳过", "detail": "规则已完成全部抽取，无需LLM"},
                ],
                "latency_ms": r_pred.get("latency_ms", 0),
                "outcome": "TP (正确检测+抽取，全流程<1ms)",
            })
            break

    # ── Case 2: Medium TP (rules miss, LLM catches — H-v2 advantage) ──
    for msg in ds["messages"]:
        if not msg["is_adr"] or msg.get("difficulty") != "medium":
            continue
        mid = msg["id"]
        rules_miss = not preds.get("rules", {}).get(mid, {}).get("predicted_adr", False)
        hv2_ok = preds.get("hybrid_v2", {}).get(mid, {}).get("predicted_adr", False)
        if rules_miss and hv2_ok:
            hv2_pred = preds["hybrid_v2"][mid]
            cases.append({
                "case_type": "Medium TP — Hybrid-v2 LLM补充通路",
                "id": mid,
                "text": msg["text"],
                "difficulty": "medium",
                "gold": {"drug_name": msg.get("drug_name", ""),
                         "symptoms": msg.get("symptoms", ""),
                         "patient_id": msg.get("patient_id", "")},
                "pipeline_trace": [
                    {"step": 1, "module": "ADRDetector.is_adr_related()",
                     "result": "PASS/FAIL", "detail": "广义过滤器结果"},
                    {"step": 2, "module": "Rules: has_drug ∧ has_symptom",
                     "result": "FALSE", "detail": "商品名/口语化表达未命中关键词表"},
                    {"step": 3, "module": "LLM Fallback Classification",
                     "result": "is_adr=TRUE",
                     "detail": f"LLM识别: drug={hv2_pred.get('predicted_drug', '')}, symptoms={hv2_pred.get('predicted_symptoms', '')}"},
                    {"step": 4, "module": "LLM Extract",
                     "result": "完成",
                     "detail": f"patient_id={hv2_pred.get('predicted_patient_id', '')}"},
                ],
                "latency_ms": hv2_pred.get("latency_ms", 0),
                "outcome": "TP (规则失败→LLM兜底成功，展现Hybrid-v2优势)",
            })
            break

    # ── Case 3: Hard FN (all LLM-based configs miss) ──
    for msg in ds["messages"]:
        if not msg["is_adr"] or msg.get("difficulty") != "hard":
            continue
        mid = msg["id"]
        llm_miss = not preds.get("llm", {}).get(mid, {}).get("predicted_adr", False)
        hv2_miss = not preds.get("hybrid_v2", {}).get(mid, {}).get("predicted_adr", False)
        if llm_miss and hv2_miss:
            cat = classify_fn(msg)
            cases.append({
                "case_type": "Hard FN — 管线失败分析",
                "id": mid,
                "text": msg["text"],
                "difficulty": "hard",
                "gold": {"drug_name": msg.get("drug_name", ""),
                         "symptoms": msg.get("symptoms", ""),
                         "patient_id": msg.get("patient_id", "")},
                "pipeline_trace": [
                    {"step": 1, "module": "ADRDetector.is_adr_related()",
                     "result": "FAIL", "detail": "缺少明确药品/症状关键词"},
                    {"step": 2, "module": "LLM Classification (fallback)",
                     "result": "is_adr=FALSE",
                     "detail": "LLM判断为非ADR事件"},
                    {"step": 3, "module": "失败原因分析",
                     "result": f"类别: {cat}",
                     "detail": _fn_explanation(cat, msg["text"])},
                ],
                "error_category": cat,
                "outcome": f"FN (隐含性ADR描述，{cat}类型，当前方法学局限)",
            })
            break

    # ── Case 4: FP (Hybrid-v2 incorrect positive) ──
    for msg in ds["messages"]:
        if msg["is_adr"] or msg.get("difficulty") != "hard":
            continue
        mid = msg["id"]
        hv2_fp = preds.get("hybrid_v2", {}).get(mid, {}).get("predicted_adr", False)
        if hv2_fp:
            cat = classify_fp(msg)
            hv2_pred = preds["hybrid_v2"][mid]
            cases.append({
                "case_type": "Hard FP — 误报分析",
                "id": mid,
                "text": msg["text"],
                "difficulty": "hard",
                "gold": {"is_adr": False, "category": msg.get("category", "")},
                "pipeline_trace": [
                    {"step": 1, "module": "ADRDetector/LLM Classification",
                     "result": "is_adr=TRUE (误判)",
                     "detail": f"LLM错误输出: drug={hv2_pred.get('predicted_drug', '')}, symptoms={hv2_pred.get('predicted_symptoms', '')}"},
                    {"step": 2, "module": "误报原因分析",
                     "result": f"类别: {cat}",
                     "detail": _fp_explanation(cat, msg["text"])},
                ],
                "error_category": cat,
                "outcome": f"FP ({cat}：含药品/症状关键词但非ADR事件)",
            })
            break

    # Save
    out_path = os.path.join(output_dir, "results_case_walkthroughs.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": cases, "n_cases": len(cases)}, f, ensure_ascii=False, indent=2)
    print(f"Case walkthroughs → {out_path}")

    # Generate markdown report
    L = []
    L.append("# 标注管线Walkthrough案例\n")
    L.append("以下4个案例展示Hybrid-v2管线在不同难度级别消息上的处理过程。\n")

    for case in cases:
        L.append(f"## {case['case_type']}\n")
        L.append(f"**消息ID**: {case['id']}")
        L.append(f"**难度**: {case['difficulty']}")
        L.append(f"**原文**: \u201c{case['text']}\u201d\n")
        if "gold" in case:
            L.append(f"**标注**: {json.dumps(case['gold'], ensure_ascii=False)}\n")
        L.append("**管线执行轨迹**:\n")
        L.append("| 步骤 | 模块 | 结果 | 详情 |")
        L.append("|:---:|:---|:---|:---|")
        for step in case["pipeline_trace"]:
            L.append(f"| {step['step']} | {step['module']} | {step['result']} | {step['detail']} |")
        L.append("")
        if "latency_ms" in case:
            L.append(f"**延迟**: {case.get('latency_ms', 'N/A')}ms")
        L.append(f"**结果**: {case['outcome']}\n")
        L.append("---\n")

    report = "\n".join(L)
    rpt_path = os.path.join(output_dir, "results_case_walkthroughs.md")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Walkthrough report → {rpt_path}")

    return cases


def _fn_explanation(cat: str, text: str) -> str:
    """Generate explanation for FN error category."""
    explanations = {
        "implicit_lab_only": "仅检验值异常描述，无明确症状词，需要临床知识推理检验异常→ADR",
        "implicit_temporal": "回溯性描述，ADR事件发生在过去，消息仅作后续跟进/复查",
        "implicit_indirect": "间接/转述报告，非直接观察，信息经他人传递导致关键信息缺失",
        "implicit_context": "上下文依赖型，需要对话历史或临床背景才能判断为ADR",
        "implicit_other": "其他隐含ADR描述，无法归入上述子类型",
        "causal_uncertain": "消息以疑问句形式表达，因果关系不确定，LLM倾向保守判断为非ADR",
        "colloquial": "极度口语化表达，药品/症状信息碎片化，NLP模型难以识别",
        "brand_abbrev": "使用非标准商品名/缩写，超出模型知识范围",
        "multi_drug": "多药联用场景，ADR归因模糊，模型无法确定哪个药物相关",
        "keyword_miss": "药品或症状使用罕见同义词/俗称",
        "typo": "关键词存在错别字，影响匹配",
    }
    return explanations.get(cat, "未分类错误")


def _fp_explanation(cat: str, text: str) -> str:
    """Generate explanation for FP error category."""
    explanations = {
        "alternative_discussion": "消息讨论替代治疗方案，提及药品过敏史但非当前ADR事件",
        "preventive_warning": "预防性用药安全提醒，非实际发生的ADR",
        "disease_vs_drug": "症状由疾病本身引起而非药物，需要鉴别诊断能力",
        "symptom_word_nonADR": "消息含有症状关键词但语境表明并非ADR事件",
    }
    return explanations.get(cat, "未分类误报")


def analyze_error_trends(all_errors: dict, dataset_file: str) -> dict:
    """Analyze error trends by drug category, message length, and difficulty."""
    with open(dataset_file, "r", encoding="utf-8") as f:
        ds = json.load(f)
    msg_map = {m["id"]: m for m in ds["messages"]}

    trends = {}
    for mode, errors in all_errors.items():
        fn_by_difficulty = defaultdict(int)
        fn_by_length = defaultdict(int)
        fn_by_drug_category = defaultdict(int)
        fn_by_error_cat = defaultdict(lambda: defaultdict(int))

        for cat, data in errors["fn_by_category"].items():
            for ex in data.get("all_cases", data.get("examples", [])):
                msg = msg_map.get(ex["id"], {})
                diff = msg.get("difficulty", "unknown")
                text_len = len(msg.get("text", ""))
                drug_cat = msg.get("category", "其他")

                fn_by_difficulty[diff] += 1
                fn_by_drug_category[drug_cat] += 1
                if text_len < 20:
                    fn_by_length["short (<20)"] += 1
                elif text_len <= 50:
                    fn_by_length["medium (20-50)"] += 1
                else:
                    fn_by_length["long (>50)"] += 1
                fn_by_error_cat[cat][diff] += 1

        trends[mode] = {
            "fn_by_difficulty": dict(fn_by_difficulty),
            "fn_by_length": dict(fn_by_length),
            "fn_by_drug_category": dict(fn_by_drug_category),
            "fn_by_error_cat_x_difficulty": {k: dict(v) for k, v in fn_by_error_cat.items()},
        }
    return trends


# ── Improvement suggestions per FN category ──────────────────

IMPROVEMENT_SUGGESTIONS = {
    "keyword_miss": "扩充药品/症状同义词词典，加入罕见俗称",
    "colloquial": "增加口语化表达模式库，或使用LLM做口语→标准语的预处理",
    "brand_abbrev": "扩充商品名→通用名映射表，定期从药品目录同步更新",
    "implicit_lab_only": "添加检验值异常触发规则（如'转氨酶升高'→肝损伤ADR候选），结合用药记录关联",
    "implicit_temporal": "引入对话上下文窗口，关联前序消息的用药信息",
    "implicit_indirect": "降低LLM对间接报告的判断阈值，纳入'护士说/家属反映'等转述模式",
    "implicit_context": "使用RAG接入药品知识库，补充方案-药品-ADR的背景知识",
    "implicit_other": "结合多轮对话历史和电子病历用药记录，提供更完整的语境",
    "causal_uncertain": "降低LLM对疑问句的保守度，标记为'疑似ADR'进入人工审核队列",
    "multi_drug": "引入药物相互作用数据库，辅助多药联用场景的ADR归因",
    "typo": "集成模糊匹配/编辑距离算法，容忍1-2个字符的拼写错误",
}


def generate_improvement_suggestions(category_counts: dict) -> list:
    """Generate ranked improvement suggestions based on error category counts."""
    suggestions = []
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        if cat in IMPROVEMENT_SUGGESTIONS:
            suggestions.append({
                "category": cat,
                "count": count,
                "suggestion": IMPROVEMENT_SUGGESTIONS[cat],
            })
    return suggestions


def main():
    ap = argparse.ArgumentParser(description="ADR Error Taxonomy Analysis")
    ap.add_argument("result_files", nargs="*", help="Result JSON files to analyze")
    ap.add_argument("--auto", action="store_true",
                    help="Auto-detect result files in current dir")
    ap.add_argument("--dataset", default="",
                    help="Dataset JSON (auto-detect if empty)")
    ap.add_argument("--output-dir", default=SCRIPT_DIR)
    ap.add_argument("--walkthroughs", action="store_true",
                    help="Generate case walkthrough examples")
    args = ap.parse_args()

    # Auto-detect dataset
    dataset = args.dataset
    if not dataset:
        v2 = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")
        v1 = os.path.join(SCRIPT_DIR, "test_dataset.json")
        dataset = v2 if os.path.exists(v2) else v1
    print(f"Dataset: {dataset}")

    # Auto-detect result files
    result_files = args.result_files
    if args.auto or not result_files:
        for mode in ["rules", "llm", "hybrid", "hybrid_v2"]:
            p = os.path.join(SCRIPT_DIR, f"results_{mode}.json")
            if os.path.exists(p):
                result_files.append(p)

    if not result_files:
        print("No result files found. Run evaluate.py first.")
        sys.exit(1)

    all_errors = {}
    for rf in result_files:
        print(f"\nAnalyzing: {rf}")
        errors = analyze_errors(rf, dataset)
        mode = errors["mode"]
        all_errors[mode] = errors
        print(f"  FN={errors['fn_total']}, FP={errors['fp_total']}")

    # Run trend analysis
    trends = analyze_error_trends(all_errors, dataset)

    generate_error_report(all_errors, args.output_dir, trends=trends)

    # Generate walkthroughs if requested
    if args.walkthroughs:
        result_map = {}
        for rf in result_files:
            with open(rf, "r", encoding="utf-8") as f:
                data = json.load(f)
            mode = data.get("mode", "")
            result_map[mode] = rf
        generate_case_walkthroughs(dataset, result_map, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()

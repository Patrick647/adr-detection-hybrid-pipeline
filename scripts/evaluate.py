#!/usr/bin/env python3
"""
ADR Detection & Extraction — Enhanced Multi-Model Evaluation
=============================================================
Supports:
  1. rules      — Keyword matching + regex extraction only
  2. llm        — LLM classification + extraction only
  3. hybrid     — Rules pre-filter → regex parse → LLM enrichment (v1)
  4. hybrid_v2  — Two-layer: rules gate + LLM fallback for missed messages

Additional experiments:
  --multi-model   — Run LLM evaluation across multiple models
  --prompt-ablation — Compare prompt strategies (zero-shot/few-shot/CoT)
  --bootstrap     — Add 95% CI to all metrics
  --mcnemar       — Pairwise McNemar significance tests

Usage:
  python evaluate.py --mode rules
  python evaluate.py --mode llm --api-url URL --api-key KEY --model MODEL
  python evaluate.py --mode hybrid_v2 --api-url URL --api-key KEY --model MODEL
  python evaluate.py --multi-model --models-config models.json
  python evaluate.py --prompt-ablation --api-url URL --api-key KEY --model MODEL
  python evaluate.py --combine
"""

import json
import sys
import os
import re
import time
import random
import math
import argparse
from collections import defaultdict
from typing import Optional

# ── path setup ──────────────────────────────────────────────
ADR_REPORTER_ROOT = "/Users/patrick/adr_reporter"
sys.path.insert(0, ADR_REPORTER_ROOT)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_V2_PATH = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")
DATASET_V1_PATH = os.path.join(SCRIPT_DIR, "test_dataset.json")

# Use v2 dataset by default, fall back to v1
DATASET_PATH = DATASET_V2_PATH if os.path.exists(DATASET_V2_PATH) else DATASET_V1_PATH

# ── dosage forms to exclude from drug detection ─────────────
DOSAGE_FORMS = {"注射", "片", "胶囊", "颗粒", "口服", "静滴", "输液", "化疗"}


# ════════════════════════════════════════════════════════════
# 0. Prompt definitions
# ════════════════════════════════════════════════════════════

PROMPT_ZERO_SHOT = """你是一位医院药学部的不良反应监测专家。请分析以下临床微信群消息，判断是否描述了药品不良反应(ADR)事件。

判断标准：
1. 消息中必须提及具体药品（包括通用名、商品名、缩写如MTX/GnRH-a）
2. 消息中必须描述了使用该药品后出现的不良反应症状
3. 症状需与药品使用存在时序或因果关系

以下情况不属于ADR：
- 单纯的药品订单、库存管理、用药咨询（无症状）
- 疾病本身的症状（非药物引起）
- 手术或操作的并发症
- 日常聊天、工作安排

请仅返回JSON（不要添加其他文字）：
{
    "is_adr": true或false,
    "drug_name": "药品通用名（多个用顿号分隔，商品名请转为通用名）",
    "symptoms": "不良反应症状（多个用顿号分隔）",
    "patient_id": "患者住院号或病案号（如P2024001，无则留空字符串）",
    "reasoning": "简述判断理由（一句话）"
}"""

PROMPT_FEW_SHOT_3 = """你是一位医院药学部的不良反应监测专家。请分析临床微信群消息，判断是否描述了药品不良反应(ADR)事件。

判断标准：
1. 消息中必须提及具体药品（包括通用名、商品名、缩写如MTX/GnRH-a）
2. 消息中必须描述了使用该药品后出现的不良反应症状
3. 症状需与药品使用存在时序或因果关系

以下情况不属于ADR：
- 单纯的药品订单、库存管理、用药咨询（无症状）
- 疾病本身的症状（非药物引起）
- 手术或操作的并发症
- 日常聊天、工作安排

示例：

消息: "P2024001 头孢曲松钠后出现皮疹"
回答: {"is_adr": true, "drug_name": "头孢曲松钠", "symptoms": "皮疹", "patient_id": "P2024001", "reasoning": "明确提及药品和用药后症状"}

消息: "达必佳打完后潮热出汗比较明显"
回答: {"is_adr": true, "drug_name": "曲普瑞林", "symptoms": "潮热、盗汗", "patient_id": "", "reasoning": "商品名达必佳=曲普瑞林，使用后出现潮热盗汗"}

消息: "肿瘤患者本身就会恶心 不一定是化疗引起的"
回答: {"is_adr": false, "drug_name": "", "symptoms": "", "patient_id": "", "reasoning": "讨论的是疾病本身症状与药物反应的鉴别，非ADR事件"}

请分析以下消息，仅返回JSON（不要添加其他文字）：
{
    "is_adr": true或false,
    "drug_name": "药品通用名（多个用顿号分隔，商品名请转为通用名）",
    "symptoms": "不良反应症状（多个用顿号分隔）",
    "patient_id": "患者住院号或病案号（如P2024001，无则留空字符串）",
    "reasoning": "简述判断理由（一句话）"
}"""

PROMPT_FEW_SHOT_5 = """你是一位医院药学部的不良反应监测专家。请分析临床微信群消息，判断是否描述了药品不良反应(ADR)事件。

判断标准：
1. 消息中必须提及具体药品（包括通用名、商品名、缩写如MTX/GnRH-a）
2. 消息中必须描述了使用该药品后出现的不良反应症状
3. 症状需与药品使用存在时序或因果关系

以下情况不属于ADR：
- 单纯的药品订单、库存管理、用药咨询（无症状）
- 疾病本身的症状（非药物引起）
- 手术或操作的并发症
- 日常聊天、工作安排

示例：

消息: "P2024001 头孢曲松钠后出现皮疹"
回答: {"is_adr": true, "drug_name": "头孢曲松钠", "symptoms": "皮疹", "patient_id": "P2024001", "reasoning": "明确提及药品和用药后症状"}

消息: "达必佳打完后潮热出汗比较明显"
回答: {"is_adr": true, "drug_name": "曲普瑞林", "symptoms": "潮热、盗汗", "patient_id": "", "reasoning": "商品名达必佳=曲普瑞林，使用后出现潮热盗汗"}

消息: "P2026617输完液胳膊肿了一大块还疼"
回答: {"is_adr": true, "drug_name": "", "symptoms": "水肿", "patient_id": "P2026617", "reasoning": "输液后出现局部水肿，虽无具体药名但有明确的用药-症状时序关系"}

消息: "肿瘤患者本身就会恶心 不一定是化疗引起的"
回答: {"is_adr": false, "drug_name": "", "symptoms": "", "patient_id": "", "reasoning": "讨论的是疾病本身症状与药物反应的鉴别，非ADR事件"}

消息: "头孢曲松钠皮试结果是阴性 可以输了"
回答: {"is_adr": false, "drug_name": "", "symptoms": "", "patient_id": "", "reasoning": "皮试结果通报，未发生不良反应"}

请分析以下消息，仅返回JSON（不要添加其他文字）：
{
    "is_adr": true或false,
    "drug_name": "药品通用名（多个用顿号分隔，商品名请转为通用名）",
    "symptoms": "不良反应症状（多个用顿号分隔）",
    "patient_id": "患者住院号或病案号（如P2024001，无则留空字符串）",
    "reasoning": "简述判断理由（一句话）"
}"""

PROMPT_COT = """你是一位医院药学部的不良反应监测专家。请分析以下临床微信群消息，判断是否描述了药品不良反应(ADR)事件。

请按以下步骤逐步推理：

步骤1：消息中是否提及了具体药品？（包括通用名、商品名、缩写如MTX/GnRH-a）
步骤2：消息中是否描述了不良反应症状？
步骤3：症状是否与药品使用存在时序或因果关系？
步骤4：排除非ADR情况（疾病本身、手术并发症、用药咨询等）

请返回JSON（不要添加其他文字），其中reasoning字段包含你的推理过程：
{
    "is_adr": true或false,
    "drug_name": "药品通用名（多个用顿号分隔，商品名请转为通用名）",
    "symptoms": "不良反应症状（多个用顿号分隔）",
    "patient_id": "患者住院号或病案号（如P2024001，无则留空字符串）",
    "reasoning": "步骤1→ ... 步骤2→ ... 步骤3→ ... 步骤4→ ... 结论→ ..."
}"""

# Map prompt names to prompt text
PROMPTS = {
    "zero_shot": PROMPT_ZERO_SHOT,
    "few_shot_3": PROMPT_FEW_SHOT_3,
    "few_shot_5": PROMPT_FEW_SHOT_5,
    "cot": PROMPT_COT,
}

# Backward compatibility
LLM_CLASSIFY_PROMPT = PROMPT_ZERO_SHOT


# ════════════════════════════════════════════════════════════
# 1. LLM Client (self-contained, no external dependency)
# ════════════════════════════════════════════════════════════

class LLMClient:
    """OpenAI-compatible LLM client. Works with Ollama, SiliconFlow, etc."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 json_mode: bool = True, timeout: int = 60):
        import requests
        self._requests = requests
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.json_mode = json_mode
        self.timeout = timeout

        # Ensure local requests bypass proxy
        if "localhost" in base_url or "127.0.0.1" in base_url:
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")

    def chat(self, system_prompt: str, user_message: str,
             temperature: float = 0.1) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": temperature,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}

        # Determine endpoint
        if "/v1" in self.base_url:
            url = f"{self.base_url}/chat/completions"
        else:
            url = f"{self.base_url}/v1/chat/completions"

        resp = self._requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


# ════════════════════════════════════════════════════════════
# 2. Configuration runners
# ════════════════════════════════════════════════════════════

def run_rules_only(messages: list) -> list[dict]:
    """Rules-only: keyword detection + regex extraction."""
    from adr_gui.parser.patterns import DRUG_KEYWORDS, ADR_KEYWORDS, DRUG_ALIAS
    from adr_pipeline.parser.message_parser import MessageParser

    real_drugs = [kw for kw in DRUG_KEYWORDS if kw not in DOSAGE_FORMS]
    alias_keys = list(DRUG_ALIAS.keys())
    parser = MessageParser()

    results = []
    for msg in messages:
        text = msg["text"]
        t0 = time.time()

        has_drug = (
            any(kw in text for kw in real_drugs)
            or any(alias.lower() in text.lower() for alias in alias_keys)
        )
        has_symptom = any(kw in text for kw in ADR_KEYWORDS)
        is_adr = has_drug and has_symptom

        record = parser._process_content_with_sender(text, "", "")
        drug_name = record.drug_name if record else ""
        symptoms = record.symptoms if record else ""
        patient_id = record.patient_id if record else ""

        results.append({
            "id": msg["id"],
            "predicted_adr": is_adr,
            "predicted_drug": drug_name,
            "predicted_symptoms": symptoms,
            "predicted_patient_id": patient_id,
            "latency_ms": round((time.time() - t0) * 1000, 2),
        })
    return results


def run_llm_only(messages: list, llm_client, prompt: str = None,
                 temperature: float = 0.1) -> list[dict]:
    """LLM-only: send every message to LLM for classification + extraction."""
    if prompt is None:
        prompt = LLM_CLASSIFY_PROMPT
    results = []
    total = len(messages)

    for i, msg in enumerate(messages):
        text = msg["text"]
        t0 = time.time()

        try:
            raw = llm_client.chat(prompt, text, temperature=temperature)
            data = _parse_json(raw)
            is_adr = bool(data.get("is_adr", False)) if data else False
            drug_name = str(data.get("drug_name", "")) if data else ""
            symptoms = str(data.get("symptoms", "")) if data else ""
            patient_id = str(data.get("patient_id", "")) if data else ""
        except Exception as e:
            print(f"  [{i+1}/{total}] ERROR {msg['id']}: {e}")
            is_adr, drug_name, symptoms, patient_id = False, "", "", ""

        elapsed = round((time.time() - t0) * 1000, 2)
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{total}] latency={elapsed:.0f}ms")

        results.append({
            "id": msg["id"],
            "predicted_adr": is_adr,
            "predicted_drug": drug_name,
            "predicted_symptoms": symptoms,
            "predicted_patient_id": patient_id,
            "latency_ms": elapsed,
        })
    return results


def run_hybrid(messages: list, llm_client) -> list[dict]:
    """Hybrid v1: ADRDetector gate → HybridParser (regex + LLM enrichment)."""
    from adr_pipeline.wework.adr_detector import ADRDetector
    from adr_pipeline.pipeline.hybrid_parser import HybridParser

    detector = ADRDetector()
    parser = HybridParser(llm_client=llm_client, llm_confidence_threshold=0.5)

    results = []
    total = len(messages)

    for i, msg in enumerate(messages):
        text = msg["text"]
        t0 = time.time()

        passes_filter = detector.is_adr_related(text)
        is_adr = False
        drug_name, symptoms, patient_id = "", "", ""

        if passes_filter:
            try:
                record = parser.parse(text)
                if record:
                    drug_name = record.drug_name or ""
                    symptoms = record.symptoms or ""
                    patient_id = record.patient_id or ""
                    is_adr = bool(drug_name and symptoms)
            except Exception as e:
                print(f"  [{i+1}/{total}] ERROR {msg['id']}: {e}")

        elapsed = round((time.time() - t0) * 1000, 2)
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{total}] latency={elapsed:.0f}ms")

        results.append({
            "id": msg["id"],
            "predicted_adr": is_adr,
            "predicted_drug": drug_name,
            "predicted_symptoms": symptoms,
            "predicted_patient_id": patient_id,
            "latency_ms": elapsed,
        })
    return results


def run_hybrid_v2(messages: list, llm_client, prompt: str = None,
                  temperature: float = 0.1,
                  disable_llm_fallback: bool = False,
                  disable_llm_supplement: bool = False,
                  use_narrow_rules: bool = False) -> list[dict]:
    """
    Hybrid v2: Two-layer architecture fixing the 'rules bottleneck'.

    Flow:
      message → rules pre-filter (broad)
        ├─ [pass]  → regex extract → if missing fields → LLM supplement → output
        └─ [fail]  → LLM classify (is_adr?)
             ├─ [positive] → LLM extract → output
             └─ [negative] → discard

    Component ablation flags:
      disable_llm_fallback:   skip LLM fallback for rules-miss messages
      disable_llm_supplement: skip LLM supplement for rules-pass but incomplete extraction
      use_narrow_rules:       use strict has_drug AND has_symptom instead of ADRDetector
    """
    from adr_gui.parser.patterns import DRUG_KEYWORDS, ADR_KEYWORDS, DRUG_ALIAS
    from adr_pipeline.parser.message_parser import MessageParser
    from adr_pipeline.wework.adr_detector import ADRDetector

    if prompt is None:
        prompt = LLM_CLASSIFY_PROMPT

    detector = ADRDetector()
    parser = MessageParser()
    real_drugs = [kw for kw in DRUG_KEYWORDS if kw not in DOSAGE_FORMS]
    alias_keys = list(DRUG_ALIAS.keys())

    results = []
    total = len(messages)
    stats = {"rules_pass": 0, "rules_fail_llm_pos": 0, "rules_fail_llm_neg": 0,
             "llm_supplement": 0}

    for i, msg in enumerate(messages):
        text = msg["text"]
        t0 = time.time()

        if use_narrow_rules:
            passes_filter = (
                any(kw in text for kw in real_drugs)
                or any(alias.lower() in text.lower() for alias in alias_keys)
            ) and any(kw in text for kw in ADR_KEYWORDS)
        else:
            passes_filter = detector.is_adr_related(text)
        is_adr = False
        drug_name, symptoms, patient_id = "", "", ""

        if passes_filter:
            # Layer 1: Rules passed → regex extract
            stats["rules_pass"] += 1
            has_drug = (
                any(kw in text for kw in real_drugs)
                or any(alias.lower() in text.lower() for alias in alias_keys)
            )
            has_symptom = any(kw in text for kw in ADR_KEYWORDS)

            record = parser._process_content_with_sender(text, "", "")
            drug_name = record.drug_name if record else ""
            symptoms = record.symptoms if record else ""
            patient_id = record.patient_id if record else ""

            if has_drug and has_symptom and drug_name:
                is_adr = True
                # If symptoms missing from regex, use LLM to supplement
                if not symptoms and not disable_llm_supplement:
                    try:
                        stats["llm_supplement"] += 1
                        raw = llm_client.chat(prompt, text, temperature=temperature)
                        data = _parse_json(raw)
                        if data:
                            symptoms = str(data.get("symptoms", ""))
                    except Exception:
                        pass
            else:
                # Rules passed (broad) but drug+symptom not both confirmed
                # → fall through to LLM classification
                if not disable_llm_fallback:
                    try:
                        raw = llm_client.chat(prompt, text, temperature=temperature)
                        data = _parse_json(raw)
                        if data and bool(data.get("is_adr", False)):
                            stats["rules_fail_llm_pos"] += 1
                            is_adr = True
                            drug_name = str(data.get("drug_name", "")) or drug_name
                            symptoms = str(data.get("symptoms", "")) or symptoms
                            patient_id = str(data.get("patient_id", "")) or patient_id
                    except Exception as e:
                        print(f"  [{i+1}/{total}] LLM-supplement ERROR {msg['id']}: {e}")
        else:
            # Layer 2: Rules failed → LLM classify as fallback
            if not disable_llm_fallback:
                try:
                    raw = llm_client.chat(prompt, text, temperature=temperature)
                    data = _parse_json(raw)
                    if data and bool(data.get("is_adr", False)):
                        stats["rules_fail_llm_pos"] += 1
                        is_adr = True
                        drug_name = str(data.get("drug_name", ""))
                        symptoms = str(data.get("symptoms", ""))
                        patient_id = str(data.get("patient_id", ""))
                    else:
                        stats["rules_fail_llm_neg"] += 1
                except Exception as e:
                    stats["rules_fail_llm_neg"] += 1
                    print(f"  [{i+1}/{total}] LLM-fallback ERROR {msg['id']}: {e}")
            else:
                stats["rules_fail_llm_neg"] += 1

        elapsed = round((time.time() - t0) * 1000, 2)
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{total}] latency={elapsed:.0f}ms")

        results.append({
            "id": msg["id"],
            "predicted_adr": is_adr,
            "predicted_drug": drug_name,
            "predicted_symptoms": symptoms,
            "predicted_patient_id": patient_id,
            "latency_ms": elapsed,
        })

    print(f"\n  Hybrid-v2 stats: rules_pass={stats['rules_pass']}, "
          f"llm_pos={stats['rules_fail_llm_pos']}, "
          f"llm_neg={stats['rules_fail_llm_neg']}, "
          f"llm_supplement={stats['llm_supplement']}")
    return results


# ════════════════════════════════════════════════════════════
# 3. Metric calculation
# ════════════════════════════════════════════════════════════

def calculate_metrics(messages: list, results: list) -> dict:
    """Calculate detection, extraction, and latency metrics."""
    rmap = {r["id"]: r for r in results}

    overall = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    by_diff = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    drug_m = {"exact": 0, "partial": 0, "gold_n": 0, "pred_n": 0}
    sym_m  = {"exact": 0, "partial": 0, "gold_n": 0, "pred_n": 0}
    pid_m  = {"exact": 0, "partial": 0, "gold_n": 0, "pred_n": 0}
    false_positives = []
    false_negatives = []
    latencies = []

    for msg in messages:
        r = rmap[msg["id"]]
        gold = msg["is_adr"]
        pred = r["predicted_adr"]
        diff = msg.get("difficulty", "unknown")
        latencies.append(r["latency_ms"])

        if gold and pred:
            overall["tp"] += 1; by_diff[diff]["tp"] += 1
        elif gold and not pred:
            overall["fn"] += 1; by_diff[diff]["fn"] += 1
            false_negatives.append({"id": msg["id"], "text": msg["text"],
                                    "difficulty": diff, "category": msg.get("category", "")})
        elif not gold and pred:
            overall["fp"] += 1; by_diff[diff]["fp"] += 1
            false_positives.append({"id": msg["id"], "text": msg["text"],
                                    "difficulty": diff, "category": msg.get("category", "")})
        else:
            overall["tn"] += 1; by_diff[diff]["tn"] += 1

        if gold:
            _eval_field(msg.get("drug_name", ""), r.get("predicted_drug", ""),
                        drug_m, _drug_partial, _drug_exact)
            _eval_field(msg.get("symptoms", ""), r.get("predicted_symptoms", ""),
                        sym_m, _sym_partial, _sym_exact)
            _eval_field(msg.get("patient_id", ""), r.get("predicted_patient_id", ""),
                        pid_m, _pid_match, _pid_match)

    def prf(d):
        tp, fp, fn, tn = d["tp"], d["fp"], d["fn"], d["tn"]
        p = tp / (tp + fp) if (tp + fp) else 0
        r = tp / (tp + fn) if (tp + fn) else 0
        f = 2*p*r / (p + r) if (p + r) else 0
        acc = (tp + tn) / sum(d.values()) if sum(d.values()) else 0
        sensitivity = r  # TP / (TP + FN)
        specificity = tn / (tn + fp) if (tn + fp) else 0
        npv = tn / (tn + fn) if (tn + fn) else 0
        denom = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        mcc = (tp*tn - fp*fn) / math.sqrt(denom) if denom > 0 else 0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(f, 4), "accuracy": round(acc, 4),
                "sensitivity": round(sensitivity, 4),
                "specificity": round(specificity, 4),
                "npv": round(npv, 4), "mcc": round(mcc, 4), **d}

    def ext_prf(m):
        """Relaxed match: partial overlap counts as match."""
        p = m["partial"] / m["pred_n"] if m["pred_n"] else 0
        r = m["partial"] / m["gold_n"] if m["gold_n"] else 0
        f = 2*p*r / (p + r) if (p + r) else 0
        ea = m["exact"] / m["gold_n"] if m["gold_n"] else 0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(f, 4), "exact_accuracy": round(ea, 4),
                "gold_n": m["gold_n"], "pred_n": m["pred_n"]}

    def ext_prf_strict(m):
        """Strict match: all gold tokens must be found in prediction."""
        p = m["exact"] / m["pred_n"] if m["pred_n"] else 0
        r = m["exact"] / m["gold_n"] if m["gold_n"] else 0
        f = 2*p*r / (p + r) if (p + r) else 0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(f, 4),
                "gold_n": m["gold_n"], "pred_n": m["pred_n"]}

    lat_sorted = sorted(latencies) if latencies else [0]
    n = len(lat_sorted)

    return {
        "detection": {
            "overall": prf(overall),
            "by_difficulty": {d: prf(v) for d, v in sorted(by_diff.items())},
        },
        "extraction": {
            "drug_name": ext_prf(drug_m),
            "symptoms": ext_prf(sym_m),
            "patient_id": ext_prf(pid_m),
        },
        "extraction_strict": {
            "drug_name": ext_prf_strict(drug_m),
            "symptoms": ext_prf_strict(sym_m),
            "patient_id": ext_prf_strict(pid_m),
        },
        "latency": {
            "mean_ms": round(sum(latencies) / n, 2),
            "p50_ms":  round(lat_sorted[n // 2], 2),
            "p95_ms":  round(lat_sorted[min(int(n * 0.95), n - 1)], 2),
            "max_ms":  round(lat_sorted[-1], 2),
        },
        "error_analysis": {
            "false_positives": false_positives[:20],
            "false_negatives": false_negatives[:20],
            "fp_count": len(false_positives),
            "fn_count": len(false_negatives),
        },
    }


def _eval_field(gold: str, pred: str, m: dict, partial_fn, exact_fn):
    if gold:
        m["gold_n"] += 1
        if pred:
            m["pred_n"] += 1
            if partial_fn(gold, pred):
                m["partial"] += 1
            if exact_fn(gold, pred):
                m["exact"] += 1


# ════════════════════════════════════════════════════════════
# 4. Matching helpers
# ════════════════════════════════════════════════════════════

def _tokenize(s: str) -> set:
    return {t.strip().lower() for t in re.split(r"[、,，/]", s) if t.strip()}

def _drug_partial(gold: str, pred: str) -> bool:
    gtoks = _tokenize(gold)
    plower = pred.lower()
    for g in gtoks:
        if g in plower:
            return True
        for p in _tokenize(pred):
            if g in p or p in g:
                return True
    return False

def _drug_exact(gold: str, pred: str) -> bool:
    gtoks = _tokenize(gold)
    plower = pred.lower()
    for g in gtoks:
        found = g in plower
        if not found:
            for p in _tokenize(pred):
                if g in p or p in g:
                    found = True
                    break
        if not found:
            return False
    return True

def _sym_partial(gold: str, pred: str) -> bool:
    plower = pred.lower()
    return any(g in plower for g in _tokenize(gold))

def _sym_exact(gold: str, pred: str) -> bool:
    plower = pred.lower()
    return all(g in plower for g in _tokenize(gold))

def _pid_match(gold: str, pred: str) -> bool:
    gd = re.sub(r"[^0-9]", "", gold)
    pd = re.sub(r"[^0-9]", "", pred)
    if not gd or not pd:
        return False
    return gd in pd or pd in gd

def _parse_json(text: str) -> Optional[dict]:
    for attempt in [
        lambda: json.loads(text),
        lambda: json.loads(re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL).group(1)),
        lambda: json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0)),
    ]:
        try:
            return attempt()
        except Exception:
            continue
    return None


# ════════════════════════════════════════════════════════════
# 5. Statistical analysis
# ════════════════════════════════════════════════════════════

def bootstrap_ci(messages: list, results: list, n_bootstrap: int = 1000,
                 alpha: float = 0.05, seed: int = 42) -> dict:
    """Compute Bootstrap 95% CI for F1, Precision, Recall (overall + per-difficulty)."""
    rng = random.Random(seed)
    rmap = {r["id"]: r for r in results}
    n = len(messages)

    # Collect difficulty levels
    difficulties = sorted(set(m.get("difficulty", "unknown") for m in messages))

    f1s, precs, recs = [], [], []
    diff_f1s = {d: [] for d in difficulties}

    for _ in range(n_bootstrap):
        indices = [rng.randint(0, n - 1) for _ in range(n)]
        sample_msgs = [messages[i] for i in indices]

        tp = fp = fn = 0
        diff_counts = {d: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for d in difficulties}
        for msg in sample_msgs:
            r = rmap[msg["id"]]
            gold = msg["is_adr"]
            pred = r["predicted_adr"]
            diff = msg.get("difficulty", "unknown")
            if gold and pred:
                tp += 1
                diff_counts[diff]["tp"] += 1
            elif not gold and pred:
                fp += 1
                diff_counts[diff]["fp"] += 1
            elif gold and not pred:
                fn += 1
                diff_counts[diff]["fn"] += 1
            else:
                diff_counts[diff]["tn"] += 1

        p = tp / (tp + fp) if (tp + fp) else 0
        r = tp / (tp + fn) if (tp + fn) else 0
        f = 2*p*r / (p + r) if (p + r) else 0
        f1s.append(f)
        precs.append(p)
        recs.append(r)

        # Per-difficulty F1
        for d in difficulties:
            dc = diff_counts[d]
            dp = dc["tp"] / (dc["tp"] + dc["fp"]) if (dc["tp"] + dc["fp"]) else 0
            dr = dc["tp"] / (dc["tp"] + dc["fn"]) if (dc["tp"] + dc["fn"]) else 0
            df = 2*dp*dr / (dp + dr) if (dp + dr) else 0
            diff_f1s[d].append(df)

    lo = alpha / 2
    hi = 1 - alpha / 2

    def ci(vals):
        s = sorted(vals)
        return (round(s[int(len(s) * lo)], 4), round(s[int(len(s) * hi)], 4))

    return {
        "f1_ci": ci(f1s),
        "precision_ci": ci(precs),
        "recall_ci": ci(recs),
        "difficulty_f1_ci": {d: ci(diff_f1s[d]) for d in difficulties},
        "n_bootstrap": n_bootstrap,
    }


def bootstrap_extraction_ci(messages: list, results: list, n_bootstrap: int = 1000,
                             alpha: float = 0.05, seed: int = 42) -> dict:
    """Compute Bootstrap 95% CI for extraction F1 (relaxed + strict) on ADR-positive samples."""
    rng = random.Random(seed)
    rmap = {r["id"]: r for r in results}

    # Filter to ADR-positive samples only
    pos_msgs = [m for m in messages if m["is_adr"]]
    n = len(pos_msgs)
    if n == 0:
        return {}

    fields = ["drug_name", "symptoms"]
    relaxed_f1s = {f: [] for f in fields}
    strict_f1s = {f: [] for f in fields}

    for _ in range(n_bootstrap):
        indices = [rng.randint(0, n - 1) for _ in range(n)]
        sample = [pos_msgs[i] for i in indices]

        for field in fields:
            partial_count = 0
            exact_count = 0
            gold_n = 0
            pred_n = 0

            partial_fn = _drug_partial if field == "drug_name" else _sym_partial
            exact_fn = _drug_exact if field == "drug_name" else _sym_exact

            for msg in sample:
                gold = msg.get(field, "")
                if not gold:
                    continue
                gold_n += 1
                r = rmap[msg["id"]]
                pred_key = "predicted_drug" if field == "drug_name" else "predicted_symptoms"
                pred = r.get(pred_key, "")
                if pred:
                    pred_n += 1
                    if partial_fn(gold, pred):
                        partial_count += 1
                    if exact_fn(gold, pred):
                        exact_count += 1

            # Relaxed F1
            rp = partial_count / pred_n if pred_n else 0
            rr = partial_count / gold_n if gold_n else 0
            rf = 2 * rp * rr / (rp + rr) if (rp + rr) else 0
            relaxed_f1s[field].append(rf)

            # Strict F1
            sp = exact_count / pred_n if pred_n else 0
            sr = exact_count / gold_n if gold_n else 0
            sf = 2 * sp * sr / (sp + sr) if (sp + sr) else 0
            strict_f1s[field].append(sf)

    lo = alpha / 2
    hi = 1 - alpha / 2
    def ci(vals):
        s = sorted(vals)
        return (round(s[int(len(s) * lo)], 4), round(s[int(len(s) * hi)], 4))

    return {
        "extraction_ci": {f: ci(relaxed_f1s[f]) for f in fields},
        "extraction_strict_ci": {f: ci(strict_f1s[f]) for f in fields},
    }


def compute_effect_sizes(metrics_a: dict, metrics_b: dict, label_a: str, label_b: str) -> dict:
    """Compute Cohen's h, ARR, and NNS between two configurations.

    Cohen's h = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2))
    ARR = FNR_a - FNR_b  (positive means B catches more ADRs)
    NNS = 1/ARR  (number needed to screen to catch one extra ADR)
    """
    da = metrics_a["detection"]["overall"]
    db = metrics_b["detection"]["overall"]

    recall_a = da["recall"]
    recall_b = db["recall"]

    # Cohen's h on recall (detection sensitivity)
    h = 2 * math.asin(math.sqrt(recall_b)) - 2 * math.asin(math.sqrt(recall_a))

    # ARR: absolute risk reduction in miss rate (FNR)
    fnr_a = 1 - recall_a
    fnr_b = 1 - recall_b
    arr = fnr_a - fnr_b  # positive = B is better (fewer misses)

    # NNS: number needed to screen
    nns = round(1 / arr, 1) if abs(arr) > 1e-9 else float('inf')

    # Effect size interpretation
    h_abs = abs(h)
    if h_abs < 0.2:
        interpretation = "negligible"
    elif h_abs < 0.5:
        interpretation = "small"
    elif h_abs < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"

    return {
        "pair": f"{label_a}_vs_{label_b}",
        "cohens_h": round(h, 4),
        "h_interpretation": interpretation,
        "arr": round(arr, 4),
        "nns": nns,
        "recall_a": recall_a,
        "recall_b": recall_b,
    }


# ── Category aggregation for subgroup analysis ──

_CATEGORY_MAP = {
    "化疗相关": ["化疗", "靶向药", "免疫治疗", "升白药", "化疗方案"],
    "抗感染药": ["抗感染", "抗菌药", "抗真菌", "喹诺酮"],
    "妇产科用药": ["妇科", "产科", "保胎药", "口服避孕", "辅助生殖"],
    "中药制剂": ["中成药", "中药"],
    "营养/补充剂": ["营养", "补铁", "保健品"],
    "激素类": ["激素类", "内分泌药"],
    "表达变体": ["商品名", "缩写", "错别字", "大写变体", "小写变体", "剂型指代"],
}


def aggregate_category(category: str) -> str:
    """Map fine-grained category to high-level group for subgroup analysis."""
    if not category:
        return "其他"
    for group, keywords in _CATEGORY_MAP.items():
        for kw in keywords:
            if kw in category:
                return group
    return "其他"


def compute_subgroup_analysis(messages: list, all_results: dict) -> dict:
    """Compute per-category-group detection recall for each configuration."""
    # Only consider ADR-positive messages for recall analysis
    pos_msgs = [m for m in messages if m["is_adr"]]

    # Group positive messages by high-level category
    group_msgs = defaultdict(list)
    for m in pos_msgs:
        group = aggregate_category(m.get("category", ""))
        group_msgs[group].append(m)

    subgroup_results = {}
    for mode, results in all_results.items():
        rmap = {r["id"]: r for r in results}
        mode_results = {}
        for group, msgs in sorted(group_msgs.items()):
            tp = sum(1 for m in msgs if rmap[m["id"]]["predicted_adr"])
            total = len(msgs)
            recall = tp / total if total > 0 else 0
            mode_results[group] = {
                "recall": round(recall, 4),
                "tp": tp,
                "total": total,
            }
        subgroup_results[mode] = mode_results
    return subgroup_results


def compute_efficiency_metrics(messages: list, results: list) -> dict:
    """Compute LLM call savings and efficiency metrics for Hybrid-v2."""
    rmap = {r["id"]: r for r in results}
    total = len(messages)

    # Count messages where latency < 10ms (rule-only path, no LLM call)
    rules_only = sum(1 for m in messages if rmap[m["id"]]["latency_ms"] < 10)
    llm_called = total - rules_only

    rules_bypass_rate = rules_only / total if total > 0 else 0

    # Estimate daily savings (assuming 500 msgs/day)
    daily_msgs = 500
    daily_llm_calls = int(daily_msgs * (1 - rules_bypass_rate))
    daily_rules_only = daily_msgs - daily_llm_calls

    return {
        "total_messages": total,
        "rules_only_count": rules_only,
        "llm_called_count": llm_called,
        "rules_bypass_rate": round(rules_bypass_rate, 4),
        "estimated_daily_llm_calls": daily_llm_calls,
        "estimated_daily_rules_only": daily_rules_only,
    }


def mcnemar_test(results_a: list, results_b: list, messages: list) -> dict:
    """McNemar's test for paired comparison of two classifiers."""
    rmap_a = {r["id"]: r for r in results_a}
    rmap_b = {r["id"]: r for r in results_b}

    # b = A correct & B wrong, c = A wrong & B correct
    b = 0  # A correct, B wrong
    c = 0  # A wrong, B correct

    for msg in messages:
        gold = msg["is_adr"]
        pred_a = rmap_a[msg["id"]]["predicted_adr"]
        pred_b = rmap_b[msg["id"]]["predicted_adr"]

        a_correct = (pred_a == gold)
        b_correct = (pred_b == gold)

        if a_correct and not b_correct:
            b += 1
        elif not a_correct and b_correct:
            c += 1

    # McNemar's test with continuity correction
    if b + c == 0:
        return {"chi2": 0, "p_value": 1.0, "b": b, "c": c, "significant": False}

    chi2 = ((abs(b - c) - 1) ** 2) / (b + c)

    # Chi-squared CDF approximation (1 degree of freedom)
    # Using the complementary error function relationship
    p_value = _chi2_sf(chi2, df=1)

    return {
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
        "b": b,
        "c": c,
        "significant": p_value < 0.05,
    }


def _chi2_sf(x, df=1):
    """Survival function (1 - CDF) of chi-squared distribution.
    Uses the regularized incomplete gamma function approximation."""
    if x <= 0:
        return 1.0
    if df == 1:
        # For df=1: P(X > x) = 2 * (1 - Phi(sqrt(x)))
        # where Phi is the standard normal CDF
        z = math.sqrt(x)
        return 2 * (1 - _normal_cdf(z))
    # General case fallback
    return _regularized_gamma_q(df / 2, x / 2)


def _normal_cdf(z):
    """Standard normal CDF using error function."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _regularized_gamma_q(a, x, n_terms=200):
    """Upper regularized incomplete gamma function Q(a, x)."""
    if x < a + 1:
        return 1 - _regularized_gamma_p_series(a, x, n_terms)
    else:
        return _regularized_gamma_q_cf(a, x, n_terms)


def _regularized_gamma_p_series(a, x, n_terms):
    """Lower regularized gamma via series expansion."""
    if x < 0:
        return 0
    ap = a
    total = 1.0 / a
    term = 1.0 / a
    for n in range(1, n_terms):
        ap += 1
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _regularized_gamma_q_cf(a, x, n_terms):
    """Upper regularized gamma via continued fraction."""
    b = x + 1 - a
    c = 1e30
    d = 1 / b
    h = d
    for i in range(1, n_terms):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return h * math.exp(-x + a * math.log(x) - math.lgamma(a))


# ════════════════════════════════════════════════════════════
# 6. Report generation
# ════════════════════════════════════════════════════════════

def generate_report(all_metrics: dict, output_dir: str,
                    bootstrap_results: dict = None,
                    mcnemar_results: dict = None,
                    effect_sizes: list = None,
                    subgroup_results: dict = None,
                    efficiency_metrics: dict = None,
                    messages: list = None) -> str:
    L = []
    L.append("# ADR检测与信息抽取 — 实验结果报告\n")
    L.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── Table 1: Overall Detection (with NPV, MCC) ──
    L.append("## Table 1: ADR检测性能（总体）\n")
    header = "| 配置 | Precision | Recall (Sens.) | Specificity | NPV | F1 | MCC | Accuracy | TP | FP | TN | FN |"
    sep = "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    L.append(header)
    L.append(sep)
    for mode, m in all_metrics.items():
        d = m["detection"]["overall"]
        f1_str = f"{d['f1']:.4f}"
        if bootstrap_results and mode in bootstrap_results:
            ci = bootstrap_results[mode]["f1_ci"]
            f1_str = f"{d['f1']:.4f} [{ci[0]:.3f}-{ci[1]:.3f}]"
        sens = d.get('sensitivity', d['recall'])
        spec = d.get('specificity', 0)
        npv = d.get('npv', 0)
        mcc = d.get('mcc', 0)
        L.append(f"| {mode} | {d['precision']:.4f} | {sens:.4f} | {spec:.4f} | "
                 f"{npv:.4f} | {f1_str} | {mcc:.4f} | {d['accuracy']:.4f} | "
                 f"{d['tp']} | {d['fp']} | {d['tn']} | {d['fn']} |")
    L.append("")

    # ── Table 2: Detection by Difficulty (with CI) ──
    L.append("## Table 2: 按难度分层的检测性能\n")
    L.append("| 配置 | 难度 | Precision | Recall | F1 | TP | FP | TN | FN |")
    L.append("|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for mode, m in all_metrics.items():
        for diff, d in m["detection"]["by_difficulty"].items():
            f1_str = f"{d['f1']:.4f}"
            if bootstrap_results and mode in bootstrap_results:
                diff_ci = bootstrap_results[mode].get("difficulty_f1_ci", {})
                if diff in diff_ci:
                    ci = diff_ci[diff]
                    f1_str = f"{d['f1']:.4f} [{ci[0]:.3f}-{ci[1]:.3f}]"
            L.append(f"| {mode} | {diff} | {d['precision']:.4f} | {d['recall']:.4f} | "
                     f"{f1_str} | {d['tp']} | {d['fp']} | {d['tn']} | {d['fn']} |")
    L.append("")

    # ── Table 3a: Extraction (Relaxed Match) ──
    L.append("## Table 3a: 信息抽取性能 — Relaxed Match（仅ADR阳性样本）\n")
    L.append("| 配置 | 字段 | Precision | Recall | F1 | Exact Acc. |")
    L.append("|:---|:---|:---:|:---:|:---:|:---:|")
    for mode, m in all_metrics.items():
        for fname, d in m["extraction"].items():
            f1_str = f"{d['f1']:.4f}"
            if bootstrap_results and mode in bootstrap_results:
                ext_ci = bootstrap_results[mode].get("extraction_ci", {})
                if fname in ext_ci:
                    ci = ext_ci[fname]
                    f1_str = f"{d['f1']:.4f} [{ci[0]:.3f}-{ci[1]:.3f}]"
            L.append(f"| {mode} | {fname} | {d['precision']:.4f} | {d['recall']:.4f} | "
                     f"{f1_str} | {d['exact_accuracy']:.4f} |")
    L.append("")

    # ── Table 3b: Extraction (Strict Match) ──
    has_strict = any("extraction_strict" in m for m in all_metrics.values())
    if has_strict:
        L.append("## Table 3b: 信息抽取性能 — Strict Match（仅ADR阳性样本）\n")
        L.append("| 配置 | 字段 | Precision | Recall | F1 |")
        L.append("|:---|:---|:---:|:---:|:---:|")
        for mode, m in all_metrics.items():
            if "extraction_strict" in m:
                for fname, d in m["extraction_strict"].items():
                    f1_str = f"{d['f1']:.4f}"
                    if bootstrap_results and mode in bootstrap_results:
                        ext_ci = bootstrap_results[mode].get("extraction_strict_ci", {})
                        if fname in ext_ci:
                            ci = ext_ci[fname]
                            f1_str = f"{d['f1']:.4f} [{ci[0]:.3f}-{ci[1]:.3f}]"
                    L.append(f"| {mode} | {fname} | {d['precision']:.4f} | {d['recall']:.4f} | "
                             f"{f1_str} |")
        L.append("")

    # ── Table 4: Latency ──
    L.append("## Table 4: 处理延迟\n")
    L.append("| 配置 | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) |")
    L.append("|:---|:---:|:---:|:---:|:---:|")
    for mode, m in all_metrics.items():
        d = m["latency"]
        L.append(f"| {mode} | {d['mean_ms']:.1f} | {d['p50_ms']:.1f} | "
                 f"{d['p95_ms']:.1f} | {d['max_ms']:.1f} |")
    L.append("")

    # ── McNemar results with Bonferroni correction ──
    if mcnemar_results:
        n_comp = next(iter(mcnemar_results.values())).get("n_comparisons", len(mcnemar_results))
        L.append(f"## Table: McNemar配对显著性检验（Bonferroni校正，{n_comp}组比较，α={0.05/n_comp:.4f}）\n")
        L.append("| 配置A | 配置B | χ² | p值 | p_Bonferroni | 显著(校正后) |")
        L.append("|:---|:---|:---:|:---:|:---:|:---:|")
        for pair_name, result in mcnemar_results.items():
            p_bonf = result.get("p_bonferroni", result["p_value"] * n_comp)
            sig_bonf = result.get("significant_bonferroni", p_bonf < 0.05)
            sig = "**是**" if sig_bonf else "否"
            L.append(f"| {pair_name.split('_vs_')[0]} | {pair_name.split('_vs_')[1]} | "
                     f"{result['chi2']:.4f} | {result['p_value']:.6f} | "
                     f"{p_bonf:.6f} | {sig} |")
        L.append("")

    # ── Effect Sizes ──
    if effect_sizes:
        L.append("## Table: 效应量报告（Cohen's h + ARR + NNS）\n")
        L.append("| 配置A | 配置B | Cohen's h | 效应大小 | ARR (漏报率差) | NNS |")
        L.append("|:---|:---|:---:|:---:|:---:|:---:|")
        for es in effect_sizes:
            pair = es["pair"]
            parts = pair.split("_vs_")
            nns_str = f"{es['nns']:.1f}" if es['nns'] != float('inf') else "∞"
            L.append(f"| {parts[0]} | {parts[1]} | {es['cohens_h']:.4f} | "
                     f"{es['h_interpretation']} | {es['arr']:.4f} | {nns_str} |")
        L.append("")

    # ── Subgroup Analysis ──
    if subgroup_results:
        L.append("## Table: 按ADR类别的检测Recall（仅阳性样本）\n")
        groups = sorted(set(g for mode_r in subgroup_results.values() for g in mode_r.keys()))
        modes = list(subgroup_results.keys())
        header = "| ADR类别 | n | " + " | ".join(f"{m} Recall" for m in modes) + " |"
        sep = "|:---|:---:|" + ":---:|" * len(modes)
        L.append(header)
        L.append(sep)
        for group in groups:
            n = 0
            cols = []
            for mode in modes:
                gr = subgroup_results[mode].get(group, {})
                n = max(n, gr.get("total", 0))
                cols.append(f"{gr.get('recall', 0):.4f}")
            L.append(f"| {group} | {n} | " + " | ".join(cols) + " |")
        L.append("")

    # ── Efficiency Metrics ──
    if efficiency_metrics:
        L.append("## Table: Hybrid-v2 LLM调用效率\n")
        for mode, em in efficiency_metrics.items():
            L.append(f"### {mode}\n")
            L.append(f"- 总消息数: {em['total_messages']}")
            L.append(f"- 规则直接处理（无需LLM）: {em['rules_only_count']} "
                     f"({em['rules_bypass_rate']*100:.1f}%)")
            L.append(f"- 需LLM调用: {em['llm_called_count']} "
                     f"({(1-em['rules_bypass_rate'])*100:.1f}%)")
            L.append(f"- 预估日均LLM调用（500条/天）: {em['estimated_daily_llm_calls']} 次")
            L.append("")

    # ── Error Analysis ──
    L.append("## 误差分析摘要\n")
    for mode, m in all_metrics.items():
        ea = m["error_analysis"]
        L.append(f"### {mode}\n")
        L.append(f"- 假阳性 (FP): {ea['fp_count']} 条")
        L.append(f"- 假阴性 (FN): {ea['fn_count']} 条\n")
        if ea["false_negatives"]:
            L.append("**典型假阴性 (前5条):**\n")
            L.append("| ID | 文本 | 难度 | 类别 |")
            L.append("|:---|:---|:---|:---|")
            for fn in ea["false_negatives"][:5]:
                L.append(f"| {fn['id']} | {fn['text'][:40]}… | {fn['difficulty']} | {fn['category']} |")
            L.append("")
        if ea["false_positives"]:
            L.append("**典型假阳性 (前5条):**\n")
            L.append("| ID | 文本 | 难度 | 类别 |")
            L.append("|:---|:---|:---|:---|")
            for fp in ea["false_positives"][:5]:
                L.append(f"| {fp['id']} | {fp['text'][:40]}… | {fp['difficulty']} | {fp['category']} |")
            L.append("")

    report = "\n".join(L)
    path = os.path.join(output_dir, "results_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  Report → {path}")
    return report


# ════════════════════════════════════════════════════════════
# 7. Multi-model and prompt ablation runners
# ════════════════════════════════════════════════════════════

def run_multi_model(messages: list, models_config: list, output_dir: str,
                    do_bootstrap: bool = False):
    """Run LLM evaluation across multiple models."""
    all_results = {}
    all_metrics = {}

    for cfg in models_config:
        name = cfg["name"]
        print(f"\n{'='*60}")
        print(f" Model: {name} ({cfg['model']})")
        print(f" Deployment: {cfg.get('deployment', 'unknown')}")
        print(f"{'='*60}")

        client = LLMClient(
            base_url=cfg["base_url"],
            api_key=cfg["api_key"],
            model=cfg["model"],
            json_mode=cfg.get("json_mode", True),
            timeout=cfg.get("timeout", 60),
        )

        results = run_llm_only(messages, client)
        metrics = calculate_metrics(messages, results)
        all_results[name] = results
        all_metrics[name] = metrics

        d = metrics["detection"]["overall"]
        print(f"\n  Detection → P={d['precision']:.3f}  R={d['recall']:.3f}  "
              f"F1={d['f1']:.3f}  Acc={d['accuracy']:.3f}")

        # Save per-model results
        out_path = os.path.join(output_dir, f"results_model_{name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": name, "config": cfg, "metrics": metrics,
                       "predictions": results}, f, ensure_ascii=False, indent=2)
        print(f"  Saved → {out_path}")

    # Bootstrap CI if requested
    bootstrap_results = {}
    if do_bootstrap:
        print("\n  Computing Bootstrap CIs...")
        for name, results in all_results.items():
            bootstrap_results[name] = bootstrap_ci(messages, results)

    # McNemar between all pairs
    mcnemar_results = {}
    names = list(all_results.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pair = f"{names[i]}_vs_{names[j]}"
            mcnemar_results[pair] = mcnemar_test(
                all_results[names[i]], all_results[names[j]], messages)

    # Generate multi-model report
    _generate_multi_model_report(all_metrics, output_dir, bootstrap_results,
                                 mcnemar_results, models_config)

    # Save combined
    combined_path = os.path.join(output_dir, "results_multi_model.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": all_metrics, "bootstrap": bootstrap_results,
                   "mcnemar": mcnemar_results}, f, ensure_ascii=False, indent=2)
    print(f"\n  Combined → {combined_path}")


def _generate_multi_model_report(all_metrics, output_dir, bootstrap_results,
                                 mcnemar_results, models_config):
    """Generate multi-model comparison report (Table 5 in paper)."""
    L = []
    L.append("# 多模型LLM对比实验结果\n")
    L.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Model info table
    L.append("## 模型配置\n")
    L.append("| 名称 | 模型ID | 部署方式 | 参数量 |")
    L.append("|:---|:---|:---|:---:|")
    for cfg in models_config:
        L.append(f"| {cfg['name']} | {cfg['model']} | "
                 f"{cfg.get('deployment', '-')} | {cfg.get('params', '-')} |")
    L.append("")

    # Table 5: Detection comparison
    L.append("## Table 5: 多模型ADR检测性能对比\n")
    L.append("| 模型 | Precision | Recall | F1 [95% CI] | Accuracy | Latency (ms) |")
    L.append("|:---|:---:|:---:|:---:|:---:|:---:|")
    for name, m in all_metrics.items():
        d = m["detection"]["overall"]
        lat = m["latency"]["mean_ms"]
        f1_str = f"{d['f1']:.4f}"
        if name in bootstrap_results:
            ci = bootstrap_results[name]["f1_ci"]
            f1_str = f"{d['f1']:.4f} [{ci[0]:.3f}-{ci[1]:.3f}]"
        L.append(f"| {name} | {d['precision']:.4f} | {d['recall']:.4f} | "
                 f"{f1_str} | {d['accuracy']:.4f} | {lat:.1f} |")
    L.append("")

    # By-difficulty breakdown
    L.append("## 按难度分层对比\n")
    L.append("| 模型 | Easy F1 | Medium F1 | Hard F1 |")
    L.append("|:---|:---:|:---:|:---:|")
    for name, m in all_metrics.items():
        bd = m["detection"]["by_difficulty"]
        easy_f1 = bd.get("easy", {}).get("f1", 0)
        med_f1 = bd.get("medium", {}).get("f1", 0)
        hard_f1 = bd.get("hard", {}).get("f1", 0)
        L.append(f"| {name} | {easy_f1:.4f} | {med_f1:.4f} | {hard_f1:.4f} |")
    L.append("")

    # McNemar
    if mcnemar_results:
        L.append("## McNemar配对检验\n")
        L.append("| 模型A | 模型B | χ² | p值 | 显著 |")
        L.append("|:---|:---|:---:|:---:|:---:|")
        for pair, r in mcnemar_results.items():
            parts = pair.split("_vs_")
            sig = "**是**" if r["significant"] else "否"
            L.append(f"| {parts[0]} | {parts[1]} | {r['chi2']:.4f} | "
                     f"{r['p_value']:.6f} | {sig} |")
        L.append("")

    report = "\n".join(L)
    path = os.path.join(output_dir, "results_multi_model_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Multi-model report → {path}")


def run_prompt_ablation(messages: list, llm_client, output_dir: str,
                        do_bootstrap: bool = False):
    """Run prompt ablation: compare zero-shot, few-shot, CoT."""
    all_results = {}
    all_metrics = {}

    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\n{'='*60}")
        print(f" Prompt: {prompt_name}")
        print(f"{'='*60}")

        results = run_llm_only(messages, llm_client, prompt=prompt_text)
        metrics = calculate_metrics(messages, results)
        all_results[prompt_name] = results
        all_metrics[prompt_name] = metrics

        d = metrics["detection"]["overall"]
        print(f"\n  Detection → P={d['precision']:.3f}  R={d['recall']:.3f}  "
              f"F1={d['f1']:.3f}  Acc={d['accuracy']:.3f}")

        out_path = os.path.join(output_dir, f"results_prompt_{prompt_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"prompt": prompt_name, "metrics": metrics,
                       "predictions": results}, f, ensure_ascii=False, indent=2)
        print(f"  Saved → {out_path}")

    # Bootstrap
    bootstrap_results = {}
    if do_bootstrap:
        print("\n  Computing Bootstrap CIs...")
        for name, results in all_results.items():
            bootstrap_results[name] = bootstrap_ci(messages, results)

    # Table 6: Prompt comparison report
    L = []
    L.append("# Prompt策略消融实验结果\n")
    L.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    L.append(f"模型: {llm_client.model}\n")

    L.append("## Table 6: Prompt策略对比\n")
    L.append("| Prompt | Precision | Recall | F1 [95% CI] | Accuracy |")
    L.append("|:---|:---:|:---:|:---:|:---:|")
    for name, m in all_metrics.items():
        d = m["detection"]["overall"]
        f1_str = f"{d['f1']:.4f}"
        if name in bootstrap_results:
            ci = bootstrap_results[name]["f1_ci"]
            f1_str = f"{d['f1']:.4f} [{ci[0]:.3f}-{ci[1]:.3f}]"
        L.append(f"| {name} | {d['precision']:.4f} | {d['recall']:.4f} | "
                 f"{f1_str} | {d['accuracy']:.4f} |")
    L.append("")

    # By-difficulty
    L.append("## 按难度分层\n")
    L.append("| Prompt | Easy F1 | Medium F1 | Hard F1 |")
    L.append("|:---|:---:|:---:|:---:|")
    for name, m in all_metrics.items():
        bd = m["detection"]["by_difficulty"]
        L.append(f"| {name} | {bd.get('easy', {}).get('f1', 0):.4f} | "
                 f"{bd.get('medium', {}).get('f1', 0):.4f} | "
                 f"{bd.get('hard', {}).get('f1', 0):.4f} |")
    L.append("")

    report = "\n".join(L)
    path = os.path.join(output_dir, "results_prompt_ablation_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  Prompt ablation report → {path}")

    combined_path = os.path.join(output_dir, "results_prompt_ablation.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": all_metrics, "bootstrap": bootstrap_results},
                  f, ensure_ascii=False, indent=2)


def run_stability_experiment(messages: list, llm_client, mode: str, n_runs: int,
                              output_dir: str, prompt: str = None,
                              temperatures: list = None):
    """Run the same configuration N times at multiple temperatures to quantify
    LLM stochasticity. Reports mean±std for F1, Precision, Recall per temperature."""
    if prompt is None:
        prompt = LLM_CLASSIFY_PROMPT
    if temperatures is None:
        temperatures = [0.1]

    def mean_std(vals):
        m = sum(vals) / len(vals)
        if len(vals) > 1:
            s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        else:
            s = 0
        return round(m, 4), round(s, 4)

    def shapiro_wilk_approx(vals):
        """Approximate Shapiro-Wilk test. Returns (W, p_approx).
        For small n, just return None."""
        n = len(vals)
        if n < 8:
            return None, None
        sorted_v = sorted(vals)
        mean_v = sum(vals) / n
        ss = sum((v - mean_v) ** 2 for v in vals)
        if ss == 0:
            return 1.0, 1.0
        # Simplified W statistic approximation
        a = []
        for i in range(n // 2):
            a.append(sorted_v[n - 1 - i] - sorted_v[i])
        w_num = sum(a) ** 2
        w = w_num / (ss * len(a))
        return round(w, 4), None  # p-value requires lookup table

    run_fn = run_llm_only if mode == "llm" else run_hybrid_v2
    all_temperature_results = {}

    for temp in temperatures:
        # For primary temperature use full n_runs, others use n_runs//3 (min 5)
        runs_for_temp = n_runs if temp == temperatures[0] else max(5, n_runs // 3)

        print(f"\n{'='*60}")
        print(f" Stability: {mode} | temperature={temp} | {runs_for_temp} runs")
        print(f"{'='*60}\n")

        all_runs = []
        for run_idx in range(runs_for_temp):
            print(f"\n--- T={temp} Run {run_idx + 1}/{runs_for_temp} ---")
            results = run_fn(messages, llm_client, prompt=prompt, temperature=temp)
            metrics = calculate_metrics(messages, results)
            d = metrics["detection"]["overall"]
            print(f"  F1={d['f1']:.4f}  P={d['precision']:.4f}  R={d['recall']:.4f}")
            all_runs.append({
                "run": run_idx + 1,
                "metrics": metrics,
            })

        f1s = [r["metrics"]["detection"]["overall"]["f1"] for r in all_runs]
        precs = [r["metrics"]["detection"]["overall"]["precision"] for r in all_runs]
        recs = [r["metrics"]["detection"]["overall"]["recall"] for r in all_runs]
        specs = [r["metrics"]["detection"]["overall"].get("specificity", 0) for r in all_runs]
        drug_f1s = [r["metrics"]["extraction"]["drug_name"]["f1"] for r in all_runs]
        sym_f1s = [r["metrics"]["extraction"]["symptoms"]["f1"] for r in all_runs]

        sw_w, sw_p = shapiro_wilk_approx(f1s)

        temp_key = str(temp)
        all_temperature_results[temp_key] = {
            "temperature": temp,
            "n_runs": runs_for_temp,
            "detection": {
                "f1": {"mean": mean_std(f1s)[0], "std": mean_std(f1s)[1],
                       "cv_pct": round(mean_std(f1s)[1] / mean_std(f1s)[0] * 100, 2) if mean_std(f1s)[0] > 0 else 0,
                       "min": round(min(f1s), 4), "max": round(max(f1s), 4),
                       "values": f1s, "shapiro_w": sw_w},
                "precision": {"mean": mean_std(precs)[0], "std": mean_std(precs)[1], "values": precs},
                "recall": {"mean": mean_std(recs)[0], "std": mean_std(recs)[1], "values": recs},
                "specificity": {"mean": mean_std(specs)[0], "std": mean_std(specs)[1], "values": specs},
            },
            "extraction": {
                "drug_name_f1": {"mean": mean_std(drug_f1s)[0], "std": mean_std(drug_f1s)[1]},
                "symptoms_f1": {"mean": mean_std(sym_f1s)[0], "std": mean_std(sym_f1s)[1]},
            },
        }

        f1_m, f1_s = mean_std(f1s)
        print(f"\n  T={temp}: F1={f1_m:.4f}±{f1_s:.4f}  P={mean_std(precs)[0]:.4f}±{mean_std(precs)[1]:.4f}"
              f"  R={mean_std(recs)[0]:.4f}±{mean_std(recs)[1]:.4f}")

    # Save combined results
    stability = {
        "mode": mode,
        "model": llm_client.model,
        "primary_temperature": temperatures[0],
        "temperatures": all_temperature_results,
    }

    out_path = os.path.join(output_dir, f"results_stability_{mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stability, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {out_path}")

    # Generate report
    L = []
    L.append(f"# LLM稳定性实验结果 — {mode}\n")
    L.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"模型: {llm_client.model}")
    L.append(f"温度配置: {temperatures}\n")

    L.append("## 多温度稳定性对比\n")
    L.append("| Temperature | N runs | F1 Mean | F1 Std | F1 CV(%) | F1 Min | F1 Max | Shapiro W |")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for temp_key, t in all_temperature_results.items():
        d = t["detection"]["f1"]
        sw = d.get("shapiro_w", "N/A")
        sw_str = f"{sw:.4f}" if sw is not None else "N/A"
        L.append(f"| {t['temperature']} | {t['n_runs']} | {d['mean']:.4f} | {d['std']:.4f} | "
                 f"{d['cv_pct']:.2f}% | {d['min']:.4f} | {d['max']:.4f} | {sw_str} |")
    L.append("")

    # Detailed primary temperature results
    primary = all_temperature_results[str(temperatures[0])]
    L.append(f"## 主温度 (T={temperatures[0]}) 详细结果\n")
    L.append("### 检测指标稳定性\n")
    L.append("| 指标 | Mean | Std | Min | Max | CV(%) |")
    L.append("|:---|:---:|:---:|:---:|:---:|:---:|")
    for name, key in [("F1", "f1"), ("Precision", "precision"), ("Recall", "recall"),
                       ("Specificity", "specificity")]:
        d = primary["detection"][key]
        vals = d.get("values", [])
        if vals:
            m, s = mean_std(vals)
            cv = (s / m * 100) if m > 0 else 0
            L.append(f"| {name} | {m:.4f} | {s:.4f} | {min(vals):.4f} | {max(vals):.4f} | {cv:.2f}% |")
    L.append("")

    L.append("### 抽取指标稳定性\n")
    L.append("| 字段 | F1 Mean | F1 Std |")
    L.append("|:---|:---:|:---:|")
    for name in ["drug_name_f1", "symptoms_f1"]:
        d = primary["extraction"][name]
        L.append(f"| {name.replace('_f1', '')} | {d['mean']:.4f} | {d['std']:.4f} |")
    L.append("")

    # Per-temperature P/R/Spec
    L.append("## Precision/Recall/Specificity by Temperature\n")
    L.append("| Temperature | Precision (mean±std) | Recall (mean±std) | Specificity (mean±std) |")
    L.append("|:---:|:---:|:---:|:---:|")
    for temp_key, t in all_temperature_results.items():
        p = t["detection"]["precision"]
        r = t["detection"]["recall"]
        s = t["detection"]["specificity"]
        L.append(f"| {t['temperature']} | {p['mean']:.4f}±{p['std']:.4f} | "
                 f"{r['mean']:.4f}±{r['std']:.4f} | {s['mean']:.4f}±{s['std']:.4f} |")
    L.append("")

    report = "\n".join(L)
    rpt_path = os.path.join(output_dir, f"results_stability_{mode}_report.md")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report → {rpt_path}")

    return stability


# ════════════════════════════════════════════════════════════
# 8. Main entry
# ════════════════════════════════════════════════════════════

def _create_default_models_config(api_key: str) -> list:
    """Generate default models config for SiliconFlow + Ollama."""
    configs = []

    # Local Ollama models
    for model, params in [("qwen2.5:3b", "3B"), ("qwen2.5:7b", "7B"),
                          ("qwen2.5:14b", "14B")]:
        configs.append({
            "name": f"Qwen2.5-{params}-local",
            "model": model,
            "base_url": "http://localhost:11434",
            "api_key": "ollama",
            "deployment": "local-ollama",
            "params": params,
            "json_mode": True,
            "timeout": 120,
        })

    # SiliconFlow cloud models
    sf_models = [
        ("Qwen/Qwen2.5-72B-Instruct", "72B", "Qwen2.5-72B-cloud"),
        ("deepseek-ai/DeepSeek-V3", "671B-MoE", "DeepSeek-V3-cloud"),
        ("THUDM/glm-4-9b-chat", "9B", "GLM4-9B-cloud"),
        ("internlm/internlm2_5-7b-chat", "7B", "InternLM2.5-7B-cloud"),
    ]
    for model_id, params, name in sf_models:
        configs.append({
            "name": name,
            "model": model_id,
            "base_url": "https://api.siliconflow.cn",
            "api_key": api_key,
            "deployment": "siliconflow-cloud",
            "params": params,
            "json_mode": True,
            "timeout": 60,
        })

    return configs


def main():
    ap = argparse.ArgumentParser(
        description="ADR Detection & Extraction — Enhanced Multi-Model Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Basic mode
    ap.add_argument("--mode", choices=["rules", "llm", "hybrid", "hybrid_v2", "all"],
                    default="rules", help="Evaluation mode")
    ap.add_argument("--combine", action="store_true",
                    help="Combine existing results into report")

    # LLM settings
    ap.add_argument("--api-url", default="", help="LLM API base URL")
    ap.add_argument("--api-key", default=os.environ.get("SILICONFLOW_API_KEY", ""),
                    help="LLM API key (or set SILICONFLOW_API_KEY env)")
    ap.add_argument("--model", default="", help="LLM model name")
    ap.add_argument("--no-json-mode", action="store_true",
                    help="Disable JSON response format")

    # Dataset
    ap.add_argument("--dataset", default=DATASET_PATH)
    ap.add_argument("--output-dir", default=SCRIPT_DIR)

    # Experiment modes
    ap.add_argument("--multi-model", action="store_true",
                    help="Run multi-model comparison (Exp 2)")
    ap.add_argument("--models-config", default="",
                    help="Path to models config JSON (or auto-generate)")
    ap.add_argument("--prompt-ablation", action="store_true",
                    help="Run prompt strategy ablation (Exp 4)")
    ap.add_argument("--prompt", default="zero_shot",
                    choices=list(PROMPTS.keys()),
                    help="Prompt strategy for single-model runs")

    # Stability experiment
    ap.add_argument("--n-runs", type=int, default=0,
                    help="Run N times for stability analysis (mean±std)")
    ap.add_argument("--temperatures", default="0.1",
                    help="Comma-separated temperatures for stability (e.g. 0.1,0.3,0.5,0.7)")

    # Component ablation
    ap.add_argument("--component-ablation", action="store_true",
                    help="Run Hybrid-v2 component isolation ablation")

    # Statistical options
    ap.add_argument("--bootstrap", action="store_true",
                    help="Compute Bootstrap 95%% CI")
    ap.add_argument("--n-bootstrap", type=int, default=1000)

    args = ap.parse_args()

    # Load dataset
    print(f"Loading: {args.dataset}")
    with open(args.dataset, "r", encoding="utf-8") as f:
        data = json.load(f)
    messages = data["messages"]
    n_pos = sum(1 for m in messages if m["is_adr"])
    n_neg = len(messages) - n_pos
    version = data.get("metadata", {}).get("version", "1.0")
    print(f"  Dataset v{version}: {len(messages)} messages "
          f"({n_pos} positive, {n_neg} negative)\n")

    # ── combine mode ──
    if args.combine:
        all_metrics = {}
        all_results_combine = {}
        for mode in ["rules", "llm", "hybrid", "hybrid_v2"]:
            p = os.path.join(args.output_dir, f"results_{mode}.json")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    preds = data.get("predictions", [])
                    all_results_combine[mode] = preds
                    # Recompute metrics to include new fields (NPV, MCC)
                    if preds:
                        all_metrics[mode] = calculate_metrics(messages, preds)
                    else:
                        all_metrics[mode] = data["metrics"]
                print(f"  Loaded {mode} results")
        if all_metrics:
            # Bootstrap CI
            bootstrap_c = {}
            if args.bootstrap:
                print("\n  Computing Bootstrap CIs...")
                for mode, preds in all_results_combine.items():
                    if preds:
                        bootstrap_c[mode] = bootstrap_ci(messages, preds)
                        ext_ci = bootstrap_extraction_ci(messages, preds)
                        bootstrap_c[mode].update(ext_ci)

            # McNemar
            mcnemar_c = {}
            mode_names_c = list(all_metrics.keys())
            if len(mode_names_c) > 1:
                print("\n  McNemar tests...")
                for i in range(len(mode_names_c)):
                    for j in range(i + 1, len(mode_names_c)):
                        pair = f"{mode_names_c[i]}_vs_{mode_names_c[j]}"
                        mcnemar_c[pair] = mcnemar_test(
                            all_results_combine[mode_names_c[i]],
                            all_results_combine[mode_names_c[j]], messages)
                n_tests = len(mcnemar_c)
                for pair, result in mcnemar_c.items():
                    result["p_bonferroni"] = round(min(result["p_value"] * n_tests, 1.0), 6)
                    result["significant_bonferroni"] = result["p_bonferroni"] < 0.05
                    result["n_comparisons"] = n_tests

            # Compute effect sizes
            effect_sizes_c = []
            for i in range(len(mode_names_c)):
                for j in range(i + 1, len(mode_names_c)):
                    es = compute_effect_sizes(
                        all_metrics[mode_names_c[i]], all_metrics[mode_names_c[j]],
                        mode_names_c[i], mode_names_c[j])
                    effect_sizes_c.append(es)
            # Subgroup analysis
            subgroup_c = compute_subgroup_analysis(messages, all_results_combine) if all_results_combine else None
            # Efficiency
            eff_c = {}
            for mode in ["hybrid_v2", "hybrid"]:
                if mode in all_results_combine and all_results_combine[mode]:
                    eff_c[mode] = compute_efficiency_metrics(messages, all_results_combine[mode])
            generate_report(all_metrics, args.output_dir,
                            bootstrap_results=bootstrap_c if bootstrap_c else None,
                            mcnemar_results=mcnemar_c if mcnemar_c else None,
                            effect_sizes=effect_sizes_c,
                            subgroup_results=subgroup_c,
                            efficiency_metrics=eff_c if eff_c else None,
                            messages=messages)
            # Save combined
            combined = os.path.join(args.output_dir, "results_combined.json")
            with open(combined, "w", encoding="utf-8") as f:
                json.dump({"metrics": all_metrics,
                           "bootstrap": bootstrap_c,
                           "mcnemar": mcnemar_c,
                           "effect_sizes": effect_sizes_c,
                           "subgroup_analysis": subgroup_c,
                           "efficiency": eff_c},
                          f, ensure_ascii=False, indent=2)
            print(f"  Combined → {combined}")
        else:
            print("  No results found to combine.")
        return

    # ── multi-model experiment ──
    if args.multi_model:
        if args.models_config and os.path.exists(args.models_config):
            with open(args.models_config, "r", encoding="utf-8") as f:
                models_config = json.load(f)
        else:
            api_key = args.api_key
            if not api_key:
                print("ERROR: --api-key or SILICONFLOW_API_KEY env required for multi-model")
                sys.exit(1)
            models_config = _create_default_models_config(api_key)
            # Save generated config for reference
            cfg_path = os.path.join(args.output_dir, "models_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(models_config, f, ensure_ascii=False, indent=2)
            print(f"  Generated models config → {cfg_path}")

        run_multi_model(messages, models_config, args.output_dir,
                        do_bootstrap=args.bootstrap)
        return

    # ── prompt ablation ──
    if args.prompt_ablation:
        if not (args.api_url and args.api_key and args.model):
            print("ERROR: Prompt ablation needs --api-url, --api-key, --model")
            sys.exit(1)
        client = LLMClient(args.api_url, args.api_key, args.model,
                           json_mode=not args.no_json_mode)
        run_prompt_ablation(messages, client, args.output_dir,
                            do_bootstrap=args.bootstrap)
        return

    # ── stability experiment (n-runs) ──
    if args.n_runs > 0:
        if not (args.api_url and args.api_key and args.model):
            print("ERROR: Stability experiment needs --api-url, --api-key, --model")
            sys.exit(1)
        client = LLMClient(args.api_url, args.api_key, args.model,
                           json_mode=not args.no_json_mode)
        prompt_text = PROMPTS.get(args.prompt, LLM_CLASSIFY_PROMPT)
        mode = args.mode if args.mode in ("llm", "hybrid_v2") else "llm"
        temps = [float(t.strip()) for t in args.temperatures.split(",")]
        run_stability_experiment(messages, client, mode, args.n_runs,
                                  args.output_dir, prompt=prompt_text,
                                  temperatures=temps)
        return

    # ── component ablation experiment ──
    if args.component_ablation:
        if not (args.api_url and args.api_key and args.model):
            print("ERROR: Component ablation needs --api-url, --api-key, --model")
            sys.exit(1)
        client = LLMClient(args.api_url, args.api_key, args.model,
                           json_mode=not args.no_json_mode)
        prompt_text = PROMPTS.get(args.prompt, LLM_CLASSIFY_PROMPT)

        configs = [
            ("hybrid_v2_full", {}),
            ("hybrid_v2_no_fallback", {"disable_llm_fallback": True}),
            ("hybrid_v2_no_supplement", {"disable_llm_supplement": True}),
            ("hybrid_v2_narrow_rules", {"use_narrow_rules": True}),
        ]

        all_ablation = {}
        for name, kwargs in configs:
            print(f"\n{'='*50}")
            print(f" Component Ablation: {name}")
            print(f"{'='*50}")
            results = run_hybrid_v2(messages, client, prompt=prompt_text, **kwargs)
            metrics = calculate_metrics(messages, results)
            all_ablation[name] = {"metrics": metrics, "kwargs": kwargs}
            d = metrics["detection"]["overall"]
            print(f"  F1={d['f1']:.4f}  P={d['precision']:.4f}  R={d['recall']:.4f}")

        # Generate report
        L = []
        L.append("# Hybrid-v2 组件隔离消融实验\n")
        L.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        L.append("## 配置说明\n")
        L.append("| 配置 | 描述 |")
        L.append("|:---|:---|")
        L.append("| hybrid_v2_full | 完整版：宽松规则gate + LLM回退 + LLM补充 |")
        L.append("| hybrid_v2_no_fallback | 关闭LLM回退：规则未匹配的消息直接丢弃 |")
        L.append("| hybrid_v2_no_supplement | 关闭LLM补充：规则匹配但缺字段时不调LLM |")
        L.append("| hybrid_v2_narrow_rules | 使用严格规则：has_drug AND has_symptom（非ADRDetector宽松gate） |")
        L.append("")
        L.append("## 检测性能对比\n")
        L.append("| 配置 | Precision | Recall | F1 | TP | FP | TN | FN |")
        L.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for name, data in all_ablation.items():
            d = data["metrics"]["detection"]["overall"]
            L.append(f"| {name} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | "
                     f"{d['tp']} | {d['fp']} | {d['tn']} | {d['fn']} |")
        L.append("")

        # By difficulty
        L.append("## 按难度分层\n")
        L.append("| 配置 | Easy F1 | Medium F1 | Hard F1 |")
        L.append("|:---|:---:|:---:|:---:|")
        for name, data in all_ablation.items():
            bd = data["metrics"]["detection"].get("by_difficulty", {})
            e_f1 = bd.get("easy", {}).get("f1", 0)
            m_f1 = bd.get("medium", {}).get("f1", 0)
            h_f1 = bd.get("hard", {}).get("f1", 0)
            L.append(f"| {name} | {e_f1:.4f} | {m_f1:.4f} | {h_f1:.4f} |")
        L.append("")

        # Extraction
        L.append("## 信息抽取性能\n")
        L.append("| 配置 | Drug F1 | Symptoms F1 | Patient ID F1 |")
        L.append("|:---|:---:|:---:|:---:|")
        for name, data in all_ablation.items():
            ext = data["metrics"]["extraction"]
            L.append(f"| {name} | {ext['drug_name']['f1']:.4f} | {ext['symptoms']['f1']:.4f} | "
                     f"{ext['patient_id']['f1']:.4f} |")
        L.append("")

        report = "\n".join(L)
        rpt_path = os.path.join(args.output_dir, "results_component_ablation_report.md")
        with open(rpt_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Report → {rpt_path}")

        # Save JSON
        json_data = {name: {"metrics": data["metrics"], "config": data["kwargs"]}
                     for name, data in all_ablation.items()}
        json_path = os.path.join(args.output_dir, "results_component_ablation.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"  JSON → {json_path}")
        return

    # ── single mode runs ──
    modes = [args.mode] if args.mode != "all" else ["rules", "llm", "hybrid", "hybrid_v2"]

    llm_client = None
    if any(m in modes for m in ("llm", "hybrid", "hybrid_v2")):
        if not (args.api_url and args.api_key and args.model):
            print("ERROR: LLM modes need --api-url, --api-key, --model")
            sys.exit(1)
        llm_client = LLMClient(args.api_url, args.api_key, args.model,
                               json_mode=not args.no_json_mode)
        print(f"  LLM: {args.model} @ {args.api_url}\n")

    all_metrics = {}
    all_results = {}
    prompt_text = PROMPTS.get(args.prompt, LLM_CLASSIFY_PROMPT)

    for mode in modes:
        print(f"{'='*50}")
        print(f" Running: {mode} (prompt: {args.prompt})")
        print(f"{'='*50}")

        if mode == "rules":
            results = run_rules_only(messages)
        elif mode == "llm":
            results = run_llm_only(messages, llm_client, prompt=prompt_text)
        elif mode == "hybrid":
            results = run_hybrid(messages, llm_client)
        elif mode == "hybrid_v2":
            results = run_hybrid_v2(messages, llm_client, prompt=prompt_text)
        else:
            continue

        metrics = calculate_metrics(messages, results)
        all_metrics[mode] = metrics
        all_results[mode] = results

        d = metrics["detection"]["overall"]
        print(f"\n  Detection → P={d['precision']:.3f}  R={d['recall']:.3f}  "
              f"F1={d['f1']:.3f}  Acc={d['accuracy']:.3f}")
        print(f"  Latency   → mean={metrics['latency']['mean_ms']:.1f}ms  "
              f"p95={metrics['latency']['p95_ms']:.1f}ms")

        # Save
        out = os.path.join(args.output_dir, f"results_{mode}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"mode": mode, "model": args.model or "rules",
                       "prompt": args.prompt, "metrics": metrics,
                       "predictions": results}, f, ensure_ascii=False, indent=2)
        print(f"  Saved → {out}\n")

    # Bootstrap CI (detection + extraction)
    bootstrap_results = {}
    if args.bootstrap and all_results:
        print("Computing Bootstrap CIs (detection + extraction)...")
        for mode, results in all_results.items():
            det_ci = bootstrap_ci(messages, results, n_bootstrap=args.n_bootstrap)
            ext_ci = bootstrap_extraction_ci(messages, results,
                                              n_bootstrap=args.n_bootstrap)
            bootstrap_results[mode] = {**det_ci, **ext_ci}
            ci = det_ci["f1_ci"]
            print(f"  {mode} Detection F1 95% CI: [{ci[0]:.4f}, {ci[1]:.4f}]")
            for field, fci in ext_ci.get("extraction_ci", {}).items():
                print(f"  {mode} Extraction({field}) F1 95% CI: [{fci[0]:.4f}, {fci[1]:.4f}]")

    # McNemar between pairs with Bonferroni correction
    mcnemar_results = {}
    mode_names = list(all_results.keys())
    if len(mode_names) >= 2:
        print("\nMcNemar pairwise tests:")
        for i in range(len(mode_names)):
            for j in range(i + 1, len(mode_names)):
                pair = f"{mode_names[i]}_vs_{mode_names[j]}"
                result = mcnemar_test(all_results[mode_names[i]],
                                      all_results[mode_names[j]], messages)
                mcnemar_results[pair] = result

        # Apply Bonferroni correction
        n_tests = len(mcnemar_results)
        for pair, result in mcnemar_results.items():
            result["p_bonferroni"] = round(min(result["p_value"] * n_tests, 1.0), 6)
            result["significant_bonferroni"] = result["p_bonferroni"] < 0.05
            result["n_comparisons"] = n_tests

        for pair, result in mcnemar_results.items():
            sig = "***" if result["significant_bonferroni"] else ("*" if result["significant"] else "n.s.")
            print(f"  {pair}: χ²={result['chi2']:.3f}, "
                  f"p={result['p_value']:.6f}, "
                  f"p_bonf={result['p_bonferroni']:.6f} {sig}")

    # Compute effect sizes between all pairs
    effect_sizes = []
    if len(mode_names) > 1:
        print("\n  Computing effect sizes...")
        for i in range(len(mode_names)):
            for j in range(i + 1, len(mode_names)):
                es = compute_effect_sizes(
                    all_metrics[mode_names[i]], all_metrics[mode_names[j]],
                    mode_names[i], mode_names[j])
                effect_sizes.append(es)
                print(f"  {mode_names[i]} vs {mode_names[j]}: "
                      f"Cohen's h={es['cohens_h']:.4f} ({es['h_interpretation']}), "
                      f"ARR={es['arr']:.4f}, NNS={es['nns']}")

    # Compute subgroup analysis
    subgroup_results = None
    if all_results:
        print("\n  Computing subgroup analysis...")
        subgroup_results = compute_subgroup_analysis(messages, all_results)

    # Compute efficiency metrics for hybrid_v2
    eff_metrics = {}
    for mode in ["hybrid_v2", "hybrid"]:
        if mode in all_results:
            eff_metrics[mode] = compute_efficiency_metrics(messages, all_results[mode])

    # Combined report
    if all_metrics:
        generate_report(all_metrics, args.output_dir, bootstrap_results,
                        mcnemar_results, effect_sizes=effect_sizes,
                        subgroup_results=subgroup_results,
                        efficiency_metrics=eff_metrics if eff_metrics else None,
                        messages=messages)
        combined = os.path.join(args.output_dir, "results_combined.json")
        with open(combined, "w", encoding="utf-8") as f:
            json.dump({"metrics": all_metrics, "bootstrap": bootstrap_results,
                       "mcnemar": mcnemar_results,
                       "effect_sizes": effect_sizes,
                       "subgroup_analysis": subgroup_results,
                       "efficiency": eff_metrics},
                      f, ensure_ascii=False, indent=2)
        print(f"  Combined → {combined}")

    print("\nDone!")


if __name__ == "__main__":
    main()

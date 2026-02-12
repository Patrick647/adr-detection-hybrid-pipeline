#!/usr/bin/env python3
"""
Generate Annotation Excel Template for IAA Study
=================================================
Creates 5 identical Excel files for pharmacist annotators.

Each file contains:
  - All 450+ messages from test_dataset_v2.json
  - Columns: id, text, is_adr, drug_name, symptoms, patient_id, notes
  - Messages are shuffled (same seed for all annotators)
  - No gold labels shown (blank annotation columns)
  - Difficulty/category columns hidden (for post-analysis only)

Usage:
  python generate_annotation_excel.py
  python generate_annotation_excel.py --n-annotators 5
"""

import json
import os
import sys
import random
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_excel(messages: list, output_path: str, annotator_name: str):
    """Generate annotation Excel using openpyxl."""
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("ERROR: openpyxl required. Install: pip install openpyxl")
        sys.exit(1)

    wb = openpyxl.Workbook()

    # ── Sheet 1: Annotation ──
    ws = wb.active
    ws.title = "标注"

    # Header styles
    header_font = Font(bold=True, size=11)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font_white = Font(bold=True, size=11, color="FFFFFF")
    wrap = Alignment(wrap_text=True, vertical="top")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )

    # Headers
    headers = [
        ("序号", 6),
        ("消息ID", 8),
        ("消息文本", 50),
        ("是否ADR\n(是/否)", 12),
        ("药品名称\n(通用名)", 20),
        ("不良反应症状", 20),
        ("患者ID\n(住院号)", 12),
        ("临床真实性\n(1-5分)", 12),
        ("备注", 15),
    ]

    for col, (h, width) in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = header_font_white
        cell.fill = header_fill
        cell.alignment = wrap
        cell.border = thin_border
        ws.column_dimensions[get_column_letter(col)].width = width

    # Data rows
    yellow_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    for i, msg in enumerate(messages):
        row = i + 2
        ws.cell(row=row, column=1, value=i + 1).border = thin_border
        ws.cell(row=row, column=2, value=msg["id"]).border = thin_border

        text_cell = ws.cell(row=row, column=3, value=msg["text"])
        text_cell.alignment = wrap
        text_cell.border = thin_border

        # Annotation columns (empty, to be filled)
        for col in range(4, 10):
            cell = ws.cell(row=row, column=col, value="")
            cell.fill = yellow_fill
            cell.border = thin_border
            cell.alignment = wrap

    # Freeze header row
    ws.freeze_panes = "A2"

    # ── Sheet 2: Instructions ──
    ws2 = wb.create_sheet("标注说明")
    instructions = [
        f"ADR标注任务说明 — 标注人: {annotator_name}",
        "",
        "一、标注任务",
        "请逐条阅读'标注'页的临床微信群消息，判断是否为药品不良反应(ADR)事件，并提取相关信息。",
        "",
        "二、标注字段说明",
        "1. 是否ADR：判断该消息是否描述了药品不良反应事件。填写'是'或'否'",
        "2. 药品名称：提取导致ADR的药品通用名（多个用顿号分隔）。如消息中仅有商品名，请转为通用名",
        "3. 不良反应症状：提取ADR的临床表现（多个用顿号分隔）",
        "4. 患者ID：提取患者住院号/病案号（如P2024001）。无则留空",
        "5. 临床真实性：评估该消息是否像真实的临床微信群消息（1-5分）",
        "   1分=完全不像真实消息，明显是编造的",
        "   2分=不太像，表达方式不自然",
        "   3分=一般，部分表达像真实消息",
        "   4分=比较像，接近真实临床群消息的表达习惯",
        "   5分=非常像，与日常临床群消息无异",
        "6. 备注：如有不确定的判断，可在此说明理由",
        "",
        "三、判断标准",
        "以下情况判为ADR（是）：",
        "- 消息中明确或暗示提及药品（含通用名、商品名、缩写），并描述了使用后出现的不良反应",
        "- 即使药品名不具体（如'那个药'），但有明确的用药-症状时序关系",
        "- 讨论是否需要上报ADR的消息（说明确实发生了ADR）",
        "",
        "以下情况判为非ADR（否）：",
        "- 药品咨询、库存管理、用法用量讨论（未发生ADR）",
        "- 疾病本身的症状（非药物引起）",
        "- 手术/操作并发症",
        "- 日常工作安排、闲聊",
        "- 预防性提醒（如'注意观察骨髓抑制风险'，还未发生）",
        "",
        "四、注意事项",
        "- 请独立完成标注，不要与其他标注人讨论",
        "- 不确定时按照您的临床经验做出最佳判断",
        f"- 总共 {len(messages)} 条消息，预计需要 4-6 小时（可分多次完成）",
        "- 请在一周内完成并返回文件",
        "",
        "感谢您的参与！",
    ]
    for i, line in enumerate(instructions, 1):
        cell = ws2.cell(row=i, column=1, value=line)
        if i == 1:
            cell.font = Font(bold=True, size=14)
        elif line.startswith(("一", "二", "三", "四", "五", "六")):
            cell.font = Font(bold=True, size=12)

    ws2.column_dimensions["A"].width = 80

    # ── Sheet 3: Hidden metadata (for post-analysis) ──
    ws3 = wb.create_sheet("_metadata")
    ws3.cell(row=1, column=1, value="id")
    ws3.cell(row=1, column=2, value="difficulty")
    ws3.cell(row=1, column=3, value="category")
    ws3.cell(row=1, column=4, value="gold_is_adr")
    for i, msg in enumerate(messages):
        ws3.cell(row=i + 2, column=1, value=msg["id"])
        ws3.cell(row=i + 2, column=2, value=msg.get("difficulty", ""))
        ws3.cell(row=i + 2, column=3, value=msg.get("category", ""))
        ws3.cell(row=i + 2, column=4, value=str(msg["is_adr"]))
    ws3.sheet_state = "hidden"

    wb.save(output_path)
    print(f"  Saved: {output_path} ({len(messages)} messages)")


def generate_csv(messages: list, output_path: str):
    """Generate CSV annotation template (fallback if no openpyxl)."""
    import csv
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "is_adr", "drug_name", "symptoms", "patient_id", "realism_score", "notes"])
        for msg in messages:
            writer.writerow([msg["id"], msg["text"], "", "", "", "", "", ""])
    print(f"  Saved: {output_path} ({len(messages)} messages)")


def main():
    ap = argparse.ArgumentParser(description="Generate Annotation Excel Templates")
    ap.add_argument("--n-annotators", type=int, default=5)
    ap.add_argument("--dataset", default="")
    ap.add_argument("--output-dir", default=os.path.join(SCRIPT_DIR, "annotations"))
    ap.add_argument("--format", choices=["excel", "csv"], default="excel")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Load dataset
    dataset = args.dataset
    if not dataset:
        v2 = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")
        v1 = os.path.join(SCRIPT_DIR, "test_dataset.json")
        dataset = v2 if os.path.exists(v2) else v1

    with open(dataset, "r", encoding="utf-8") as f:
        data = json.load(f)
    messages = data["messages"]
    print(f"Loaded {len(messages)} messages from {os.path.basename(dataset)}")

    # Shuffle messages (same seed for all annotators)
    rng = random.Random(args.seed)
    shuffled = list(messages)
    rng.shuffle(shuffled)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Generate files
    annotator_names = [f"药师{chr(65+i)}" for i in range(args.n_annotators)]

    for i, name in enumerate(annotator_names):
        if args.format == "excel":
            path = os.path.join(args.output_dir, f"annotation_{name}.xlsx")
            try:
                generate_excel(shuffled, path, name)
            except ImportError:
                print("  openpyxl not available, falling back to CSV")
                path = os.path.join(args.output_dir, f"annotation_{name}.csv")
                generate_csv(shuffled, path)
        else:
            path = os.path.join(args.output_dir, f"annotation_{name}.csv")
            generate_csv(shuffled, path)

    print(f"\nGenerated {args.n_annotators} annotation files in {args.output_dir}")
    print(f"Each file contains {len(messages)} messages (shuffled, seed={args.seed})")


if __name__ == "__main__":
    main()

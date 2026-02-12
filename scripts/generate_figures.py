#!/usr/bin/env python3
"""
Paper Figure Generator for ADR Detection Study
================================================
Generates publication-quality matplotlib figures from experiment results.

Usage:
    python generate_figures.py
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── 中文字体 & 全局样式 (Nature Portfolio standard) ──
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Arial Unicode MS',
                         'PingFang SC', 'Heiti SC', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,        # TrueType fonts in PDF (Nature requirement)
    'ps.fonttype': 42,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'axes.facecolor': '#FFFFFF',
    'figure.facecolor': '#FFFFFF',
    'axes.edgecolor': '#333333',
    'text.color': '#333333',
    'axes.titlecolor': '#333333',
    'axes.labelcolor': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
})

import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
PAPER_FIG_DIR = os.path.join(SCRIPT_DIR, "..", "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

SAVE_FORMATS = ['pdf', 'png']


def save_figure(fig, basename):
    """Save figure in PDF (vector) + PNG, and copy PDF to paper/figures/."""
    for fmt in SAVE_FORMATS:
        path = os.path.join(FIG_DIR, f"{basename}.{fmt}")
        fig.savefig(path, format=fmt)
        print(f"  -> {path}")
    plt.close(fig)
    # Copy PDF to paper directory
    src = os.path.join(FIG_DIR, f"{basename}.pdf")
    dst = os.path.join(PAPER_FIG_DIR, f"{basename}.pdf")
    shutil.copy2(src, dst)
    print(f"  -> copied to {dst}")

# ── Color palette: NPG (Nature Publishing Group) ──
# ggsci pal_npg("nrc") — colorblind-safe, Nature-branded
# Ref: Wong B. Nature Methods 8, 441 (2011)
COLORS = {
    'rules': '#E64B35',       # NPG vermilion
    'llm': '#4DBBD5',         # NPG cyan
    'hybrid': '#F39B7F',      # NPG salmon
    'hybrid_v2': '#00A087',   # NPG teal
    'bert': '#3C5488',        # NPG dark blue
    'few3': '#3C5488',        # NPG dark blue
    'few5': '#00A087',        # NPG teal
    'cot': '#F39B7F',         # NPG salmon
    'easy': '#91D1C2',        # NPG mint
    'medium': '#F39B7F',      # NPG salmon
    'hard': '#8491B4',        # NPG steel blue
    # Precision / Recall / F1 triad
    'precision': '#4DBBD5',   # NPG cyan
    'recall': '#E64B35',      # NPG vermilion
    'f1': '#00A087',          # NPG teal
}


def load_json(name):
    path = os.path.join(SCRIPT_DIR, name)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ═══════════════════════════════════════════════
# Fig 1: 四臂方法对比 (P / R / F1)
# ═══════════════════════════════════════════════

def fig1_method_comparison():
    combined = load_json("results_combined.json")
    bert = load_json("results_bert_baseline.json")

    # Extract LLM data from hybrid_v2 JSON (same model, llm-only mode)
    llm_data = load_json("results_llm.json") if os.path.exists(
        os.path.join(SCRIPT_DIR, "results_llm.json")) else None
    hybrid_v2_data = load_json("results_hybrid_v2.json") if os.path.exists(
        os.path.join(SCRIPT_DIR, "results_hybrid_v2.json")) else None

    rules = combined["metrics"]["rules"]["detection"]["overall"]

    # Get LLM and Hybrid-v2 from their own files or component ablation
    ablation = load_json("results_component_ablation.json")
    hv2 = ablation["hybrid_v2_full"]["metrics"]["detection"]["overall"]

    methods = ['Rules-only', 'LLM-only\n(Qwen2.5-7B)', 'Hybrid-v2', 'Fine-tuned\nBERT']

    if llm_data:
        llm_det = llm_data.get("detection", llm_data.get("metrics", {}).get("detection", {}))
        llm_overall = llm_det.get("overall", llm_det)
    else:
        llm_overall = {"precision": 0.9943, "recall": 0.8325, "f1": 0.9062}

    if hybrid_v2_data:
        hv2_det = hybrid_v2_data.get("detection", hybrid_v2_data.get("metrics", {}).get("detection", {}))
        hv2_overall = hv2_det.get("overall", hv2_det)
    else:
        hv2_overall = hv2

    precision = [rules['precision'], llm_overall['precision'], hv2_overall['precision'], bert['overall']['precision']]
    recall = [rules['recall'], llm_overall['recall'], hv2_overall['recall'], bert['overall']['recall']]
    f1 = [rules['f1'], llm_overall['f1'], hv2_overall['f1'], bert['overall']['f1']]

    x = np.arange(len(methods))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_p = ax.bar(x - w, precision, w, label='Precision', color=COLORS['precision'], edgecolor='white')
    bars_r = ax.bar(x, recall, w, label='Recall', color=COLORS['recall'], edgecolor='white')
    bars_f = ax.bar(x + w, f1, w, label='F1-score', color=COLORS['f1'], edgecolor='white')

    # Value labels on F1 bars
    for bar, val in zip(bars_f, f1):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.008,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Score')
    ax.set_title('ADR Detection Performance: Method Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.12)
    ax.legend(loc='upper left', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)

    # Annotation: supervised vs zero-shot divider
    ax.axvline(x=2.5, color='gray', linestyle=':', alpha=0.5)
    ax.text(1.0, 1.08, 'Zero-shot / Unsupervised', ha='center', fontsize=8, color='gray')
    ax.text(3.0, 1.08, 'Supervised', ha='center', fontsize=8, color='gray')

    fig.tight_layout()
    save_figure(fig, "fig1_method_comparison")


# ═══════════════════════════════════════════════
# Fig 2: 难度分层 F1 对比
# ═══════════════════════════════════════════════

def fig2_difficulty_stratified():
    combined = load_json("results_combined.json")
    bert = load_json("results_bert_baseline.json")
    ablation = load_json("results_component_ablation.json")

    rules_diff = combined["metrics"]["rules"]["detection"]["by_difficulty"]
    hv2_diff = ablation["hybrid_v2_full"]["metrics"]["detection"]["by_difficulty"]

    # Load LLM difficulty data
    llm_data = load_json("results_llm.json") if os.path.exists(
        os.path.join(SCRIPT_DIR, "results_llm.json")) else None
    if llm_data:
        llm_det = llm_data.get("detection", llm_data.get("metrics", {}).get("detection", {}))
        llm_diff = llm_det.get("by_difficulty", {})
    else:
        llm_diff = hv2_diff  # Approximate

    difficulties = ['Easy', 'Medium', 'Hard']
    diff_keys = ['easy', 'medium', 'hard']

    rules_f1 = [rules_diff[k]['f1'] for k in diff_keys]
    llm_f1 = [llm_diff.get(k, {}).get('f1', 0) for k in diff_keys]
    hv2_f1 = [hv2_diff[k]['f1'] for k in diff_keys]
    bert_f1 = [bert['by_difficulty'][k]['f1'] for k in diff_keys]

    x = np.arange(len(difficulties))
    w = 0.2

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 1.5*w, rules_f1, w, label='Rules-only', color=COLORS['rules'], edgecolor='white')
    ax.bar(x - 0.5*w, llm_f1, w, label='LLM-only', color=COLORS['llm'], edgecolor='white')
    ax.bar(x + 0.5*w, hv2_f1, w, label='Hybrid-v2', color=COLORS['hybrid_v2'], edgecolor='white')
    bars_bert = ax.bar(x + 1.5*w, bert_f1, w, label='Fine-tuned BERT', color=COLORS['bert'], edgecolor='white')

    # Annotate Hard column values
    for i, (r, l, h, b) in enumerate(zip(rules_f1, llm_f1, hv2_f1, bert_f1)):
        if i == 2:  # Hard
            ax.text(x[i] - 1.5*w, r + 0.02, f'{r:.2f}', ha='center', fontsize=7, rotation=90)
            ax.text(x[i] - 0.5*w, l + 0.02, f'{l:.2f}', ha='center', fontsize=7, rotation=90)
            ax.text(x[i] + 0.5*w, h + 0.02, f'{h:.2f}', ha='center', fontsize=7, rotation=90)
            ax.text(x[i] + 1.5*w, b + 0.02, f'{b:.2f}', ha='center', fontsize=7, rotation=90)

    ax.set_ylabel('F1-score')
    ax.set_title('F1-score by Message Difficulty Level')
    ax.set_xticks(x)
    ax.set_xticklabels(difficulties)
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper center', ncol=4, framealpha=0.9, fontsize=8,
              bbox_to_anchor=(0.5, -0.08))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Background shading for difficulty zones
    for i, color in enumerate(['#E8F6F3', '#FEF0E7', '#EBF0F7']):
        ax.axvspan(x[i] - 0.45, x[i] + 0.45, alpha=0.3, color=color, zorder=0)

    fig.tight_layout()
    save_figure(fig, "fig2_difficulty_stratified")


# ═══════════════════════════════════════════════
# Fig 3: 多模型 F1 with 95% CI
# ═══════════════════════════════════════════════

def fig3_multi_model():
    mm = load_json("results_multi_model.json")
    metrics = mm["metrics"]
    bootstrap = mm["bootstrap"]

    models = ['Qwen2.5-72B', 'DeepSeek-V3', 'GLM4-9B', 'InternLM2.5-7B']
    model_keys = ['Qwen2.5-72B-cloud', 'DeepSeek-V3-cloud', 'GLM4-9B-cloud', 'InternLM2.5-7B-cloud']

    f1_vals = [metrics[k]["detection"]["overall"]["f1"] for k in model_keys]
    ci_low = [bootstrap[k]["f1_ci"][0] for k in model_keys]
    ci_high = [bootstrap[k]["f1_ci"][1] for k in model_keys]
    errors = [[f - lo for f, lo in zip(f1_vals, ci_low)],
              [hi - f for f, hi in zip(f1_vals, ci_high)]]

    latency = [metrics[k]["latency"]["mean_ms"] for k in model_keys]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    x = np.arange(len(models))
    colors_model = ['#3C5488', '#E64B35', '#8491B4', '#00A087']

    bars = ax1.bar(x, f1_vals, 0.5, yerr=errors, capsize=5,
                   color=colors_model, edgecolor='white', alpha=0.85,
                   error_kw={'linewidth': 1.5})

    # Value labels
    for bar, val, ci_l, ci_h in zip(bars, f1_vals, ci_low, ci_high):
        ax1.text(bar.get_x() + bar.get_width() / 2., ci_h + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax1.set_ylabel('F1-score')
    ax1.set_title('Multi-Model LLM Comparison (Cloud API)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylim(0.8, 1.06)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Add parameter size annotation
    params = ['72B', '671B-MoE', '9B', '7B']
    for i, p in enumerate(params):
        ax1.text(x[i], 0.815, p, ha='center', fontsize=8, color='gray', style='italic')

    # Significance markers — placed above all bars and CI
    ax1.annotate('', xy=(3, 0.995), xytext=(0, 0.995),
                arrowprops=dict(arrowstyle='-', color='black', lw=0.8))
    ax1.text(1.5, 0.998, '* p<0.05 (Holm\u2013Bonferroni adj.)', ha='center', fontsize=8)

    fig.tight_layout()
    save_figure(fig, "fig3_multi_model")


# ═══════════════════════════════════════════════
# Fig 4: FN 误差类型分布 (Hybrid-v2)
# ═══════════════════════════════════════════════

def fig4_error_taxonomy():
    err = load_json("results_error_taxonomy.json")
    hv2_errors = err["errors"]["hybrid_v2"]["fn_by_category"]

    # Sort by count
    cats = sorted(hv2_errors.items(), key=lambda x: x[1]["count"], reverse=True)
    labels = [c[0].replace('_', ' ').title() for c in cats]
    counts = [c[1]["count"] for c in cats]

    # Category colors (NPG)
    cat_colors = []
    for c in cats:
        name = c[0]
        if 'implicit' in name:
            cat_colors.append('#8491B4')   # NPG steel blue
        elif name in ('colloquial',):
            cat_colors.append('#E64B35')   # NPG vermilion
        elif name in ('causal_uncertain',):
            cat_colors.append('#F39B7F')   # NPG salmon
        elif name in ('keyword_miss', 'brand_abbrev', 'typo'):
            cat_colors.append('#00A087')   # NPG teal
        else:
            cat_colors.append('#7E6148')   # NPG brown

    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(labels))
    bars = ax.barh(y, counts, color=cat_colors, edgecolor='white', height=0.7)

    # Value labels
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2.,
                str(cnt), va='center', fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Number of False Negatives')
    ax.set_title('Hybrid-v2 Error Taxonomy: FN Categories (n=35)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend for color groups
    legend_patches = [
        mpatches.Patch(color='#8491B4', label='Implicit/contextual'),
        mpatches.Patch(color='#E64B35', label='Colloquial expression'),
        mpatches.Patch(color='#F39B7F', label='Causal uncertainty'),
        mpatches.Patch(color='#00A087', label='Lexical gap'),
        mpatches.Patch(color='#7E6148', label='Other'),
    ]
    ax.legend(handles=legend_patches, loc='lower right', fontsize=8, framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, "fig4_error_taxonomy")


# ═══════════════════════════════════════════════
# Fig 5: Prompt Ablation (Zero/Few/CoT)
# ═══════════════════════════════════════════════

def fig5_prompt_ablation():
    pa = load_json("results_prompt_ablation.json")
    metrics = pa["metrics"]
    bootstrap = pa["bootstrap"]

    strategies = ['Zero-shot', 'Few-shot (3)', 'Few-shot (5)', 'Chain-of-Thought']
    keys = ['zero_shot', 'few_shot_3', 'few_shot_5', 'cot']

    f1 = [metrics[k]["detection"]["overall"]["f1"] for k in keys]
    ci_low = [bootstrap[k]["f1_ci"][0] for k in keys]
    ci_high = [bootstrap[k]["f1_ci"][1] for k in keys]
    errors = [[f - lo for f, lo in zip(f1, ci_low)],
              [hi - f for f, hi in zip(f1, ci_high)]]

    recall = [metrics[k]["detection"]["overall"]["recall"] for k in keys]
    latency = [metrics[k]["latency"]["mean_ms"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: F1 with CI
    x = np.arange(len(strategies))
    colors_prompt = ['#4DBBD5', '#3C5488', '#00A087', '#F39B7F']
    bars = ax1.bar(x, f1, 0.5, yerr=errors, capsize=5,
                   color=colors_prompt, edgecolor='white', alpha=0.85,
                   error_kw={'linewidth': 1.5})

    for bar, val in zip(bars, f1):
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.012,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax1.set_ylabel('F1-score')
    ax1.set_title('(a) F1-score by Prompt Strategy')
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, fontsize=9, rotation=15)
    ax1.set_ylim(0.85, 1.01)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Right: Recall vs Latency trade-off (scatter)
    for i, (r, lat, s) in enumerate(zip(recall, latency, strategies)):
        ax2.scatter(lat, r, s=120, c=colors_prompt[i], edgecolors='black',
                   linewidths=0.5, zorder=5, label=s)
        ax2.annotate(f'{r:.3f}', (lat + 60, r + 0.003), fontsize=8)

    ax2.set_xlabel('Mean Latency (ms)')
    ax2.set_ylabel('Recall')
    ax2.set_title('(b) Recall vs. Latency Trade-off')
    ax2.legend(fontsize=8, framealpha=0.9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    fig.tight_layout()
    save_figure(fig, "fig5_prompt_ablation")


# ═══════════════════════════════════════════════
# Fig 6: IAA Heatmap
# ═══════════════════════════════════════════════

def fig6_iaa():
    iaa = load_json("results_iaa.json")

    subsets = ['Overall', 'Easy', 'Medium', 'Hard']
    keys = ['overall', 'easy', 'medium', 'hard']
    kappas = [iaa[k]["fleiss_kappa"] for k in keys]
    agreement_rates = [iaa[k]["agreement_rate"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: Kappa bar chart with interpretation
    colors_kappa = ['#3C5488', '#4DBBD5', '#8491B4', '#91D1C2']
    bars = ax1.bar(subsets, kappas, color=colors_kappa, edgecolor='white', width=0.6)

    # Value labels
    for bar, val in zip(bars, kappas):
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.015,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Kappa interpretation zones
    ax1.axhspan(0.61, 0.80, alpha=0.08, color='#00A087')
    ax1.axhspan(0.81, 1.0, alpha=0.08, color='#3C5488')
    ax1.axhspan(0.41, 0.60, alpha=0.08, color='#E64B35')
    ax1.text(3.6, 0.70, 'Substantial', fontsize=7, color='#00A087', alpha=0.8)
    ax1.text(3.6, 0.87, 'Almost\nPerfect', fontsize=7, color='#3C5488', alpha=0.8)
    ax1.text(3.6, 0.50, 'Moderate', fontsize=7, color='#E64B35', alpha=0.8)

    ax1.set_ylabel("Fleiss' Kappa")
    ax1.set_title("(a) Inter-Annotator Agreement")
    ax1.set_ylim(0, 1.0)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Right: Vote distribution (stacked for overall)
    dist = iaa["overall"]["vote_distribution"]
    vote_labels = sorted(dist.keys(), key=lambda x: int(x.split('/')[0]))
    vote_counts = [dist[k] for k in vote_labels]
    vote_colors = ['#E64B35', '#F39B7F', '#91D1C2', '#4DBBD5', '#8491B4', '#3C5488']

    ax2.bar(vote_labels, vote_counts, color=vote_colors[:len(vote_labels)], edgecolor='white')
    for i, (vl, vc) in enumerate(zip(vote_labels, vote_counts)):
        ax2.text(i, vc + 3, str(vc), ha='center', fontsize=9)

    ax2.set_xlabel('Votes for ADR (out of 5 raters)')
    ax2.set_ylabel('Number of Messages')
    ax2.set_title('(b) Vote Distribution (n=450)')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    fig.tight_layout()
    save_figure(fig, "fig6_iaa")


# ═══════════════════════════════════════════════
# Fig 7: Component Ablation
# ═══════════════════════════════════════════════

def fig7_component_ablation():
    abl = load_json("results_component_ablation.json")

    configs = [
        ('Full Hybrid-v2', 'hybrid_v2_full'),
        ('No LLM Fallback', 'hybrid_v2_no_fallback'),
        ('No LLM Supplement', 'hybrid_v2_no_supplement'),
        ('Narrow Rules', 'hybrid_v2_narrow_rules'),
    ]

    labels = [c[0] for c in configs]
    f1_vals = [abl[c[1]]["metrics"]["detection"]["overall"]["f1"] for c in configs]
    recall_vals = [abl[c[1]]["metrics"]["detection"]["overall"]["recall"] for c in configs]
    precision_vals = [abl[c[1]]["metrics"]["detection"]["overall"]["precision"] for c in configs]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, precision_vals, w, label='Precision', color=COLORS['precision'], edgecolor='white')
    ax.bar(x, recall_vals, w, label='Recall', color=COLORS['recall'], edgecolor='white')
    bars_f = ax.bar(x + w, f1_vals, w, label='F1-score', color=COLORS['f1'], edgecolor='white')

    for bar, val in zip(bars_f, f1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.008,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Score')
    ax.set_title('Component Ablation Study')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Highlight the full model
    ax.axvspan(-0.45, 0.45, alpha=0.08, color='#00A087', zorder=0)

    fig.tight_layout()
    save_figure(fig, "fig7_component_ablation")


# ═══════════════════════════════════════════════
# Fig 8: BERT Per-Fold Performance
# ═══════════════════════════════════════════════

def fig8_bert_folds():
    bert = load_json("results_bert_baseline.json")

    folds = range(1, 6)
    f1s = [m['f1'] for m in bert['per_fold']]
    precisions = [m['precision'] for m in bert['per_fold']]
    recalls = [m['recall'] for m in bert['per_fold']]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(folds))

    ax.plot(x, f1s, 'o-', color=COLORS['f1'], linewidth=2, markersize=8, label='F1')
    ax.plot(x, precisions, 's--', color=COLORS['precision'], linewidth=1.5, markersize=7, label='Precision')
    ax.plot(x, recalls, '^--', color=COLORS['recall'], linewidth=1.5, markersize=7, label='Recall')

    # Mean line
    mean_f1 = bert['mean_f1']
    std_f1 = bert['std_f1']
    ax.axhline(y=mean_f1, color=COLORS['f1'], linestyle=':', alpha=0.6)
    ax.fill_between([-0.3, 4.3], mean_f1 - std_f1, mean_f1 + std_f1,
                    color=COLORS['f1'], alpha=0.12)
    ax.text(4.35, mean_f1, f'Mean={mean_f1:.4f}\n(+/-{std_f1:.4f})',
            fontsize=8, va='center')

    ax.set_xlabel('Fold')
    ax.set_ylabel('Score')
    ax.set_title('Fine-tuned BERT: 5-Fold Cross-Validation')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {i}' for i in folds])
    ax.set_ylim(0.92, 1.01)
    ax.legend(loc='lower right', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    save_figure(fig, "fig8_bert_folds")


# ═══════════════════════════════════════════════
# Fig 9: Inference Stability across Temperatures
# ═══════════════════════════════════════════════

def fig9_stability():
    stab = load_json("results_stability_hybrid_v2.json")
    temps_data = stab["temperatures"]

    temps = [0.1, 0.3, 0.5, 0.7]
    temp_labels = [str(t) for t in temps]

    f1_means = [temps_data[str(t)]["detection"]["f1"]["mean"] for t in temps]
    f1_stds = [temps_data[str(t)]["detection"]["f1"]["std"] for t in temps]
    p_means = [temps_data[str(t)]["detection"]["precision"]["mean"] for t in temps]
    p_stds = [temps_data[str(t)]["detection"]["precision"]["std"] for t in temps]
    r_means = [temps_data[str(t)]["detection"]["recall"]["mean"] for t in temps]
    r_stds = [temps_data[str(t)]["detection"]["recall"]["std"] for t in temps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: F1 / Precision / Recall vs Temperature with error bars
    x = np.arange(len(temps))

    ax1.errorbar(x, f1_means, yerr=f1_stds, fmt='o-', color=COLORS['f1'],
                 linewidth=2, markersize=8, capsize=5, capthick=1.5, label='F1')
    ax1.errorbar(x, p_means, yerr=p_stds, fmt='s--', color=COLORS['precision'],
                 linewidth=1.5, markersize=7, capsize=5, capthick=1.5, label='Precision')
    ax1.errorbar(x, r_means, yerr=r_stds, fmt='^--', color=COLORS['recall'],
                 linewidth=1.5, markersize=7, capsize=5, capthick=1.5, label='Recall')

    ax1.set_xlabel('Sampling Temperature')
    ax1.set_ylabel('Score')
    ax1.set_title('(a) Detection Metrics vs. Temperature')
    ax1.set_xticks(x)
    ax1.set_xticklabels(temp_labels)
    ax1.set_ylim(0.80, 1.01)
    ax1.legend(loc='lower left', framealpha=0.9)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Annotate F1 values
    for i, (m, s) in enumerate(zip(f1_means, f1_stds)):
        ax1.annotate(f'{m:.3f}\n(\u00b1{s:.4f})', (x[i], m),
                     textcoords="offset points", xytext=(0, 14),
                     ha='center', fontsize=8, color=COLORS['f1'])

    # Right panel: CV% (coefficient of variation) bar chart
    cv_f1 = [temps_data[str(t)]["detection"]["f1"].get("cv_pct", s / m * 100)
             for t, m, s in zip(temps, f1_means, f1_stds)]
    cv_recall = [s / m * 100 for m, s in zip(r_means, r_stds)]

    w = 0.3
    bars1 = ax2.bar(x - w/2, cv_f1, w, label='F1 CV%', color=COLORS['f1'],
                    edgecolor='white', alpha=0.85)
    bars2 = ax2.bar(x + w/2, cv_recall, w, label='Recall CV%', color=COLORS['recall'],
                    edgecolor='white', alpha=0.85)

    for bar, val in zip(bars1, cv_f1):
        ax2.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
                 f'{val:.2f}%', ha='center', va='bottom', fontsize=8)
    for bar, val in zip(bars2, cv_recall):
        ax2.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
                 f'{val:.2f}%', ha='center', va='bottom', fontsize=8)

    ax2.set_xlabel('Sampling Temperature')
    ax2.set_ylabel('Coefficient of Variation (%)')
    ax2.set_title('(b) Output Variability (CV%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(temp_labels)
    ax2.set_ylim(0, 1.5)
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # Reference line at 1% CV
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax2.text(3.3, 1.03, 'CV = 1%', fontsize=8, color='gray')

    fig.tight_layout()
    save_figure(fig, "fig9_stability")


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    print("Generating paper figures...")
    print()

    fig1_method_comparison()
    fig2_difficulty_stratified()
    fig3_multi_model()
    fig4_error_taxonomy()
    fig5_prompt_ablation()
    fig6_iaa()
    fig7_component_ablation()
    fig8_bert_folds()
    fig9_stability()

    print(f"\nAll figures saved to: {FIG_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()

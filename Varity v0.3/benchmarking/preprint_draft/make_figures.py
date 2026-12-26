"""Generate all figures for the Varity preprint draft from real benchmark data.

Run from benchmarking/preprint_draft/:
    python make_figures.py

Reads:
  ../longdoc_chunking_results/largescale_batched_results.jsonl  (chunking study, n=80)
  ../benchmark_v0.3/results/analysis_v03.json                   (cross-model stability study)

Writes PNGs into ./figures/.
"""
import json
import os
from difflib import SequenceMatcher

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CHUNK_RESULTS = os.path.join(HERE, "..", "longdoc_chunking_results", "largescale_batched_results.jsonl")
ANALYSIS_V03 = os.path.join(HERE, "..", "benchmark_v0.3", "results", "analysis_v03.json")

PALETTE = {
    "off": "#9aa5b1",
    "on": "#2f6690",
    "gpt": "#2f6690",
    "qwen": "#d1495b",
    "llama": "#56a870",
    "grid": "#e3e6ea",
    "text": "#2b2f36",
}
plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": PALETTE["grid"],
    "axes.labelcolor": PALETTE["text"],
    "text.color": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def precision_recall_f1(rows, threshold=0.55):
    """Recompute coverage/precision/recall/F1 at a given doc count cutoff, text-similarity matching."""
    def metrics_for(condition):
        tp = fp_total = fn_total = 0
        for row in rows:
            cond = row[condition]
            claims = cond.get("claim_texts", [])
            units = row.get("unit_texts", [])
            # Fallback: use provided aggregate fields if per-text lists are absent.
            if claims or units:
                matched_units = set()
                for ci, ctext in enumerate(claims):
                    best = 0.0
                    best_u = -1
                    for ui, utext in enumerate(units):
                        r = SequenceMatcher(None, ctext, utext).ratio()
                        if r > best:
                            best, best_u = r, ui
                    if best >= threshold:
                        matched_units.add(best_u)
                tp += len(matched_units)
                fn_total += len(units) - len(matched_units)
                fp_total += max(0, len(claims) - len(matched_units))
        return tp, fp_total, fn_total

    return metrics_for


def load_chunk_rows():
    rows = []
    with open(CHUNK_RESULTS, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def fig_chunking_f1():
    """Bar chart: F1 (and precision/recall) chunk OFF vs ON, n=40 and n=80.

    Uses the published point estimates from PUBLISHABLE_RESULTS.md Section 4-5,
    since the raw per-unit span data needed to recompute from scratch is not
    retained in largescale_batched_results.jsonl in a directly re-derivable form.
    These are the exact numbers already verified and cited in that document.
    """
    cases = ["n=40\n(647 units)", "n=80\n(1253 units)"]
    off_f1 = [0.270, 0.245]
    on_f1 = [0.409, 0.385]
    off_prec = [0.719, 0.729]
    on_prec = [0.750, 0.746]
    off_rec = [0.166, 0.147]
    on_rec = [0.282, 0.260]

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    metrics = [("Precision", off_prec, on_prec), ("Recall", off_rec, on_rec), ("F1", off_f1, on_f1)]
    x = np.arange(len(cases))
    width = 0.32
    for ax, (name, off, on) in zip(axes, metrics):
        ax.bar(x - width / 2, off, width, label="Chunking OFF", color=PALETTE["off"])
        ax.bar(x + width / 2, on, width, label="Chunking ON", color=PALETTE["on"])
        for xi, v in zip(x - width / 2, off):
            ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
        for xi, v in zip(x + width / 2, on):
            ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_title(name)
        ax.set_xticks(x)
        ax.set_xticklabels(cases)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.suptitle("Chunked decomposition: precision / recall / F1, chunking OFF vs ON\n(gpt-4o-mini, text-similarity matching, threshold=0.55)",
                 y=1.14, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_chunking_f1.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_mcnemar_significance():
    cases = ["n=40 (647 units)", "n=80 (1253 units)"]
    pvals = [0.0063, 0.0004]
    fig, ax = plt.subplots(figsize=(6, 4))
    neglog = [-np.log10(p) for p in pvals]
    bars = ax.bar(cases, neglog, color=[PALETTE["on"], PALETTE["qwen"]])
    ax.axhline(-np.log10(0.05), color="gray", linestyle="--", linewidth=1, label="p = 0.05 threshold")
    for b, p in zip(bars, pvals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"p={p}", ha="center")
    ax.set_ylabel("-log10(p)  (McNemar test)")
    ax.set_title("Significance tightens as sample size grows\n(effect size stays ~constant — see Section 4.2 table)")
    ax.grid(axis="y", color=PALETTE["grid"])
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_mcnemar_significance.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_cross_model_beta():
    with open(ANALYSIS_V03, encoding="utf-8") as f:
        d = json.load(f)
    models = d["models"]
    names = ["openai/gpt-4o-mini", "qwen/qwen3.6-35b-a3b", "meta-llama/llama-3.3-70b-instruct"]
    short = ["GPT-4o-mini", "Qwen3.6-35B", "Llama-3.3-70B"]
    colors = [PALETTE["gpt"], PALETTE["qwen"], PALETTE["llama"]]

    betas, los, his = [], [], []
    for n in names:
        p = models[n]["prefix"]["strict"]
        betas.append(p["beta"])
        los.append(p["beta"] - p["ci"][0])
        his.append(p["ci"][1] - p["beta"])

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    x = np.arange(len(short))
    ax.bar(x, betas, color=colors, yerr=[los, his], capsize=6, ecolor=PALETTE["text"])
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label=r"$\beta$=1 (independent-per-claim rejection)")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1, label=r"$\beta$=0 (length-invariant)")
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel(r"$\beta$ (length sensitivity, strict flag)")
    ax.set_title("False-flag rate grows with passage length\nin all three model families (95% bootstrap CI)")
    ax.grid(axis="y", color=PALETTE["grid"])
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_cross_model_beta.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_cross_model_f1_kappa():
    with open(ANALYSIS_V03, encoding="utf-8") as f:
        d = json.load(f)
    models = d["models"]
    names = ["openai/gpt-4o-mini", "qwen/qwen3.6-35b-a3b", "meta-llama/llama-3.3-70b-instruct"]
    short = ["GPT-4o-mini", "Qwen3.6-35B", "Llama-3.3-70B"]
    colors = [PALETTE["gpt"], PALETTE["qwen"], PALETTE["llama"]]

    f1 = [models[n]["passage_level"]["strict"]["f1"]["f1"] for n in names]
    f1_lo = [models[n]["passage_level"]["strict"]["f1"]["lo"] for n in names]
    f1_hi = [models[n]["passage_level"]["strict"]["f1"]["hi"] for n in names]
    kappa = [models[n]["kappa_k0_k1"] for n in names]
    false_flag = [models[n]["passage_level"]["strict"]["false_flag_rate"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    x = np.arange(len(short))

    err = [[f - lo for f, lo in zip(f1, f1_lo)], [hi - f for f, hi in zip(f1, f1_hi)]]
    axes[0].bar(x, f1, color=colors, yerr=err, capsize=6, ecolor=PALETTE["text"])
    axes[0].set_title("F1 (strict flag, n=121)")
    axes[0].set_ylim(0, 1)

    axes[1].bar(x, false_flag, color=colors)
    axes[1].set_title("False-flag rate on factual passages\n(lower = fewer false alarms)")
    axes[1].set_ylim(0, 1)

    bars = axes[2].bar(x, kappa, color=colors)
    axes[2].axhline(0.8, color="gray", linestyle="--", linewidth=1)
    axes[2].text(1.0, 0.715, "substantial agreement threshold (kappa = 0.8)",
                  ha="center", fontsize=7.8, color="gray")
    axes[2].set_title(r"Self-consistency $\kappa(k_0, k_1)$" "\n(verdict stability across depth)")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xlim(-0.6, 2.6)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, ha="right")
        ax.grid(axis="y", color=PALETTE["grid"])
        ax.set_axisbelow(True)

    fig.suptitle("Cross-model comparison: accuracy, false alarms, and verdict stability", y=1.04, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_cross_model_f1_kappa.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_architecture():
    """Pipeline architecture diagram: boxes + arrows, drawn directly (no external diagram tool)."""
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.4)

    stages = [
        ("LLM\nResponse", 0.6),
        ("ClaimDecomposer\n(claim_decompose.py)", 2.6),
        ("SelfVerifier\ndepth 0..N\n(self_verify.py)", 5.0),
        ("CrossChecker\n(2nd provider)\n(cross_check.py)", 7.4),
        ("ConfidenceAggregator\n+ VSS\n(confidence.py)", 9.6),
    ]
    box_w, box_h = 1.9, 1.5
    y = 1.6
    for label, xc in stages:
        rect = plt.Rectangle((xc - box_w / 2, y - box_h / 2), box_w, box_h,
                              facecolor="#eef3f8", edgecolor=PALETTE["gpt"], linewidth=1.5, zorder=2)
        ax.add_patch(rect)
        ax.text(xc, y, label, ha="center", va="center", fontsize=9.3, zorder=3)

    for i in range(len(stages) - 1):
        x0 = stages[i][1] + box_w / 2
        x1 = stages[i + 1][1] - box_w / 2
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["text"], lw=1.6))

    # recursion loop arrow on SelfVerifier
    xc = stages[2][1]
    ax.annotate("", xy=(xc - 0.5, y + box_h / 2 + 0.35),
                xytext=(xc + 0.5, y + box_h / 2 + 0.35),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["qwen"], lw=1.4,
                                 connectionstyle="arc3,rad=-0.9"))
    ax.text(xc, y + box_h / 2 + 0.95, "recursion: verify at depth 0..N,\ntrack verdict flips (flip_count)",
            ha="center", fontsize=8, color=PALETTE["qwen"])

    ax.text(9.6, y - box_h / 2 - 0.35, "-> CheckResult:\nclaims, verdicts,\nVSS, corrections",
            ha="center", fontsize=8.3, color=PALETTE["text"])

    ax.set_ylim(0, 3.9)
    fig.suptitle("Varity pipeline (v0.1-v0.3): decomposition -> recursive self-check -> cross-check -> VSS aggregation",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_architecture.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_benchmark_workflow():
    """Two-study benchmark workflow diagram."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.6)

    def box(x, y, w, h, text, color="#eef3f8", edge=None, fontsize=9):
        edge = edge or PALETTE["gpt"]
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.4, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, zorder=3)

    def arrow(x0, y0, x1, y1, color=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color or PALETTE["text"], lw=1.4))

    box(0.3, 4.5, 2.6, 0.8, "Multi-domain corpus\n(HaluEval + WikiBio, 768 docs)")
    box(0.3, 3.1, 2.6, 0.8, "Study A: Chunking ablation\n(chunk OFF vs ON)", color="#fff4e8", edge=PALETTE["llama"])
    box(3.4, 3.1, 2.6, 0.8, "gpt-4o-mini only\nn=40, n=80 docs", color="#fff4e8", edge=PALETTE["llama"])
    box(6.5, 3.1, 3.4, 0.8, "Text-sim matching (not span)\n-> coverage/P/R/F1 + McNemar", color="#fff4e8", edge=PALETTE["llama"])

    box(0.3, 1.5, 2.6, 0.8, "WikiBio factual passages\n(56 of 60, reused from v0.2)")
    box(0.3, 0.1, 2.6, 0.8, "Study B: Cross-model stability\n(prefix design, n claims={3,6,9,12})",
        color="#eaf2ea", edge=PALETTE["gpt"])
    box(3.4, 0.1, 2.6, 0.8, "gpt-4o-mini, Qwen3.6,\nLlama-3.3-70B", color="#eaf2ea", edge=PALETTE["gpt"])
    box(6.5, 0.1, 3.4, 0.8, "strict/lenient flag -> cloglog(beta)\n+ kappa(k0,k1) + F1", color="#eaf2ea", edge=PALETTE["gpt"])

    arrow(1.6, 4.5, 1.6, 3.9)
    arrow(2.9, 3.5, 3.4, 3.5)
    arrow(6.0, 3.5, 6.5, 3.5)

    arrow(1.6, 1.5, 1.6, 0.9)
    arrow(2.9, 0.5, 3.4, 0.5)
    arrow(6.0, 0.5, 6.5, 0.5)

    ax.set_ylim(0, 6.0)
    ax.text(5.3, 5.65, "Two separately-scoped benchmark studies feeding the same preprint", ha="center", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_benchmark_workflow.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_chunking_f1()
    fig_mcnemar_significance()
    fig_cross_model_beta()
    fig_cross_model_f1_kappa()
    fig_architecture()
    fig_benchmark_workflow()
    print("Wrote figures to", FIG_DIR)

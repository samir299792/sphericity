#!/usr/bin/env python3
"""
GlobalCAP chart generator
=========================
Reads results.csv (produced by run_benchmark.py) and generates three
presentation-ready charts:

  1. globalcap_by_category.png  - grouped bar: SpheriCity vs plain GPT, per category
  2. globalcap_grounding.png    - citation rate & abstention rate contrast
  3. globalcap_overall.png      - single overall-score bar with the headline numbers

Usage:
  python make_charts.py --results results.csv

Requires matplotlib:  pip install matplotlib
"""

import argparse, csv, math
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # no display needed; write files
import matplotlib.pyplot as plt

# ---- palette (colorblind-friendly, print-safe) ----
SPHERICITY = "#1f6f54"   # deep green (matches your slide accent)
PLAIN_GPT  = "#c25b3a"   # muted terracotta
GRID       = "#d9d9d9"
TEXT       = "#222222"

CATEGORIES = ["counting", "extremum", "sorting", "synthesis"]
CAT_LABELS = ["Counting", "Extremum", "Sorting", "Synthesis"]


def load(results_path):
    rows = list(csv.DictReader(open(results_path)))
    def num(x):
        try: return float(x)
        except: return None
    for r in rows:
        r["score"] = num(r.get("score"))
        r["cited"] = str(r.get("cited")).strip().lower() == "true"
        r["abstained"] = str(r.get("abstained")).strip().lower() == "true"
    return rows


def mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else float("nan")


def by_category(rows, system):
    return [mean([r["score"] for r in rows
                  if r["category"] == c and r["system"] == system])
            for c in CATEGORIES]


def style_ax(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=TEXT)


# --------------------------------------------------------------------------
# CHART 1: per-category grouped bars
# --------------------------------------------------------------------------
def chart_by_category(rows, out):
    sph = by_category(rows, "sphericity")
    gpt = by_category(rows, "plain_gpt")
    x = range(len(CATEGORIES)); w = 0.38

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    b1 = ax.bar([i - w/2 for i in x], sph, w, label="SpheriCity (vector-RAG)", color=SPHERICITY)
    b2 = ax.bar([i + w/2 for i in x], gpt, w, label="Plain GPT-4o-mini", color=PLAIN_GPT)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if not math.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=9, color=TEXT)

    ax.set_xticks(list(x)); ax.set_xticklabels(CAT_LABELS, fontsize=11, color=TEXT)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Mean score (higher = better)", fontsize=10, color=TEXT)
    ax.set_title("GlobalCAP: score by task category", fontsize=13, fontweight="bold", color=TEXT, pad=12)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    style_ax(ax)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------
# CHART 2: grounding contrast (citation rate + abstention rate)
# --------------------------------------------------------------------------
def chart_grounding(rows, out):
    def rate(system, key):
        sub = [r for r in rows if r["system"] == system]
        return 100 * sum(1 for r in sub if r[key]) / len(sub) if sub else 0

    metrics = ["Cited a report", "Abstained /\n\"I don't know\""]
    sph = [rate("sphericity", "cited"), rate("sphericity", "abstained")]
    gpt = [rate("plain_gpt", "cited"), rate("plain_gpt", "abstained")]
    x = range(len(metrics)); w = 0.38

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    b1 = ax.bar([i - w/2 for i in x], sph, w, label="SpheriCity", color=SPHERICITY)
    b2 = ax.bar([i + w/2 for i in x], gpt, w, label="Plain GPT-4o-mini", color=PLAIN_GPT)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=10, color=TEXT)

    ax.set_xticks(list(x)); ax.set_xticklabels(metrics, fontsize=11, color=TEXT)
    ax.set_ylim(0, 108); ax.set_ylabel("% of questions", fontsize=10, color=TEXT)
    ax.set_title("Grounding: SpheriCity cites, GPT abstains", fontsize=13,
                 fontweight="bold", color=TEXT, pad=12)
    ax.legend(frameon=False, fontsize=10, loc="upper center")
    style_ax(ax)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------
# CHART 3: overall headline
# --------------------------------------------------------------------------
def chart_overall(rows, out):
    sph = mean([r["score"] for r in rows if r["system"] == "sphericity"])
    gpt = mean([r["score"] for r in rows if r["system"] == "plain_gpt"])

    fig, ax = plt.subplots(figsize=(5.5, 4.4), dpi=150)
    bars = ax.bar(["SpheriCity\n(vector-RAG)", "Plain\nGPT-4o-mini"], [sph, gpt],
                  color=[SPHERICITY, PLAIN_GPT], width=0.6)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}",
                ha="center", va="bottom", fontsize=13, fontweight="bold", color=TEXT)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Overall mean score", fontsize=10, color=TEXT)
    ax.set_title("GlobalCAP: overall score", fontsize=13, fontweight="bold", color=TEXT, pad=12)
    style_ax(ax)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.csv")
    args = ap.parse_args()
    rows = load(args.results)
    chart_by_category(rows, "globalcap_by_category.png")
    chart_grounding(rows, "globalcap_grounding.png")
    chart_overall(rows, "globalcap_overall.png")
    print("\nDone. Three PNGs written next to results.csv.")
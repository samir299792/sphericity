#!/usr/bin/env python3
"""
GlobalCAP factual-categories chart (v0.3 run, 25 questions).
Charts ONLY the objectively-scored categories (counting, extremum, sorting) —
these use exact-match / rank-correlation vs verified gold answers, no LLM judge,
so they are the credible quantitative results. Synthesis is handled separately
via RAGAS.

Values are the category means from the benchmark run. Edit MEANS if you re-run.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPHERICITY = "#1f6f54"; PLAIN_GPT = "#c25b3a"
GRID = "#d9d9d9"; TEXT = "#222222"; PAPER = "#F3F1E9"

# category means from the 25-question run (factual categories only)
CATS   = ["Counting", "Extremum", "Sorting"]
SPH    = [0.667, 0.667, 0.583]
GPT    = [0.333, 0.000, 0.483]

def style(ax):
    ax.set_axisbelow(True); ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=TEXT)

# ---- chart 1: factual categories ----
x = range(len(CATS)); w = 0.38
fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
b1 = ax.bar([i-w/2 for i in x], SPH, w, label="SpheriCity (vector-RAG)", color=SPHERICITY)
b2 = ax.bar([i+w/2 for i in x], GPT, w, label="Plain GPT-4o-mini", color=PLAIN_GPT)
for bars in (b1,b2):
    for bar in bars:
        h=bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=10, color=TEXT)
ax.set_xticks(list(x)); ax.set_xticklabels(CATS, fontsize=11, color=TEXT)
ax.set_ylim(0,1.05); ax.set_ylabel("Mean score (higher = better)", fontsize=10, color=TEXT)
ax.set_title("GlobalCAP: objective categories (25-question set)", fontsize=13, fontweight="bold", color=TEXT, pad=12)
ax.legend(frameon=False, fontsize=10, loc="upper right")
style(ax); fig.tight_layout(); fig.savefig("globalcap_factual.png", bbox_inches="tight", facecolor=PAPER)
print("wrote globalcap_factual.png")

# ---- chart 2: grounding (citation + abstention), whole 25-question run ----
metrics = ["Cited a source", "Abstained /\n\"I don't know\""]
sph_g = [100.0, 12.0]; gpt_g = [0.0, 40.0]
x = range(len(metrics))
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
b1 = ax.bar([i-w/2 for i in x], sph_g, w, label="SpheriCity", color=SPHERICITY)
b2 = ax.bar([i+w/2 for i in x], gpt_g, w, label="Plain GPT-4o-mini", color=PLAIN_GPT)
for bars in (b1,b2):
    for bar in bars:
        h=bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, h+1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=10, color=TEXT)
ax.set_xticks(list(x)); ax.set_xticklabels(metrics, fontsize=11, color=TEXT)
ax.set_ylim(0,108); ax.set_ylabel("% of questions", fontsize=10, color=TEXT)
ax.set_title("Grounding across all 25 questions", fontsize=13, fontweight="bold", color=TEXT, pad=12)
ax.legend(frameon=False, fontsize=10, loc="upper center")
style(ax); fig.tight_layout(); fig.savefig("globalcap_grounding_v3.png", bbox_inches="tight", facecolor=PAPER)
print("wrote globalcap_grounding_v3.png")
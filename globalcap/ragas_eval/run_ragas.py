#!/usr/bin/env python3
"""
GlobalCAP — RAGAS evaluation (reference-free)
=============================================
Scores the SYNTHESIS questions with two reference-free RAGAS metrics:
  - faithfulness      : are the answer's claims supported by the retrieved context?
                        (only meaningful for SpheriCity, which HAS retrieved context)
  - answer_relevancy  : does the answer actually address the question?
                        (well-defined for BOTH systems)

Why reference-free: these metrics do NOT use the gold answers, so the (currently
un-humanized) synthesis gold drafts cannot contaminate the result. Faithfulness
measures grounding against retrieved chunks; relevancy measures on-topic-ness
against the question.

IMPORTANT interpretation:
  - Plain GPT has NO retrieved context, so its faithfulness is not well-defined.
    We report it as N/A rather than forcing a misleading ~0. Answer relevancy IS
    reported for both systems (head-to-head).

Input : results.csv produced by run_benchmark.py (must contain the synthesis rows
        with columns: category, system, question, answer, contexts)
Output: prints a comparison table and writes ragas_results.csv

Run in the ISOLATED venv:
  source .venv-ragas/bin/activate
  python run_ragas.py --results results.csv
"""

import argparse, csv, os, sys

# optional .env loading (same key the app uses)
try:
    from dotenv import load_dotenv
    load_dotenv()
    load_dotenv(os.path.join("..", ".env"))  # if run from ragas_eval/, app .env is one up
except Exception:
    pass


def load_synthesis_rows(path):
    """Return {system: [ {question, answer, contexts[list]}, ... ]} for synthesis only."""
    by_system = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("category") != "synthesis":
                continue
            sysname = r.get("system", "unknown")
            # Prefer full chunk text (contexts_full, delimiter ||||) for faithfulness;
            # fall back to short labels (contexts, delimiter ||) for older CSVs.
            full = (r.get("contexts_full") or "").strip()
            if full:
                contexts = [c.strip() for c in full.split("||||") if c.strip()]
            else:
                ctx_raw = (r.get("contexts") or "").strip()
                contexts = [c.strip() for c in ctx_raw.split("||") if c.strip()]
            # RAGAS needs at least one context string; use a placeholder if empty
            if not contexts:
                contexts = ["(no retrieved context — this system does not use retrieval)"]
            by_system.setdefault(sysname, []).append({
                "question": r.get("question", ""),
                "answer": r.get("answer", ""),
                "contexts": contexts,
            })
    return by_system


def score_system(rows, metrics):
    """Run RAGAS on one system's rows. Returns (dict of metric->mean, per-row df)."""
    from datasets import Dataset
    from ragas import evaluate

    ds = Dataset.from_dict({
        "question": [r["question"] for r in rows],
        "answer":   [r["answer"] for r in rows],
        "contexts": [r["contexts"] for r in rows],
    })
    result = evaluate(ds, metrics=metrics)
    out = {}
    per_row = None
    try:
        df = result.to_pandas()
        per_row = df
        for m in metrics:
            name = m.name if hasattr(m, "name") else str(m)
            if name in df.columns:
                out[name] = round(float(df[name].mean(skipna=True)), 3)
    except Exception:
        for k, v in dict(result).items():
            try:
                out[k] = round(float(v), 3)
            except Exception:
                pass
    return out, per_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--out", default="ragas_results.csv")
    args = ap.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set (RAGAS needs it for its LLM/embedding calls).",
              file=sys.stderr)
        sys.exit(1)

    # import metrics here so a missing install fails with a clear message
    try:
        from ragas.metrics import faithfulness, answer_relevancy
    except Exception as e:
        print(f"ERROR importing ragas: {e}\nDid you run setup_ragas.sh and activate .venv-ragas?",
              file=sys.stderr)
        sys.exit(1)

    by_system = load_synthesis_rows(args.results)
    if not by_system:
        print("No synthesis rows found in", args.results, file=sys.stderr)
        sys.exit(1)

    print(f"\nLoaded synthesis rows: " +
          ", ".join(f"{k}={len(v)}" for k, v in by_system.items()))

    all_scores = {}
    for sysname, rows in by_system.items():
        print(f"\n==> Scoring '{sysname}' ({len(rows)} synthesis questions) with RAGAS...")
        # For plain GPT (no real context), faithfulness is not meaningful.
        # We still compute answer_relevancy for both; faithfulness only where context exists.
        has_real_context = any(
            not r["contexts"][0].startswith("(no retrieved context")
            for r in rows
        )
        metrics = [answer_relevancy] + ([faithfulness] if has_real_context else [])
        scores, per_row = score_system(rows, metrics)
        if not has_real_context:
            scores["faithfulness"] = "N/A (no retrieval context)"
        all_scores[sysname] = scores

        # per-question faithfulness breakdown for the retrieval system
        if has_real_context and per_row is not None and "faithfulness" in per_row.columns:
            print(f"    per-question faithfulness for '{sysname}':")
            for i, (q, fscore) in enumerate(zip(per_row["question"], per_row["faithfulness"]), 1):
                print(f"      {i}. {round(float(fscore),3) if fscore==fscore else 'nan'}  {str(q)[:60]}")

    # ---- print comparison ----
    print("\n" + "=" * 56)
    print("RAGAS RESULTS — synthesis questions (reference-free)")
    print("=" * 56)
    print(f"{'metric':<20} {'SpheriCity':>16} {'plain GPT':>16}")
    print("-" * 56)
    for metric in ["answer_relevancy", "faithfulness"]:
        s = all_scores.get("sphericity", {}).get(metric, "-")
        g = all_scores.get("plain_gpt", {}).get(metric, "-")
        print(f"{metric:<20} {str(s):>16} {str(g):>16}")
    print("=" * 56)
    print("Note: faithfulness measures grounding against retrieved context;")
    print("it applies to the retrieval system only. answer_relevancy is head-to-head.")

    # ---- write csv ----
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "metric", "score"])
        for sysname, scores in all_scores.items():
            for metric, val in scores.items():
                w.writerow([sysname, metric, val])
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
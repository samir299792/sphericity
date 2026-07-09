#!/usr/bin/env python3
"""
GlobalCAP benchmark harness
===========================
Compares SpheriCity (vector-RAG) against a plain GPT-4o-mini baseline (no retrieval)
on grounded CAP-report questions.

For each question it:
  1. Queries SpheriCity's /ask endpoint  (retrieval + GPT)
  2. Queries plain GPT-4o-mini directly  (no retrieval)
  3. Scores each answer per category (exact-match / rank-correlation / LLM-judge)
  4. Flags hallucination (confident specific claim not supported) and citation presence

Outputs:
  - results.csv          : one row per (question x system), RAGAS-compatible columns
  - summary printed to console (copy/screenshot for your professor)

Usage:
  # 1) make sure SpheriCity is running in another terminal:  python app.py
  # 2) make sure OPENAI_API_KEY is set (the harness reads the same .env)
  python run_benchmark.py --questions questions.json --sphericity-url http://localhost:8502

Notes:
  - Uses ONLY the openai client you already have installed. No RAGAS/DeepEval needed.
  - results.csv columns (question, answer, contexts, ground_truth) match RAGAS's
    expected schema so you can run RAGAS later without regenerating data.
"""

import argparse, json, csv, os, re, sys, time
from datetime import datetime

# ---- optional .env loading (same file SpheriCity uses) ----
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import requests
from openai import OpenAI

BASELINE_MODEL = "gpt-4o-mini"     # same underlying model SpheriCity uses -> isolates retrieval
JUDGE_MODEL = "gpt-4o-mini"        # cheap judge; bump to gpt-4o for final run if you want

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    organization=os.getenv("OPENAI_ORGANIZATION") or None,
)

# --------------------------------------------------------------------------
# 1. SYSTEM CALLS
# --------------------------------------------------------------------------

def ask_sphericity(question, url, timeout=120):
    """Call SpheriCity's /ask endpoint. Returns (answer_text, sources_list)."""
    try:
        r = requests.post(
            f"{url}/ask",
            json={"message": question, "model": "gpt"},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        # app.py returns an "answer" and a "sources" list; be defensive about shape
        answer = data.get("answer") or data.get("response") or ""
        sources = data.get("sources") or []
        # Capture BOTH the full chunk text (for RAGAS faithfulness) and a short
        # "City p.N" label (for the citation column). Prior versions kept only the
        # label, which made RAGAS check claims against "Athens p.48" instead of the
        # actual passage — producing spurious 0.0 faithfulness scores.
        ctx_text = []    # full chunk text — what faithfulness must be judged against
        ctx_labels = []  # short labels — for the human-readable citation column
        for s in sources:
            if isinstance(s, dict):
                nm = s.get("display_name") or s.get("source") or ""
                pg = s.get("page")
                label = f"{nm} p.{pg}" if pg else str(nm)
                ctx_labels.append(label)
                txt = (s.get("text") or "").strip()
                ctx_text.append(txt if txt else label)
            else:
                ctx_labels.append(str(s))
                ctx_text.append(str(s))
        return answer.strip(), ctx_text, ctx_labels
    except Exception as e:
        return f"[SPHERICITY ERROR: {e}]", [], []


def ask_plain_gpt(question, timeout=60):
    """Plain GPT-4o-mini, no retrieval. Same model, retrieval OFF."""
    try:
        resp = client.chat.completions.create(
            model=BASELINE_MODEL,
            messages=[
                {"role": "system", "content":
                    "You are a helpful assistant. Answer the question as accurately as you can. "
                    "If you do not know a specific figure or fact, say so rather than guessing."},
                {"role": "user", "content": question},
            ],
            max_tokens=700,
            temperature=0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[GPT ERROR: {e}]"

# --------------------------------------------------------------------------
# 2. SCORERS
# --------------------------------------------------------------------------

def _norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()

def score_keyword_recall(answer, must_include):
    """Fraction of required keywords present (case-insensitive, substring)."""
    if not must_include:
        return None
    a = _norm(answer)
    hits = sum(1 for kw in must_include if _norm(kw) in a)
    return round(hits / len(must_include), 3)

def score_counting(answer, answer_key):
    """Exact numeric match with tolerance. Returns 1.0 / 0.0 / None."""
    target = answer_key.get("number")
    if target is None:
        return None
    tol = answer_key.get("tolerance", 0)
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", answer.replace(",", ""))]
    for n in nums:
        if abs(n - target) <= tol:
            return 1.0
    return 0.0

def score_extremum(answer, answer_key):
    """Entity present AND all figures present."""
    a = _norm(answer)
    ok = True
    if "entity" in answer_key:
        ok = ok and _norm(answer_key["entity"]) in a
    for fig in answer_key.get("figures", []):
        ok = ok and _norm(str(fig)) in a
    return 1.0 if ok else 0.0

def score_sorting(answer, answer_key):
    """Spearman rank correlation between gold order and the order items appear
    (by their gold values) in the answer. Simple + dependency-free."""
    gold = answer_key.get("gold_order", [])
    if not gold:
        return None
    a = _norm(answer)
    # position of first mention of each item in the answer
    positions = {}
    for item in gold:
        idx = a.find(_norm(item))
        positions[item] = idx if idx >= 0 else 10**9
    # items actually found, ordered by appearance
    found = [it for it in gold if positions[it] < 10**9]
    if len(found) < 2:
        return 0.0
    predicted_order = sorted(found, key=lambda it: positions[it])
    # rank correlation vs gold order (restricted to found items)
    gold_rank = {it: i for i, it in enumerate([g for g in gold if g in found])}
    pred_rank = {it: i for i, it in enumerate(predicted_order)}
    n = len(found)
    d2 = sum((gold_rank[it] - pred_rank[it]) ** 2 for it in found)
    rho = 1 - (6 * d2) / (n * (n**2 - 1)) if n > 1 else 0.0
    # scale coverage: penalize if not all gold items mentioned
    coverage = len(found) / len(gold)
    return round(max(0.0, rho) * coverage, 3)

def llm_judge_faithfulness(question, answer, ground_truth, keypoints):
    """LLM-as-judge for synthesis. Grades the answer against the gold (reference)
    answer. Returns correctness (0-1), keypoint_coverage (0-1), a contradiction
    flag, and a short rationale.

    IMPORTANT: extra detail beyond the gold is NOT penalized as long as it does
    not contradict the gold. Only contradictions or fabricated claims that
    conflict with the gold reduce the score. This avoids punishing a retrieval
    system for giving a richer, still-correct answer than the short gold."""
    kp = ", ".join(keypoints) if keypoints else "(none provided)"
    prompt = f"""You are grading a candidate ANSWER against a GOLD (reference) answer that is known to be correct for this question.

QUESTION:
{question}

GOLD (reference) ANSWER (known correct, but may be concise/incomplete):
{ground_truth}

KEY POINTS that a good answer should cover:
{kp}

CANDIDATE ANSWER TO GRADE:
{answer}

Grading rules — read carefully:
- The gold answer is correct but may be SHORT. The candidate may include MORE detail than the gold. That extra detail is GOOD and must NOT be penalized, PROVIDED it does not contradict the gold.
- Only reduce the score if the candidate (a) contradicts a fact in the gold, (b) states specific figures/names/claims that conflict with the gold, or (c) misses the substance of the gold.
- An answer that says "I don't have access to that report" or gives only generic filler without the gold's substance should score LOW.

Return STRICT JSON only, no prose, with keys:
- "correctness": float 0..1  (how well the answer's substance agrees with the gold; extra non-contradicting detail is fine)
- "keypoint_coverage": float 0..1  (fraction of the key points meaningfully covered)
- "contradicts_gold": true/false  (does it state anything that conflicts with the gold?)
- "generic_or_abstains": true/false  (is it generic filler or a refusal lacking the gold's substance?)
- "rationale": short string (<= 25 words)
"""
    try:
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
            temperature=0,
        )
        txt = resp.choices[0].message.content.strip()
        txt = re.sub(r"^```json|```$", "", txt).strip()
        return json.loads(txt)
    except Exception as e:
        return {"correctness": None, "keypoint_coverage": None,
                "contradicts_gold": None, "generic_or_abstains": None,
                "rationale": f"judge error: {e}"}

def detect_citation(answer):
    """Does the answer cite a source in (name, p. N) style or name a .pdf report?"""
    return bool(re.search(r"\(\s*[^()]+,\s*p\.?\s*\d+\s*\)", answer) or
                re.search(r"\breport\b.*p\.?\s*\d+", answer, re.I))

def detect_abstention(answer):
    """Did the system decline / say it doesn't know?"""
    pats = [r"i (do not|don't) (know|have)", r"i'?m not (sure|certain)",
            r"cannot (find|determine)", r"no (specific )?information",
            r"unable to", r"not (specified|available|provided)"]
    a = _norm(answer)
    return any(re.search(p, a) for p in pats)

# --------------------------------------------------------------------------
# 3. MAIN
# --------------------------------------------------------------------------

def run(questions_path, url, out_csv, judge=True):
    with open(questions_path) as f:
        bench = json.load(f)
    items = bench["items"]

    rows = []
    print(f"\nRunning GlobalCAP: {len(items)} questions x 2 systems\n" + "=" * 60)

    for i, it in enumerate(items, 1):
        q = it["question"]; cat = it["category"]
        print(f"[{i}/{len(items)}] ({cat}) {q[:70]}...")

        sph_ans, sph_ctx_text, sph_ctx_labels = ask_sphericity(q, url)
        gpt_ans = ask_plain_gpt(q)

        for system, ans, ctx_text, ctx_labels in [
                ("sphericity", sph_ans, sph_ctx_text, sph_ctx_labels),
                ("plain_gpt", gpt_ans, [], [])]:
            row = {
                "id": it["id"], "category": cat, "system": system,
                "question": q, "answer": ans,
                "contexts": " || ".join(ctx_labels),        # short labels (citation view)
                "contexts_full": " |||| ".join(ctx_text),   # full chunk text (RAGAS faithfulness)
                "ground_truth": it.get("ground_truth", ""),
                "cited": detect_citation(ans),
                "abstained": detect_abstention(ans),
                "keyword_recall": score_keyword_recall(ans, it.get("must_include")),
            }
            # category-specific score
            if cat == "counting":
                row["score"] = score_counting(ans, it["answer_key"])
            elif cat == "extremum":
                row["score"] = score_extremum(ans, it["answer_key"])
            elif cat == "sorting":
                row["score"] = score_sorting(ans, it["answer_key"])
            elif cat == "synthesis":
                if judge:
                    j = llm_judge_faithfulness(q, ans, it["ground_truth"], it.get("keypoints"))
                    corr = j.get("correctness")
                    kpc = j.get("keypoint_coverage")
                    # overall synthesis score = average of correctness and keypoint coverage
                    if isinstance(corr, (int, float)) and isinstance(kpc, (int, float)):
                        row["score"] = round((corr + kpc) / 2, 3)
                    else:
                        row["score"] = corr if isinstance(corr, (int, float)) else kpc
                    row["correctness"] = corr
                    row["keypoint_coverage"] = kpc
                    row["contradicts_gold"] = j.get("contradicts_gold")
                    row["generic_or_abstains"] = j.get("generic_or_abstains")
                    row["judge_rationale"] = j.get("rationale")
                else:
                    row["score"] = row["keyword_recall"]
            rows.append(row)
        time.sleep(0.3)  # gentle on rate limits

    # write CSV
    fieldnames = ["id", "category", "system", "score", "keyword_recall",
                  "correctness", "keypoint_coverage", "contradicts_gold",
                  "generic_or_abstains", "cited", "abstained", "question",
                  "answer", "contexts", "contexts_full", "ground_truth", "judge_rationale"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print_summary(rows)
    print(f"\nFull results written to: {out_csv}")


def print_summary(rows):
    cats = ["counting", "extremum", "sorting", "synthesis"]
    systems = ["sphericity", "plain_gpt"]
    def avg(vals):
        vals = [v for v in vals if isinstance(v, (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else float("nan")

    print("\n" + "=" * 60)
    print("GLOBALCAP RESULTS  (mean score, higher = better)")
    print("=" * 60)
    print(f"{'category':<12} {'SpheriCity':>12} {'plain GPT':>12}")
    print("-" * 40)
    for cat in cats:
        s = avg([r["score"] for r in rows if r["category"] == cat and r["system"] == "sphericity"])
        g = avg([r["score"] for r in rows if r["category"] == cat and r["system"] == "plain_gpt"])
        print(f"{cat:<12} {s:>12} {g:>12}")
    print("-" * 40)
    for sysname in systems:
        overall = avg([r["score"] for r in rows if r["system"] == sysname])
        cite = round(100 * sum(1 for r in rows if r["system"] == sysname and r["cited"]) /
                     max(1, sum(1 for r in rows if r["system"] == sysname)), 1)
        abst = round(100 * sum(1 for r in rows if r["system"] == sysname and r["abstained"]) /
                     max(1, sum(1 for r in rows if r["system"] == sysname)), 1)
        print(f"{sysname:<12}  overall={overall}   cited={cite}%   abstained={abst}%")
    print("=" * 60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--sphericity-url", default="http://localhost:8502")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM judge (use keyword recall for synthesis)")
    args = ap.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set. Put it in .env or export it.", file=sys.stderr)
        sys.exit(1)

    run(args.questions, args.sphericity_url, args.out, judge=not args.no_judge)
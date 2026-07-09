#!/usr/bin/env python3
"""
Faithfulness verifier — shows the claim-by-claim breakdown behind RAGAS's score.

RAGAS faithfulness = (# claims in the answer supported by the context) / (# claims).
This script reproduces that decomposition transparently so you can EYEBALL whether
a high score is genuine grounding or an artifact of long context.

For a chosen synthesis question it prints:
  - each atomic claim RAGAS-style extraction pulls from the answer
  - the verdict (SUPPORTED / NOT SUPPORTED) with a one-line reason
  - the resulting faithfulness fraction
  - the full retrieved context so you can check the verdicts yourself

Run in the ragas venv (needs OPENAI_API_KEY):
  python verify_faithfulness.py --results results.csv --id synth-03
"""
import argparse, csv, json, os, re, sys

try:
    from dotenv import load_dotenv
    load_dotenv(); load_dotenv(os.path.join("..", ".env"))
except Exception:
    pass

from openai import OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                organization=os.getenv("OPENAI_ORGANIZATION") or None)
MODEL = "gpt-4o-mini"


def get_row(path, qid):
    for r in csv.DictReader(open(path)):
        if r.get("id") == qid and r.get("system") == "sphericity":
            return r
    return None


def extract_claims(answer):
    prompt = f"""Break the following answer into a list of atomic, standalone factual claims.
Each claim should be a single verifiable statement. Ignore pure transitions and citations.
Return STRICT JSON: {{"claims": ["...", "..."]}}

ANSWER:
{answer}"""
    resp = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}],
        max_tokens=800, temperature=0)
    txt = re.sub(r"^```json|```$", "", resp.choices[0].message.content.strip()).strip()
    return json.loads(txt).get("claims", [])


def verdict(claim, context):
    prompt = f"""Given the CONTEXT, can the CLAIM be directly inferred from it?
Answer STRICT JSON: {{"supported": true/false, "reason": "<= 15 words"}}

CONTEXT:
{context}

CLAIM:
{claim}"""
    resp = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}],
        max_tokens=120, temperature=0)
    txt = re.sub(r"^```json|```$", "", resp.choices[0].message.content.strip()).strip()
    try:
        return json.loads(txt)
    except Exception:
        return {"supported": None, "reason": "parse error"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--id", default="synth-03", help="question id to inspect (e.g. synth-01)")
    args = ap.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr); sys.exit(1)

    row = get_row(args.results, args.id)
    if not row:
        print(f"No sphericity row with id={args.id}", file=sys.stderr); sys.exit(1)

    full = (row.get("contexts_full") or "").strip()
    contexts = [c.strip() for c in full.split("||||") if c.strip()] if full else \
               [c.strip() for c in (row.get("contexts") or "").split("||") if c.strip()]
    context_blob = "\n\n---\n\n".join(contexts)

    print("=" * 90)
    print("QUESTION:", row["question"])
    print("=" * 90)
    print("\nSPHERICITY ANSWER:\n")
    print(row["answer"])
    print("\n" + "=" * 90)
    print("CLAIM-BY-CLAIM FAITHFULNESS CHECK (against retrieved context)")
    print("=" * 90)

    claims = extract_claims(row["answer"])
    supported = 0
    for i, c in enumerate(claims, 1):
        v = verdict(c, context_blob)
        ok = v.get("supported")
        supported += 1 if ok else 0
        tag = "SUPPORTED    " if ok else "NOT SUPPORTED"
        print(f"\n[{i}] {tag}  {c}")
        print(f"    reason: {v.get('reason','')}")

    n = len(claims)
    frac = supported / n if n else float("nan")
    print("\n" + "=" * 90)
    print(f"FAITHFULNESS = {supported}/{n} = {frac:.3f}")
    print("=" * 90)
    print("\nRETRIEVED CONTEXT (what the claims were checked against):\n")
    for i, c in enumerate(contexts, 1):
        print(f"[chunk {i}] {c[:600]}{'...' if len(c) > 600 else ''}\n")


if __name__ == "__main__":
    main()
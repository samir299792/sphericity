#!/usr/bin/env python3
"""
GlobalCAP factual question generator (schema-based, RAGEval-style)
==================================================================
Reproducibly generates factual counting / extremum / sorting questions from a
REAL corpus of report chunks, with grounded gold answers and an automated
quality filter. Designed so the METHOD is reproducible even though the LLM
inside is stochastic: fixed schema + fixed prompts + fixed model string +
temperature 0 + automated filter + a sampled human check with a logged
agreement rate.

Pipeline (mirrors the memo):
  1. SCHEMA        - fixed templates defining each factual question type
  2. EXTRACT       - LLM scans corpus chunks for schema-fillable facts
                     (numbers, superlatives, rankings) + records source+page
  3. INSTANTIATE   - LLM turns each fact into a question + gold answer + the
                     exact supporting sentence(s) from the chunk
  4. FILTER        - automated: keep an item only if its gold answer's key
                     figure(s) appear in the cited chunk text (grounding check)
  5. SAMPLE        - export a random subset for a human to verify
  6. AGREEMENT     - after you fill in the sample, compute the agreement rate

Reproducibility knobs (all logged to run_manifest.json):
  --model, --temperature (default 0), --seed, corpus hash.

Usage:
  # generate (stages 1-5):
  python generate_questions.py --chunks chunks.json --per-category 8 \
        --model gpt-4o --seed 42 --out generated/

  # after you edit generated/verification_sample.csv (mark verified_ok = y/n):
  python generate_questions.py --score-verification generated/verification_sample.csv
"""

import argparse, csv, hashlib, json, os, random, re, sys, datetime

try:
    from dotenv import load_dotenv
    load_dotenv(); load_dotenv(os.path.join("..", ".env"))
except Exception:
    pass

_client = None
def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                         organization=os.getenv("OPENAI_ORGANIZATION") or None)
    return _client

# ---------------------------------------------------------------------------
# STAGE 1 — SCHEMA  (fixed, publishable definition of each factual type)
# ---------------------------------------------------------------------------
SCHEMA = {
    "counting": {
        "template": "How many {domain_entities} satisfy {condition}?",
        "answer_shape": "a single integer counting real-world MEASURED things (cities, programs, sites, surveyed items, materials with data) — NOT authors/pages/sections, and NOT the number of items listed inside one descriptive sentence or mission statement",
        "fact_hint": "a MEASURED or SURVEYED count of waste/circularity things — e.g. number of cities that banned an item, number of transect areas sampled, number of material categories with recycling targets, number of collection programs. Do NOT count words/phrases in a descriptive sentence, goal list, or mission statement",
    },
    "extremum": {
        "template": "Which {domain_entity} has the highest/lowest {numeric_attribute}? (or: what is the specific value of {numeric_attribute}?)",
        "answer_shape": "an entity and/or a specific NUMERIC figure (a percentage, rate, weight, count, or rank)",
        "fact_hint": "a superlative or a single specific NUMERIC figure about waste/circularity — e.g. 'California highest at 13%', '30% recycling rate ranks 22nd', '266,000 lbs weekly'",
    },
    "sorting": {
        "template": "Rank these {3+ domain_entities} by {numeric_attribute}, highest to lowest.",
        "answer_shape": "an ordered list of THREE OR MORE items, each with the numeric value used to rank them",
        "fact_hint": "THREE OR MORE comparable numeric values that can be ranked — e.g. material recycling targets, litter percentages by area, per-capita figures across categories",
    },
}

# Phrases that signal a low-value METADATA question we do NOT want.
METADATA_BLOCKLIST = [
    "author", "authors", "publication", "published", "citation", "recommended citation",
    "on behalf of", "funding", "funded by", "page number", "section title", "title of the report",
    "who wrote", "who produced", "who commissioned", "which entity was the report",
    "publication date", "publication month", "report produced",
]

# ---------------------------------------------------------------------------
# Robust LLM JSON call — handles GPT-5.x parameter differences and shows errors
# ---------------------------------------------------------------------------
DEBUG = False

def _llm_json(prompt, model, temperature, max_tokens=600):
    """Call the model and return parsed JSON, or None. Prints errors if DEBUG."""
    client = _get_client()
    # Build kwargs defensively: some newer models reject custom temperature or
    # use max_completion_tokens instead of max_tokens. Try the modern call first,
    # fall back on error.
    attempts = [
        {"response_format": {"type": "json_object"}, "max_completion_tokens": max_tokens, "temperature": temperature},
        {"response_format": {"type": "json_object"}, "max_completion_tokens": max_tokens},  # no temperature
        {"max_tokens": max_tokens, "temperature": temperature},  # legacy params, no json mode
    ]
    last_err = None
    for kw in attempts:
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], **kw)
            raw = r.choices[0].message.content or ""
            txt = re.sub(r"^```json|^```|```$", "", raw.strip(), flags=re.MULTILINE).strip()
            return json.loads(txt)
        except Exception as e:
            last_err = e
            if DEBUG:
                print(f"    [debug] call failed with kwargs {list(kw)}: {type(e).__name__}: {str(e)[:200]}")
            continue
    if DEBUG and last_err:
        print(f"    [debug] all attempts failed; last: {last_err}")
    return None

# ---------------------------------------------------------------------------
# STAGE 2 — EXTRACT facts from a chunk
# ---------------------------------------------------------------------------
def extract_facts(chunk, category, model, temperature):
    s = SCHEMA[category]
    prompt = f"""You are extracting VERIFIABLE FACTS from a single passage of a real waste/circularity report, to build a factual question of type "{category}".

A good fact for this type is: {s['fact_hint']}.

DO NOT extract facts about document metadata — ignore authors, publication dates, citations, who funded or commissioned the report, page/section numbers, and report titles. Only extract facts about the SUBSTANCE: waste, recycling, litter, materials, collection, policies, quantities, rates, percentages, and rankings.

For a "{category}" question the answer must be: {s['answer_shape']}.

PASSAGE (from {chunk['source']}, page {chunk.get('page')}):
\"\"\"{chunk['text'][:2500]}\"\"\"

List up to 2 such facts in this passage whose answer is stated explicitly here. If none qualify, return an empty list.

Return STRICT JSON: {{"facts": [{{"fact": "<the fact in one sentence>", "supporting_text": "<the exact sentence(s) from the passage that state it>"}}]}}"""
    d = _llm_json(prompt, model, temperature, max_tokens=600)
    if d is None:
        return []
    facts = d.get("facts", [])
    if DEBUG:
        print(f"    [debug] {chunk['source']} p.{chunk.get('page')} [{category}]: {len(facts)} facts")
    return facts

# ---------------------------------------------------------------------------
# STAGE 3 — INSTANTIATE a question + gold answer from a fact
# ---------------------------------------------------------------------------
def instantiate_question(fact, chunk, category, model, temperature):
    s = SCHEMA[category]
    prompt = f"""Turn this fact into ONE {category} question with a verifiable gold answer.

Question template for this type: {s['template']}
The gold answer must be: {s['answer_shape']}.

FACT: {fact['fact']}
SUPPORTING TEXT (from {chunk['source']}, page {chunk.get('page')}): {fact['supporting_text']}

Rules:
- The question must be answerable ONLY from the supporting text.
- Phrase it as a natural user question. Keep the place/report name if needed to disambiguate.
- The question must be about waste/circularity SUBSTANCE, never about authors, dates, citations, funding, or who produced the report. If the fact is only metadata, return {{"skip": true}}.
- COUNTING: the answer must be an integer counting real-world MEASURED things (cities, programs, sites, surveyed/sampled items, materials with data). Do NOT create a counting question that just counts the items listed inside one descriptive sentence, a goals/mission statement, or an "about the lab/report" statement — if that's all the fact offers, return {{"skip": true}}.
- EXTREMUM: the answer must include a specific NUMERIC value (percentage, rate, weight, count, or rank).
- SORTING: you must rank THREE OR MORE items, each with its numeric value. If fewer than three comparable items exist, return {{"skip": true}}.
- The gold answer must be short and exact.
- List the key figure(s)/entity(ies) a correct answer MUST contain (for automated checking).

Return STRICT JSON (either the question object, or {{"skip": true}} if it can't be a good {category} question):
{{"question": "...", "gold_answer": "...", "must_include": ["...", "..."]}}"""
    d = _llm_json(prompt, model, temperature, max_tokens=500)
    if d is None or d.get("skip") or "question" not in d:
        return None
    d["category"] = category
    d["source"] = chunk["source"]
    d["page"] = chunk.get("page")
    d["supporting_text"] = fact["supporting_text"]
    return d

# ---------------------------------------------------------------------------
# STAGE 4 — FILTER: keep only items whose must_include appears in the chunk
# ---------------------------------------------------------------------------
NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12",
}

def _normalize(s):
    """Lowercase, collapse whitespace, drop most punctuation, and map spelled-out
    numbers to digits — so 'nine'/'9', '81 %'/'81%', '1 km2'/'1km2' match."""
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s)
    for w, d in NUM_WORDS.items():
        s = re.sub(rf"\b{w}\b", d, s)
    s = re.sub(r"[,\$%()]", "", s)      # drop separators/symbols that vary
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _token_grounded(tok, hay_norm):
    """A token is grounded if its normalized form appears in the normalized
    source, OR if all its numeric parts appear (handles reworded phrases)."""
    t = _normalize(tok)
    if t and t in hay_norm:
        return True
    # fallback: require the numbers in the token to be present (e.g. '52', '81')
    nums = re.findall(r"\d+\.?\d*", t)
    if nums and all(n in hay_norm for n in nums):
        # and at least one non-number word from the token, if any, appears
        words = [w for w in re.findall(r"[a-z]+", t) if len(w) > 2]
        if not words or any(w in hay_norm for w in words):
            return True
    return False

def passes_filter(item, chunk_text):
    """Two gates: (1) GROUNDING — every must_include token appears in the
    source (after normalization); (2) QUALITY — reject metadata questions and
    malformed category shapes. Returns (ok, reason)."""
    # --- gate 1: grounding (normalized) ---
    hay = _normalize(item.get("supporting_text", "") + " " + chunk_text)
    toks = item.get("must_include") or []
    if not toks:
        return False, "no must_include tokens"
    ungrounded = [t for t in toks if not _token_grounded(t, hay)]
    if ungrounded:
        return False, f"not grounded: {ungrounded[:2]}"

    # --- gate 2: quality ---
    q = (item.get("question") or "").lower()
    if any(bad in q for bad in METADATA_BLOCKLIST):
        return False, "metadata question"

    if item.get("category") == "sorting":
        gold = item.get("gold_answer")
        n_items = len(gold) if isinstance(gold, list) else len(toks)
        if n_items < 3:
            return False, f"sorting has only {n_items} items (<3)"

    return True, "ok"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def corpus_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()[:16]

# ---------------------------------------------------------------------------
# MAIN generate flow
# ---------------------------------------------------------------------------
def generate(args):
    chunks = json.load(open(args.chunks))
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # candidate chunks: shuffle deterministically so runs are repeatable given seed
    idxs = list(range(len(chunks)))
    rng.shuffle(idxs)

    kept, attempted, filtered_out = [], 0, 0
    for category in SCHEMA:
        got = 0
        for i in idxs:
            if got >= args.per_category:
                break
            chunk = chunks[i]
            if len(chunk["text"]) < 200:
                continue
            facts = extract_facts(chunk, category, args.model, args.temperature)
            for fact in facts:
                if got >= args.per_category:
                    break
                item = instantiate_question(fact, chunk, category, args.model, args.temperature)
                attempted += 1
                if not item:
                    continue
                ok, reason = passes_filter(item, chunk["text"])
                if ok:
                    item["id"] = f"{category}-gen-{got+1:02d}"
                    kept.append(item)
                    got += 1
                    print(f"  [{item['id']}] {item['question'][:70]}")
                else:
                    filtered_out += 1
                    if DEBUG:
                        print(f"    [debug] filtered ({reason}): {item.get('question','')[:60]}")
        print(f"== {category}: kept {got} ==")

    # write full generated set
    with open(os.path.join(args.out, "generated_questions.json"), "w") as f:
        json.dump({"items": kept}, f, indent=2, ensure_ascii=False)

    # STAGE 5 — export a random verification sample
    sample_n = min(args.sample, len(kept))
    sample = rng.sample(kept, sample_n)
    with open(os.path.join(args.out, "verification_sample.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "question", "gold_answer", "source", "page",
                    "supporting_text", "verified_ok (y/n)"])
        for it in sample:
            w.writerow([it["id"], it["category"], it["question"], it["gold_answer"],
                        it["source"], it["page"], it["supporting_text"][:300], ""])

    # reproducibility manifest
    manifest = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model, "temperature": args.temperature, "seed": args.seed,
        "corpus_file": os.path.basename(args.chunks),
        "corpus_sha256_16": corpus_hash(args.chunks),
        "per_category": args.per_category,
        "n_kept": len(kept), "n_attempted": attempted, "n_filtered_out": filtered_out,
        "schema": SCHEMA,
    }
    with open(os.path.join(args.out, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nKept {len(kept)} questions ({filtered_out} filtered out of {attempted} attempts).")
    print(f"Wrote: {args.out}/generated_questions.json")
    print(f"       {args.out}/verification_sample.csv  <-- fill in the last column (y/n), then run --score-verification")
    print(f"       {args.out}/run_manifest.json  (reproducibility record)")

# ---------------------------------------------------------------------------
# STAGE 6 — score the human verification sample
# ---------------------------------------------------------------------------
def score_verification(path):
    rows = list(csv.DictReader(open(path)))
    col = [c for c in rows[0].keys() if c.startswith("verified_ok")][0]
    marked = [r for r in rows if r[col].strip().lower() in ("y", "n", "yes", "no")]
    if not marked:
        print("No rows marked yet. Put y or n in the last column and re-run.")
        return
    ok = sum(1 for r in marked if r[col].strip().lower() in ("y", "yes"))
    rate = ok / len(marked)
    print(f"Human-verified sample: {ok}/{len(marked)} correct = {rate:.1%} agreement")
    print("Report this in the paper as the gold-answer accuracy on a random sample.")
    # simple 95% normal-approx confidence interval
    import math
    if len(marked) >= 5:
        se = math.sqrt(rate * (1 - rate) / len(marked))
        lo, hi = max(0, rate - 1.96*se), min(1, rate + 1.96*se)
        print(f"Approx 95% CI: [{lo:.1%}, {hi:.1%}]  (n={len(marked)})")

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="chunks.json")
    ap.add_argument("--per-category", type=int, default=8)
    ap.add_argument("--sample", type=int, default=10, help="how many to export for human check")
    ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="generated")
    ap.add_argument("--debug", action="store_true", help="print raw model errors/output for troubleshooting")
    ap.add_argument("--score-verification", metavar="CSV",
                    help="score a filled-in verification_sample.csv instead of generating")
    args = ap.parse_args()

    DEBUG = args.debug

    if args.score_verification:
        score_verification(args.score_verification)
    else:
        if not os.getenv("OPENAI_API_KEY"):
            print("ERROR: OPENAI_API_KEY not set.", file=sys.stderr); sys.exit(1)
        generate(args)
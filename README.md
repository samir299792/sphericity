# SpheriCity + GlobalCAP

SpheriCity is a chatbot that answers questions about **CAP (Circularity Assessment Protocol) reports** — a set of ~44 reports studying waste and circular-economy practices in cities around the world. Instead of guessing from what a language model already "knows," it actually looks things up in the real reports and answers with page citations.
Ahmed Qayyum, another student at HUMANE lab created majority of this app from the ground up. 
**GlobalCAP** is the part I built on top of it: a benchmark that measures whether the retrieval actually helps, by comparing SpheriCity against a plain GPT model with no lookup. It also includes a reproducible way to generate test questions from the reports.

🔗 **Try it live:** https://sphericity-d761dde12a65.herokuapp.com/chat

Built with the **Jenna Jambeck Research Group (University of Georgia)** and **Colby College**.

---

## Why this exists

If you ask a normal chatbot something specific about a CAP report, it usually either makes something up or says it doesn't have access. That's not useful for a research team that needs real, sourced answers. SpheriCity fixes this by retrieving the relevant passages from the actual reports first, then answering from them — and citing the page it got each fact from.

I wanted to check whether that retrieval step *actually* makes it better (and by how much), so I built GlobalCAP to measure it.

---

## How SpheriCity works

There are two phases:

**Setting up the search (done once).** Every report is split into small ~half-page chunks, and each chunk is turned into a vector (a list of numbers that captures its meaning) and stored in a FAISS index. Think of it like building a searchable catalog of the reports.

**Answering a question (every time).**
1. The question gets turned into a vector too.
2. FAISS quickly finds the 40 closest chunks (fast, but rough).
3. A cross-encoder model re-reads those 40 against the question and keeps the best 12 (slower, but accurate).
4. GPT-4o-mini writes the answer using only those 12 chunks, citing each fact as `(City, p. N)`.

The two-step retrieval is the trick: FAISS is fast enough to search everything, and the cross-encoder is accurate enough to pick the real best matches — you get both.

---

## GlobalCAP: does retrieval actually help?

The test is set up to be fair: the **same** model is used both with retrieval (SpheriCity) and without (plain GPT), so retrieval is the only thing that changes. Questions come in four types — counting, extremum (highest/lowest), sorting (ranking), and synthesis (open-ended).

**Scoring is split into two parts:**
- **Factual questions** (counting/extremum/sorting) are scored objectively — exact-match and rank-correlation against verified correct answers. No AI judging here, so it's fully reproducible.
- **Synthesis questions** use **RAGAS**, which measures *faithfulness* (are the claims backed by the retrieved text?) and *answer relevancy* (does it actually answer the question?).

**What I found (25-question pilot):** SpheriCity beat plain GPT on every factual category, cited a real source 100% of the time (plain GPT: 0%), and scored 0.996 on RAGAS faithfulness. It's not perfect — it struggles with dense tables and sometimes pulls a chunk from the wrong city — and I've written those limitations up honestly in `globalcap/session_review.md`.

---

## The reproducible question generator

For this to become a paper, the questions can't just be hand-written by me — someone else should be able to regenerate a similar set. So `generate_questions/` does it reproducibly:

- A fixed **schema** defines what each question type looks like.
- An LLM reads the report chunks, pulls out verifiable facts, and writes questions with grounded answers.
- An automatic **filter** throws out anything whose answer isn't actually in the cited text, plus metadata junk and broken rankings.
- A random sample gets checked by hand, and the script reports how many passed.
- Every run logs the model, seed, and a hash of the corpus, so the whole thing is repeatable.

This borrows ideas from a few papers (RAGEval, RAGAS, ARES) — notes are in `globalcap/generation_framework_memo.md`.

---

## Running it yourself

You'll need Python 3.12, Node 20+, and your own OpenAI API key.

```bash
# install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..

# add your key (this file is git-ignored — don't commit it)
echo "OPENAI_API_KEY=sk-your-key-here" > .env
echo "FLASK_SECRET_KEY=some-random-string" >> .env

# run
python app.py        # http://localhost:8502
```

**Run the benchmark:**
```bash
cd globalcap
python run_benchmark.py --questions questions_v3.json --sphericity-url http://localhost:8502
python make_charts_final.py
```

**Generate questions:**
```bash
cd generate_questions
python generate_questions.py --chunks chunks.json --per-category 45 --seed 42 --out generated_full/
```


---

## A couple of notes

- API keys go in a `.env` file that's never committed. Don't hardcode keys anywhere.
- This is a research project — the results are from a pilot and I've tried to report the limitations honestly rather than only the good numbers.
- The CAP reports and the original SpheriCity system come from the Jenna Jambeck Research Group's Circularity Informatics Lab at UGA. The benchmark and generation framework are my contribution, done in collaboration with Colby College.

#!/usr/bin/env bash
# GlobalCAP — RAGAS evaluation setup (isolated environment)
# Creates a SEPARATE virtualenv so ragas's dependencies cannot conflict with
# the SpheriCity app's .venv (which pins torch, faiss, etc).
#
# Run this once:   bash setup_ragas.sh
# Then:            source .venv-ragas/bin/activate && python run_ragas.py

set -e

echo "==> Creating isolated venv: .venv-ragas"
python3 -m venv .venv-ragas
source .venv-ragas/bin/activate

echo "==> Upgrading pip"
pip install --upgrade pip --quiet

echo "==> Installing ragas + datasets (this pulls langchain/openai deps; may take a few minutes)"
pip install "ragas>=0.2,<0.3" datasets --quiet

echo ""
echo "==> Done. RAGAS is installed in .venv-ragas (separate from your app)."
echo "    Next:"
echo "      source .venv-ragas/bin/activate"
echo "      export OPENAI_API_KEY=sk-YOUR-KEY-HERE"
echo "      python run_ragas.py --results results.csv"
#!/usr/bin/env bash
# Runs the whole experiment end to end. Output goes to run.log. Safe to re-run (resumes).
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a run.log) 2>&1
echo "=== start $(date) ==="
python3 -m pip install -q numpy scipy scikit-learn requests matplotlib python-docx
command -v ollama >/dev/null || { echo "ollama not found"; exit 1; }
ollama list | grep -q "llama3.1:8b" || ollama pull llama3.1:8b
python3 -m fevdebate.cli download
[ -f work/corpus.jsonl.ok ] || python3 -m fevdebate.cli corpus
[ -f work/sample_test.jsonl ] && [ work/sample_test.jsonl -nt work/corpus.jsonl.ok ] || python3 -m fevdebate.cli index
python3 -m fevdebate.cli run --split dev --limit 15
python3 -m fevdebate.cli run --split test
python3 -m fevdebate.cli evaluate
python3 report/build_report.py
echo "=== done $(date) ===" | tee DONE

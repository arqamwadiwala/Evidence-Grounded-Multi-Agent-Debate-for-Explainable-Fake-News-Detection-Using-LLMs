# Evidence-Grounded Multi-Agent Debate for Explainable Fake News Detection

Course project, Advanced AI, FAST-NUCES Karachi.
Arqam Wadiwala (26K-7655) and Asim Khan (26K-7657).

We test whether a structured debate between LLM agents verifies claims better than a single
LLM when both see **exactly the same evidence**. Claims come from FEVER; evidence is a fixed
Wikipedia sentence corpus searched with BM25. Everything runs locally with a free model
through [Ollama](https://ollama.com).

```
claim ─► BM25 (closed Wikipedia corpus) ─► E1..E5 (shared by all agents)
                                             │
   claim analyzer ─► support agent ─► challenge agent ─► judge
                                                        verdict + confidence + cited E ids + abstain
                                                        (no valid citation → NOT ENOUGH INFO)
```

## Systems compared

| name | what it is |
|---|---|
| `tfidf_lr` | TF-IDF + logistic regression on the claim only (no evidence) |
| `zero_shot` | LLM, claim only |
| `rag_single` | LLM, claim + the same 5 sentences, one call |
| `rag_equal_token` | as above, but asked to argue both sides, with the debate's output budget |
| `debate` | analyzer → support → challenge → judge, one exchange |
| `abl_no_challenge` | debate without the challenge agent |
| `abl_no_debate` | analyzer + judge only |
| `abl_no_citation` | debate without the citation rule |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# local model (free)
# install Ollama from https://ollama.com, then:
ollama pull llama3.1:8b
```

Any other Ollama model works: change `llm.model` in `configs/default.json`.
To use OpenAI instead, set `"backend": "openai"`, `"base_url": "https://api.openai.com/v1"`,
a model name, and export `OPENAI_API_KEY`.

## Reproduce everything

```bash
python -m fevdebate.cli download        # ~1.8 GB FEVER files into data/
python -m fevdebate.cli corpus          # closed corpus (evidence pages + random distractors)
python -m fevdebate.cli index           # BM25 index + fixed dev/test samples with retrieved evidence
python -m fevdebate.cli run --split dev --limit 15     # quick sanity check of prompts
python -m fevdebate.cli run --split test               # all 8 systems on the 300-claim test sample
python -m fevdebate.cli evaluate        # -> results/summary_test.json + printed table
python -m fevdebate.cli audit           # -> results/audit_sheet.csv (fill by hand, then evaluate again)
```

Run time depends on your GPU. With an 8B model the test run is about 4,800 model calls.
All calls are cached in `work/cache/llm.sqlite`, so you can stop at any point and rerun the
same command to continue. For a quicker first pass use `--systems rag_single,debate`.

## Check the reported numbers without rerunning

The predictions behind the report are in `results/predictions/test/`. To recompute every metric
from them (no model or GPU needed, only the FEVER files for the index stats are optional):

```bash
mkdir -p work/predictions && cp -r results/predictions/test work/predictions/
python -m fevdebate.cli evaluate        # rewrites results/summary_test.json, same numbers
```

The reported run used `llama3.1:8b` through Ollama on one NVIDIA GH200 GPU with 16 parallel
requests (`workers` in the config). On a laptop GPU set `workers` to 2-4.

## Demo

The Streamlit app defaults to Llama 3.1 8B through Ollama. Install the model and build the FEVER index before launching.

```bash
python -m fevdebate.cli demo "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company."
python -m streamlit run app.py
```

To use Gemini, enter a Gemini API key when prompted and launch with `--api`.

```bash
read -rsp 'Gemini API key: ' OPENAI_API_KEY
export OPENAI_API_KEY
printf '\n'
python -m streamlit run app.py -- --api
```

To use the 2026 snapshot, build `work/wiki-2026/retriever.pkl` with `python -m fevdebate.wiki_snapshot` from downloaded English Wikipedia Parquet files. That command requires `pyarrow`. Select the index with `python -m streamlit run app.py -- --wiki-2026`. Add `--api` after `--wiki-2026` to use Gemini with that index.

## Metrics

Accuracy, macro-F1 with 95% bootstrap CI, official FEVER score (label + complete gold
evidence within the top 5), evidence recall@5, ECE, coverage and selective accuracy for
abstention, cited-gold precision, invalid citations per claim, calls / tokens / seconds per
claim, paired bootstrap of each system against the debate, and an error breakdown.

## Tests

```bash
python -m pytest -q
```
The test builds a tiny synthetic FEVER-format fixture and runs the whole pipeline with a mock
LLM. The fixture is invented test data and is not used for any reported number.

## Layout

```
fevdebate/   data.py corpus.py retrieval.py llm.py prompts.py systems.py metrics.py cli.py
configs/     default.json
report/      Project_Report.docx / .pdf (IEEE conference format), figures
results/     summary_test.json, audit_sheet.csv (created by the runs)
tests/       end-to-end smoke test
app.py       Streamlit demo
```

## Data and licence

FEVER (Thorne et al., 2018) and the FEVER Wikipedia dump are distributed by the FEVER
organizers under their own terms (Wikipedia text is CC BY-SA). Code in this repository is MIT.
This is a research prototype, not a fact-checking service.

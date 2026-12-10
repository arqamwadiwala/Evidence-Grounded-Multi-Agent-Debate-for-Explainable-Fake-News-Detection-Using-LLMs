"""End-to-end smoke test on a tiny synthetic FEVER-format fixture with a mock LLM.

The fixture is invented test data (not FEVER) and only checks that every stage
runs and that the metrics are wired correctly. Run with:  python -m pytest -q
"""
import json
import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAGES = {
    "Paris": ["Paris is the capital of France.", "It lies on the Seine river."],
    "Berlin": ["Berlin is the capital of Germany.", "It has about 3.7 million residents."],
    "Mount_Everest": ["Mount Everest is the highest mountain above sea level.",
                      "It is in the Himalayas."],
    "Nile": ["The Nile is a river in Africa.", "It flows into the Mediterranean Sea."],
}
CLAIMS = [
    ("Paris is the capital of France.", "SUPPORTS", [["Paris", 0]]),
    ("Berlin is not the capital of Germany.", "REFUTES", [["Berlin", 0]]),
    ("Mount Everest is in the Himalayas.", "SUPPORTS", [["Mount_Everest", 1]]),
    ("The Nile never reaches the sea.", "REFUTES", [["Nile", 1]]),
    ("Paris maybe hosts a famous bakery.", "NOT ENOUGH INFO", []),
    ("Berlin maybe has a blue tram.", "NOT ENOUGH INFO", []),
]


def _example(i, claim, label, ev):
    evidence = [[[0, 0, pg, s] for pg, s in ev]] if ev else [[[0, None, None, None]]]
    return {"id": i, "verifiable": "VERIFIABLE" if ev else "NOT VERIFIABLE",
            "label": label, "claim": claim, "evidence": evidence}


def make_fixture(d):
    data = os.path.join(d, "data")
    os.makedirs(data, exist_ok=True)
    rows = [_example(i, *c) for i, c in enumerate(CLAIMS)]
    for name in ("train", "paper_dev", "paper_test"):
        with open(os.path.join(data, f"{name}.jsonl"), "w") as f:
            reps = 5 if name == "train" else 1
            for k in range(reps):
                for r in rows:
                    f.write(json.dumps({**r, "id": r["id"] + 100 * k}) + "\n")
    with zipfile.ZipFile(os.path.join(data, "wiki-pages.zip"), "w") as z:
        lines = []
        for pid, sents in PAGES.items():
            lf = "\n".join(f"{k}\t{s}" for k, s in enumerate(sents))
            lines.append(json.dumps({"id": pid, "text": " ".join(sents), "lines": lf}))
        z.writestr("wiki-pages/wiki-001.jsonl", "\n".join(lines) + "\n")
    cfg = json.load(open(os.path.join(ROOT, "configs", "default.json")))
    cfg.update({"data_dir": data, "work_dir": os.path.join(d, "work")})
    cfg["sample"].update({"dev_n": 6, "test_n": 6})
    cfg["llm"]["backend"] = "mock"
    path = os.path.join(d, "cfg.json")
    json.dump(cfg, open(path, "w"))
    return path


def _run(cfg, *args, cwd):
    env = {**os.environ, "PYTHONPATH": ROOT}
    r = subprocess.run([sys.executable, "-m", "fevdebate.cli", "--config", cfg, *args],
                       cwd=cwd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    return r.stdout


def test_end_to_end(tmp_path):
    cfg = make_fixture(str(tmp_path))
    for step in (["corpus"], ["index"], ["run", "--split", "test"], ["evaluate"]):
        _run(cfg, *step, cwd=str(tmp_path))
    s = json.load(open(tmp_path / "results" / "summary_test.json"))
    assert set(s["systems"]) >= {"tfidf_lr", "debate", "rag_single", "abl_no_citation"}
    deb = s["systems"]["debate"]
    assert 0 <= deb["macro_f1"] <= 1 and deb["mean_calls"] == 4
    assert s["systems"]["abl_no_debate"]["mean_calls"] == 2
    assert deb["evidence_recall_at5"] == 1.0  # tiny corpus: gold must be retrieved


def test_citation_parsing():
    sys.path.insert(0, ROOT)
    from fevdebate.systems import cited_ids, parse_json
    ev = [{"id": "A::0"}, {"id": "B::1"}]
    assert cited_ids(["E1", "E2", "E9"], ev) == (["A::0", "B::1"], 1)
    assert cited_ids("see [E2] and [E2]", ev) == (["B::1"], 0)
    assert parse_json('blah {"verdict": "REFUTES"} done')["verdict"] == "REFUTES"
    j = parse_json('text\n{"verdict": "SUPPORTS", "evidence": [E1, E2], "abstain": false}')
    assert j["verdict"] == "SUPPORTS" and j["evidence"] == ["E1", "E2"]
    j = parse_json('{"verdict": "REFUTES", "evidence": [E3], "rationale": "as E3 says"}')
    assert j["evidence"] == ["E3"] and j["rationale"] == "as E3 says"
    j = parse_json('{"verdict": "SUPPORTS", "confidence": 0.9, "evidence": [E1], "rationale": oops')
    assert j["verdict"] == "SUPPORTS" and j["evidence"] == ["E1"] and j["confidence"] == "0.9"

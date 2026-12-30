"""Command line entry point.

    python -m fevdebate.cli download            # FEVER files into data/
    python -m fevdebate.cli corpus              # closed Wikipedia corpus
    python -m fevdebate.cli index               # BM25 index + fixed samples
    python -m fevdebate.cli run --split test    # all systems on the test sample
    python -m fevdebate.cli evaluate            # metrics, tables, figures
    python -m fevdebate.cli audit               # export sample for manual evidence audit
    python -m fevdebate.cli demo "claim text"   # one claim through the debate, printed
"""
import argparse
import csv
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from . import data as D
from .corpus import build_corpus, load_corpus
from .metrics import failure_modes, paired_bootstrap, summarize
from .retrieval import Retriever
from .systems import TfidfLR, build_systems

DEFAULT_CFG = "configs/default.json"


def load_cfg(path):
    with open(path) as f:
        return json.load(f)


def p(cfg, *parts):
    return os.path.join(cfg["work_dir"], *parts)


def make_llm(cfg):
    from .llm import LLM, MockLLM
    if cfg["llm"]["backend"] == "mock":
        return MockLLM()
    l = cfg["llm"]
    return LLM(backend=l["backend"], model=l["model"], base_url=l.get("base_url"),
               temperature=l.get("temperature", 0.0), seed=l.get("seed", 42),
               num_ctx=l.get("num_ctx", 8192), cache_path=p(cfg, "cache", "llm.sqlite"),
               timeout=l.get("timeout", 600), timeout_retries=l.get("timeout_retries", 0))


def cmd_download(cfg, a):
    D.download(cfg["data_dir"])


def cmd_corpus(cfg, a):
    build_corpus(os.path.join(cfg["data_dir"], "wiki-pages.zip"),
                 [os.path.join(cfg["data_dir"], "paper_dev.jsonl"),
                  os.path.join(cfg["data_dir"], "paper_test.jsonl")],
                 p(cfg, "corpus.jsonl"), cfg["corpus"]["distractor_rate_per_million"])


def cmd_index(cfg, a):
    sents, pages = load_corpus(p(cfg, "corpus.jsonl"))
    print(f"[index] {len(pages)} pages, {len(sents)} sentences")
    t0 = time.time()
    r = Retriever(sents, pages, n_pages=cfg["retrieval"]["n_pages"])
    r.save(p(cfg, "retriever.pkl"))
    print(f"[index] built in {time.time()-t0:.0f}s")
    with open(p(cfg, "index_stats.json"), "w") as f:
        json.dump({"pages": len(pages), "sentences": len(sents)}, f)
    s = cfg["sample"]
    dev = D.balanced_sample(D.load_split(os.path.join(cfg["data_dir"], "paper_dev.jsonl")),
                            s["dev_n"], s["seed"])
    test = D.balanced_sample(D.load_split(os.path.join(cfg["data_dir"], "paper_test.jsonl")),
                             s["test_n"], s["seed"])
    for name, rows in (("dev", dev), ("test", test)):
        for row in rows:
            row["retrieved"] = r.retrieve(row["claim"], cfg["retrieval"]["k"])
        D.write_jsonl(p(cfg, f"sample_{name}.jsonl"), rows)
        print(f"[index] wrote sample_{name}.jsonl ({len(rows)} claims)")


def cmd_run(cfg, a):
    rows = list(D.read_jsonl(p(cfg, f"sample_{a.split}.jsonl")))
    if a.limit:
        rows = rows[: a.limit]
    names = a.systems.split(",") if a.systems else cfg["systems"]
    out_dir = p(cfg, "predictions", a.split)
    os.makedirs(out_dir, exist_ok=True)

    if "tfidf_lr" in names:
        train = D.load_split(os.path.join(cfg["data_dir"], "train.jsonl"))
        dev_full = D.load_split(os.path.join(cfg["data_dir"], "paper_dev.jsonl"))
        clf = TfidfLR().fit(train, dev_full)
        print(f"[tfidf_lr] C={clf.C} dev macro-F1={clf.dev_f1:.3f}")
        preds = []
        for r in rows:
            o = clf.predict(r, r["retrieved"])
            o["cited"] = None
            preds.append(_row(r, o))
        D.write_jsonl(os.path.join(out_dir, "tfidf_lr.jsonl"), preds)

    llm = make_llm(cfg)
    workers = max(1, int(cfg.get("workers", 1)))
    for sys_ in build_systems(names, llm, cfg):
        path = os.path.join(out_dir, f"{sys_.name}.jsonl")
        t0 = time.time()

        def one(r, sys_=sys_):
            ev = [] if sys_.name == "zero_shot" else r["retrieved"]
            o = sys_.predict(r, ev)
            if sys_.name == "zero_shot":
                o["cited"] = None
            return _row(r, o)

        preds = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(one, rows)):  # map keeps the claim order
                preds.append(row)
                if (i + 1) % 10 == 0 or i + 1 == len(rows):
                    print(f"\r[{sys_.name}] {i+1}/{len(rows)}  {time.time()-t0:.0f}s", end="", flush=True)
        print()
        D.write_jsonl(path, preds)


def _row(r, o):
    return {"id": r["id"], "claim": r["claim"], "label": r["label"],
            "evidence_sets": r["evidence_sets"],
            "retrieved_ids": [e["id"] for e in r["retrieved"]], **o}


def cmd_evaluate(cfg, a):
    pred_dir = p(cfg, "predictions", a.split)
    results = {}
    for fn in sorted(os.listdir(pred_dir)):
        if fn.endswith(".jsonl"):
            rows = list(D.read_jsonl(os.path.join(pred_dir, fn)))
            name = fn[:-6]
            results[name] = summarize(rows)
            results[name]["failure_modes"] = failure_modes(rows)
    comps = {}
    if "debate" in results:
        deb = {r["id"]: r for r in D.read_jsonl(os.path.join(pred_dir, "debate.jsonl"))}
        for other in results:
            if other == "debate":
                continue
            o = {r["id"]: r for r in D.read_jsonl(os.path.join(pred_dir, f"{other}.jsonl"))}
            ids = [i for i in deb if i in o]
            comps[f"debate_vs_{other}"] = paired_bootstrap(
                [deb[i]["label"] for i in ids], [deb[i]["pred"] for i in ids],
                [o[i]["pred"] for i in ids])
    audit = _audit_scores(cfg)
    stats_path = p(cfg, "index_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    out = {"split": a.split, "config": cfg, "corpus": stats, "systems": results, "paired": comps, "audit": audit}
    os.makedirs("results", exist_ok=True)
    with open(f"results/summary_{a.split}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"{'system':20s} {'acc':>6s} {'mF1':>6s} {'FEVER':>6s} {'ECE':>6s} {'tok':>7s} {'sec':>6s}")
    for k, v in results.items():
        print(f"{k:20s} {v['accuracy']:6.3f} {v['macro_f1']:6.3f} {v['fever_score']:6.3f} "
              f"{v['ece']:6.3f} {v['mean_tokens']:7.0f} {v['mean_latency_s']:6.1f}")
    print(f"-> results/summary_{a.split}.json")


def cmd_audit(cfg, a):
    rows = list(D.read_jsonl(p(cfg, "predictions", a.split, "debate.jsonl")))
    # take sentence text by id from the corpus, so the sheet shows exactly the evidence
    # stored with each prediction (BM25 ties can order differently on another machine)
    wanted = {c for r in rows for c in (r["cited"] or [])}
    texts = {}
    for s in D.read_jsonl(p(cfg, "corpus.jsonl")):
        if s["id"] in wanted:
            texts[s["id"]] = s["text"]
    rng = random.Random(cfg["sample"]["seed"])
    picked = [r for r in rows if r["cited"]]
    rng.shuffle(picked)
    picked = picked[: a.n]
    path = "results/audit_sheet.csv"
    os.makedirs("results", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "claim", "verdict", "cited_evidence", "faithful(1/0)", "sufficient(1/0)", "notes"])
        for r in picked:
            ev = " || ".join(f"{c}: {texts.get(c, '')}" for c in r["cited"])
            w.writerow([r["id"], r["claim"], r["pred"], ev, "", "", ""])
    print(f"[audit] wrote {len(picked)} rows to {path}. Fill the two columns by hand, then "
          f"re-run `evaluate`. Faithful = every cited passage says what the verdict needs; "
          f"sufficient = the cited passages alone justify the verdict.")


def _audit_scores(cfg):
    path = "results/audit_sheet.csv"
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fa = [int(r["faithful(1/0)"]) for r in rows if r["faithful(1/0)"].strip() in ("0", "1")]
    su = [int(r["sufficient(1/0)"]) for r in rows if r["sufficient(1/0)"].strip() in ("0", "1")]
    if not fa:
        return None
    return {"n": len(fa), "faithful": sum(fa) / len(fa), "sufficient": sum(su) / max(len(su), 1)}


def cmd_demo(cfg, a):
    r = Retriever.load(p(cfg, "retriever.pkl"))
    ev = r.retrieve(a.claim, cfg["retrieval"]["k"])
    deb = build_systems(["debate"], make_llm(cfg), cfg)[0]
    o = deb.predict({"claim": a.claim}, ev)
    print("\nEVIDENCE")
    for i, e in enumerate(ev):
        print(f"  [E{i+1}] {e['page']}: {e['text']}")
    t = o["transcript"]
    print("\nPROPOSITIONS:", "; ".join(t["propositions"]))
    print("\nSUPPORT AGENT:\n ", t["support"])
    print("\nCHALLENGE AGENT:\n ", t["challenge"])
    print(f"\nVERDICT: {o['pred']}  (confidence {o['confidence']:.2f}, abstain={o['abstain']})")
    print("CITED:", ", ".join(o["cited"]) or "-")
    print("WHY:", o["rationale"])


def main():
    ap = argparse.ArgumentParser(prog="fevdebate")
    ap.add_argument("--config", default=DEFAULT_CFG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "corpus", "index"):
        sub.add_parser(name)
    s = sub.add_parser("run")
    s.add_argument("--split", default="test", choices=["dev", "test"])
    s.add_argument("--systems", default="")
    s.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("evaluate")
    s.add_argument("--split", default="test", choices=["dev", "test"])
    s = sub.add_parser("audit")
    s.add_argument("--split", default="test")
    s.add_argument("--n", type=int, default=50)
    s = sub.add_parser("demo")
    s.add_argument("claim")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    globals()[f"cmd_{a.cmd}"](cfg, a)


if __name__ == "__main__":
    main()

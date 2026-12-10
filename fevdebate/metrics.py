"""Evaluation: label metrics, FEVER score, evidence recall, calibration, abstention, cost."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .data import LABELS


def evidence_hit(gold_sets, ids):
    """True if at least one complete gold evidence set is inside ids (FEVER definition)."""
    ids = set(ids)
    return any(set(g) <= ids for g in gold_sets)


def fever_score_row(row, ev_ids):
    if row["pred"] != row["label"]:
        return 0.0
    if row["label"] == "NOT ENOUGH INFO":
        return 1.0
    return 1.0 if evidence_hit(row["evidence_sets"], ev_ids[:5]) else 0.0


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def bootstrap_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[i], p[i], labels=LABELS, average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap(y, pa, pb, n=1000, seed=0):
    """Macro-F1 difference (a - b) with 95% CI and share of resamples where a <= b."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(f1_score(y[i], pa[i], labels=LABELS, average="macro", zero_division=0)
                 - f1_score(y[i], pb[i], labels=LABELS, average="macro", zero_division=0))
    d = np.asarray(d)
    full = (f1_score(y, pa, labels=LABELS, average="macro", zero_division=0)
            - f1_score(y, pb, labels=LABELS, average="macro", zero_division=0))
    return {"diff": float(full), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)), "p_le_zero": float((d <= 0).mean())}


def summarize(rows):
    """rows: list of dicts with label, pred, confidence, abstain, cited, retrieved_ids,
    evidence_sets and cost fields. Returns a flat dict of metrics."""
    y = [r["label"] for r in rows]
    p = [r["pred"] for r in rows]
    correct = np.array([a == b for a, b in zip(y, p)], float)
    conf = [r["confidence"] for r in rows]
    lo, hi = bootstrap_ci(y, p)
    ver = [r for r in rows if r["label"] != "NOT ENOUGH INFO"]
    cm = confusion_matrix(y, p, labels=LABELS)
    out = {
        "n": len(rows),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1_ci": [lo, hi],
        "per_class_f1": dict(zip(LABELS, f1_score(y, p, labels=LABELS, average=None,
                                                  zero_division=0).round(4).tolist())),
        "confusion": cm.tolist(),
        "fever_score": float(np.mean([fever_score_row(r, r.get("retrieved_ids", [])) for r in rows])),
        "ece": ece(conf, correct),
        "mean_confidence": float(np.mean(conf)),
        "mean_calls": float(np.mean([r["calls"] for r in rows])),
        "mean_tokens": float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in rows])),
        "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in rows])),
        "mean_latency_s": float(np.mean([r["latency"] for r in rows])),
    }
    # abstention (separate from the NEI label)
    ab = np.array([r["abstain"] for r in rows], bool)
    out["coverage"] = float(1 - ab.mean())
    out["selective_accuracy"] = float(correct[~ab].mean()) if (~ab).any() else float("nan")
    # citations
    cites = [r for r in rows if r["pred"] != "NOT ENOUGH INFO" and r.get("cited") is not None]
    with_cite = [r for r in cites if r["cited"]]
    out["cited_verdict_rate"] = len(with_cite) / len(cites) if cites else float("nan")
    gold_hits = []
    for r in with_cite:
        if r["label"] != "NOT ENOUGH INFO":
            gold = {s for g in r["evidence_sets"] for s in g}
            gold_hits.append(np.mean([c in gold for c in r["cited"]]))
    out["cited_gold_precision"] = float(np.mean(gold_hits)) if gold_hits else float("nan")
    out["invalid_citations_per_claim"] = float(np.mean([r.get("invalid_citations", 0) for r in rows]))
    out["downgraded_rate"] = float(np.mean([r.get("downgraded", False) for r in rows]))
    # retrieval quality is the same for every retrieval system; computed once per row set
    out["evidence_recall_at5"] = (float(np.mean([evidence_hit(r["evidence_sets"], r.get("retrieved_ids", [])[:5])
                                                  for r in ver])) if ver else float("nan"))
    return out


def failure_modes(rows):
    """Coarse error buckets used in the error analysis section."""
    b = {"retrieval_miss": 0, "reasoning_with_gold": 0, "false_nei": 0, "missed_nei": 0, "correct": 0}
    for r in rows:
        if r["pred"] == r["label"]:
            b["correct"] += 1
        elif r["label"] == "NOT ENOUGH INFO":
            b["missed_nei"] += 1
        elif not evidence_hit(r["evidence_sets"], r.get("retrieved_ids", [])[:5]):
            b["retrieval_miss"] += 1
        elif r["pred"] == "NOT ENOUGH INFO":
            b["false_nei"] += 1
        else:
            b["reasoning_with_gold"] += 1
    return b

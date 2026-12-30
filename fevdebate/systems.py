"""All compared systems. Each returns a prediction dict with the same fields."""
import json
import re
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from . import prompts as P
from .data import LABELS

_CITE = re.compile(r"\bE(\d+)\b")


def norm_label(x):
    x = (x or "").upper().replace("_", " ").strip()
    if x.startswith("SUPPORT"):
        return "SUPPORTS"
    if x.startswith("REFUT"):
        return "REFUTES"
    return "NOT ENOUGH INFO"


def parse_json(text):
    """Pull the last JSON object out of a model reply; tolerant of chatter around it.

    Small models often write evidence lists as [E1, E2] without quotes, which is not
    valid JSON, so bare E ids are quoted before parsing.
    """
    text = text.strip()
    for candidate in (text, _quote_ids(text)):
        try:
            return json.loads(candidate)
        except Exception:
            pass
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        for candidate in (m.group(0), _quote_ids(m.group(0))):
            try:
                return json.loads(candidate)
            except Exception:
                continue
    return _regex_fields(text)


def _quote_ids(text):
    """Quote bare E ids inside [...] lists only (not inside rationale strings)."""
    def fix(m):
        return re.sub(r'(?<!["\w])(E\d+)(?!["\w])', r'"\1"', m.group(0))
    return re.sub(r"\[[^\[\]\"]*\]", fix, text)


def _regex_fields(text):
    """Last resort for replies whose JSON is broken (e.g. an unquoted rationale)."""
    out = {}
    m = list(re.finditer(r'"verdict"\s*:\s*"([A-Za-z _]+)"', text))
    if not m:
        return out
    tail = text[m[-1].start():]
    out["verdict"] = m[-1].group(1)
    c = re.search(r'"confidence"\s*:\s*([0-9.]+)', tail)
    if c:
        out["confidence"] = c.group(1)
    e = re.search(r'"evidence"\s*:\s*\[([^\]]*)\]', tail)
    if e:
        out["evidence"] = re.findall(r"E\d+", e.group(1))
    a = re.search(r'"abstain"\s*:\s*(true|false)', tail)
    if a:
        out["abstain"] = a.group(1) == "true"
    return out


def _conf(x, default=0.5):
    try:
        return float(min(1.0, max(0.0, float(x))))
    except Exception:
        return default


def cited_ids(items, ev):
    """Map E-ids (from a list or free text) to sentence ids. Returns (valid, n_invalid)."""
    if isinstance(items, str):
        nums = _CITE.findall(items)
    else:
        nums = [_CITE.search(str(i)).group(1) if _CITE.search(str(i)) else str(i).strip()
                for i in (items or [])]
    valid, bad = [], 0
    for n in nums:
        if n.isdigit() and 1 <= int(n) <= len(ev):
            sid = ev[int(n) - 1]["id"]
            if sid not in valid:
                valid.append(sid)
        else:
            bad += 1
    return valid, bad


class Tracker:
    def __init__(self, llm, on_step=None):
        self.llm, self.calls = llm, []
        self.on_step = on_step

    def __call__(self, messages, max_tokens, json_mode=False, role=""):
        if self.on_step is not None:
            self.on_step(role)
        start = time.monotonic()
        r = self.llm.chat(messages, max_tokens=max_tokens, json_mode=json_mode)
        if self.on_step is not None:
            self.on_step(role, elapsed=time.monotonic() - start, cached=r.get("cached", False))
        self.calls.append({"role": role, **{k: r[k] for k in
                           ("prompt_tokens", "completion_tokens", "latency")}})
        return r["text"]

    def stats(self):
        return {"calls": len(self.calls),
                "prompt_tokens": sum(c["prompt_tokens"] for c in self.calls),
                "completion_tokens": sum(c["completion_tokens"] for c in self.calls),
                "latency": sum(c["latency"] for c in self.calls)}


def _finish(verdict_json, ev, tracker, cite_required, transcript):
    verdict = norm_label(verdict_json.get("verdict"))
    cited, invalid = cited_ids(verdict_json.get("evidence", []), ev)
    downgraded = False
    if cite_required and verdict != "NOT ENOUGH INFO" and not cited:
        verdict, downgraded = "NOT ENOUGH INFO", True
    return {"pred": verdict,
            "confidence": _conf(verdict_json.get("confidence")),
            "abstain": bool(verdict_json.get("abstain", False)),
            "cited": cited, "invalid_citations": invalid, "downgraded": downgraded,
            "rationale": str(verdict_json.get("rationale", ""))[:500],
            "transcript": transcript, **tracker.stats()}


# ---------------------------------------------------------------- baselines

class TfidfLR:
    """Claim-only classifier. It never sees evidence, so it measures how far surface
    wording alone gets on FEVER (the 'style instead of truth' problem)."""
    name = "tfidf_lr"

    def fit(self, train, dev, Cs=(0.25, 1.0, 4.0)):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = self.vec.fit_transform([r["claim"] for r in train])
        y = [r["label"] for r in train]
        Xd = self.vec.transform([r["claim"] for r in dev])
        yd = [r["label"] for r in dev]
        best = None
        for C in Cs:
            m = LogisticRegression(C=C, max_iter=2000).fit(X, y)
            f = f1_score(yd, m.predict(Xd), average="macro")
            if best is None or f > best[0]:
                best = (f, C, m)
        self.dev_f1, self.C, self.model = best
        return self

    def predict(self, ex, ev):
        p = self.model.predict_proba(self.vec.transform([ex["claim"]]))[0]
        i = int(np.argmax(p))
        return {"pred": self.model.classes_[i], "confidence": float(p[i]), "abstain": False,
                "cited": [], "invalid_citations": 0, "downgraded": False, "rationale": "",
                "transcript": {}, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "latency": 0.0}


class ZeroShot:
    name = "zero_shot"

    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def predict(self, ex, ev):
        t = Tracker(self.llm)
        out = parse_json(t(P.zero_shot(ex["claim"]), 200, True, "single"))
        return _finish(out, [], t, False, {"single": out})


class RagSingle:
    name = "rag_single"

    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def predict(self, ex, ev):
        t = Tracker(self.llm)
        out = parse_json(t(P.rag_single(ex["claim"], ev), 250, True, "single"))
        return _finish(out, ev, t, False, {"single": out})


class RagEqualToken:
    """Single agent whose output budget matches the debate (controls for compute)."""
    name = "rag_equal_token"

    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def predict(self, ex, ev):
        t = Tracker(self.llm)
        text = t(P.rag_equal_token(ex["claim"], ev), self.cfg.get("equal_token_budget", 700),
                 False, "single")
        out = parse_json(text)
        return _finish(out, ev, t, False, {"reasoning": text})


# ---------------------------------------------------------------- debate

class Debate:
    """Claim analyser -> support agent -> challenge agent -> judge (one exchange).

    Variants used for the ablations:
      challenge=False   no challenge agent
      debate=False      analyser + judge only (no arguments at all)
      cite=False        no citation rule in prompts and no citation check on the verdict
    """

    def __init__(self, llm, cfg, name="debate", challenge=True, debate=True, cite=True):
        self.llm, self.cfg, self.name = llm, cfg, name
        self.challenge, self.debate, self.cite = challenge, debate, cite

    def predict(self, ex, ev, *, on_step=None):
        t = Tracker(self.llm, on_step)
        claim = ex["claim"]
        a = parse_json(t(P.analyzer(claim), 150, True, "analyzer"))
        props = [str(p) for p in a.get("propositions", []) if str(p).strip()][:4] or [claim]
        sup = cha = None
        if self.debate:
            sup = t(P.support_agent(claim, props, ev, self.cite), 220, False, "support")
            if self.challenge:
                cha = t(P.challenge_agent(claim, props, ev, sup, self.cite), 220, False, "challenge")
        j = parse_json(t(P.judge(claim, props, ev, sup, cha, self.cite), 250, True, "judge"))
        tr = {"propositions": props, "support": sup, "challenge": cha, "judge": j}
        res = _finish(j, ev, t, self.cite, tr)
        # citations made by debaters that point to passages that do not exist
        bad = 0
        for arg in (sup, cha):
            if arg:
                bad += cited_ids(arg, ev)[1]
        res["invalid_citations"] += bad
        return res


def build_systems(names, llm, cfg):
    table = {
        "zero_shot": lambda: ZeroShot(llm, cfg),
        "rag_single": lambda: RagSingle(llm, cfg),
        "rag_equal_token": lambda: RagEqualToken(llm, cfg),
        "debate": lambda: Debate(llm, cfg, "debate"),
        "abl_no_challenge": lambda: Debate(llm, cfg, "abl_no_challenge", challenge=False),
        "abl_no_debate": lambda: Debate(llm, cfg, "abl_no_debate", debate=False),
        "abl_no_citation": lambda: Debate(llm, cfg, "abl_no_citation", cite=False),
    }
    return [table[n]() for n in names if n in table]

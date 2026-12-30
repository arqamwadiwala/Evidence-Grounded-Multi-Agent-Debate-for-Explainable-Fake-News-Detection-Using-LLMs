"""Minimal LLM client for Ollama (default) or any OpenAI-compatible endpoint.

Every call is cached in SQLite, keyed by model + messages + decoding settings,
so a crashed run resumes where it stopped and reruns give identical outputs.
Latency and token counts from the original call are stored with the response.
"""
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from urllib.parse import urlsplit

import requests

logger = logging.getLogger(__name__)


class LLM:
    def __init__(self, backend="ollama", model="llama3.1:8b", base_url=None,
                 temperature=0.0, seed=42, num_ctx=8192, cache_path="cache/llm.sqlite",
                 timeout=600, timeout_retries=0):
        self.backend, self.model = backend, model
        self.base_url = base_url or ("http://localhost:11434" if backend == "ollama"
                                     else "https://api.openai.com/v1")
        self.temperature, self.seed, self.num_ctx, self.timeout = temperature, seed, num_ctx, timeout
        self.timeout_retries = timeout_retries
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def _key(self, messages, max_tokens, json_mode):
        blob = json.dumps([self.backend, self.model, self.temperature, self.seed,
                           max_tokens, json_mode, messages], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _post(self, path, **kwargs):
        for attempt in range(self.timeout_retries + 1):
            try:
                return requests.post(f"{self.base_url}{path}", timeout=self.timeout, **kwargs)
            except requests.exceptions.Timeout:
                if attempt == self.timeout_retries:
                    raise
                logger.warning("[debate] %s request timed out after %ss, retrying (%s/%s)",
                               self.model, self.timeout, attempt + 1, self.timeout_retries)

    def chat(self, messages, max_tokens=400, json_mode=False):
        """Returns {"text", "prompt_tokens", "completion_tokens", "latency", "cached"}."""
        key = self._key(messages, max_tokens, json_mode)
        with self.lock:
            row = self.db.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
        if row:
            out = json.loads(row[0])
            out["cached"] = True
            return out
        t0 = time.time()
        if self.backend == "ollama":
            body = {"model": self.model, "messages": messages, "stream": False,
                    "options": {"temperature": self.temperature, "seed": self.seed,
                                "num_ctx": self.num_ctx, "num_predict": max_tokens}}
            if json_mode:
                body["format"] = "json"
            r = self._post("/api/chat", json=body)
            r.raise_for_status()
            d = r.json()
            out = {"text": d["message"]["content"],
                   "prompt_tokens": d.get("prompt_eval_count", 0),
                   "completion_tokens": d.get("eval_count", 0)}
        else:
            body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                    "max_tokens": max_tokens}
            if urlsplit(self.base_url).hostname != "generativelanguage.googleapis.com":
                body["seed"] = self.seed
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
            r = self._post("/chat/completions", json=body, headers=headers)
            r.raise_for_status()
            d = r.json()
            u = d.get("usage", {})
            out = {"text": d["choices"][0]["message"]["content"],
                   "prompt_tokens": u.get("prompt_tokens", 0),
                   "completion_tokens": u.get("completion_tokens", 0)}
        out["latency"] = time.time() - t0
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (key, json.dumps(out)))
            self.db.commit()
        out["cached"] = False
        return out


class MockLLM:
    """Deterministic stand-in used only by the unit tests (no network, no model)."""

    def __init__(self):
        self.model = "mock"

    def chat(self, messages, max_tokens=400, json_mode=False):
        user = messages[-1]["content"]
        claim = user.split("CLAIM:", 1)[-1].split("\n", 1)[0].lower()
        if "not" in claim or "never" in claim:
            verdict = "REFUTES"
        elif "maybe" in claim:
            verdict = "NOT ENOUGH INFO"
        else:
            verdict = "SUPPORTS"
        if "PROPOSITIONS" in messages[0]["content"]:
            text = json.dumps({"propositions": [claim.strip()]})
        elif json_mode or "JSON" in user:
            text = json.dumps({"verdict": verdict, "confidence": 0.7, "evidence": ["E1"],
                               "abstain": False, "rationale": "mock"})
        else:
            text = f"The passage [E1] is relevant. VERDICT LEANING: {verdict}"
        return {"text": text, "prompt_tokens": len(user) // 4,
                "completion_tokens": len(text) // 4, "latency": 0.01, "cached": False}

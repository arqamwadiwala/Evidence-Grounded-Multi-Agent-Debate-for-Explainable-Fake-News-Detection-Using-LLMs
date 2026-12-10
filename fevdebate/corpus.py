"""Builds the fixed passage corpus from the FEVER Wikipedia dump.

Indexing all 5.4M pages is not practical on a laptop, so we build a closed corpus:
every page cited as evidence anywhere in paper_dev or paper_test, plus a fixed,
hash-selected set of random distractor pages. The same corpus file is used by
every system, which is what makes the comparisons controlled.
"""
import hashlib
import io
import json
import os
import re
import zipfile

from .data import read_jsonl

_BRACKETS = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
             "-LCB-": "{", "-RCB-": "}", "-COLON-": ":"}


def clean(text):
    for k, v in _BRACKETS.items():
        text = text.replace(k, v)
    text = re.sub(r"\s+([,.;:!?)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def title_text(page_id):
    return clean(page_id.replace("_", " "))


def parse_lines(lines_field):
    """FEVER 'lines' field -> {sent_id: sentence}."""
    out = {}
    for row in lines_field.split("\n"):
        parts = row.split("\t")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
            out[int(parts[0])] = clean(parts[1])
    return out


def _keep_random(page_id, rate_per_million):
    h = int(hashlib.md5(page_id.encode("utf-8")).hexdigest()[:8], 16)
    return h % 1_000_000 < rate_per_million


def build_corpus(wiki_zip, split_paths, out_path, distractor_rate_per_million=4000):
    """Writes one JSON line per sentence: {"id": "Page::k", "page", "sent", "text"}."""
    wanted = set()
    for p in split_paths:
        for ex in read_jsonl(p):
            for group in ex.get("evidence", []):
                for ev in group:
                    if ev[2] is not None:
                        wanted.add(ev[2])
    print(f"[corpus] {len(wanted)} evidence pages required")
    n_pages = n_sent = 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp_path = out_path + ".part"
    with zipfile.ZipFile(wiki_zip) as z, open(tmp_path, "w", encoding="utf-8") as out:
        # the official zip also ships macOS metadata files (__MACOSX/._wiki-001.jsonl)
        names = sorted(n for n in z.namelist() if n.endswith(".jsonl")
                       and "__MACOSX" not in n and not os.path.basename(n).startswith("._"))
        for name in names:
            with z.open(name) as fh:
                for raw in io.TextIOWrapper(fh, encoding="utf-8", errors="replace"):
                    # cheap prefilter on the id before parsing the whole line
                    m = re.match(r'\{"id": "((?:[^"\\]|\\.)*)"', raw)
                    if not m:
                        continue
                    pid = json.loads('"' + m.group(1) + '"')
                    if not pid or (pid not in wanted and not _keep_random(pid, distractor_rate_per_million)):
                        continue
                    page = json.loads(raw)
                    sents = parse_lines(page.get("lines", ""))
                    if not sents:
                        continue
                    n_pages += 1
                    for k, s in sents.items():
                        out.write(json.dumps({"id": f"{pid}::{k}", "page": pid, "sent": k,
                                              "text": s}, ensure_ascii=False) + "\n")
                        n_sent += 1
            print(f"  {name}: {n_pages} pages / {n_sent} sentences so far", flush=True)
    os.replace(tmp_path, out_path)
    with open(out_path + ".ok", "w") as f:
        f.write(f"{n_pages} {n_sent}\n")
    print(f"[corpus] done: {n_pages} pages, {n_sent} sentences -> {out_path}")


def load_corpus(path):
    sents = list(read_jsonl(path))
    pages = {}
    for s in sents:
        pages.setdefault(s["page"], []).append(s)
    return sents, pages

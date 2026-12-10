"""FEVER loading, label handling and the fixed balanced samples we evaluate on."""
import json
import os
import random
import urllib.request

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]

# Official FEVER 1.0 files. paper_dev / paper_test are the labelled halves of the
# original shared-task dev set (Thorne et al., 2018); the blind test set has no
# public labels, so paper_test plays the role of our held-out test set.
FEVER_URLS = {
    "train.jsonl": "https://fever.ai/download/fever/train.jsonl",
    "paper_dev.jsonl": "https://fever.ai/download/fever/paper_dev.jsonl",
    "paper_test.jsonl": "https://fever.ai/download/fever/paper_test.jsonl",
    "wiki-pages.zip": "https://fever.ai/download/fever/wiki-pages.zip",
}


def download(data_dir, names=None):
    os.makedirs(data_dir, exist_ok=True)
    for name, url in FEVER_URLS.items():
        if names and name not in names:
            continue
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            print(f"[skip] {name} already present")
            continue
        print(f"[download] {url}")
        tmp = path + ".part"
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done/1e6:.0f}/{total/1e6:.0f} MB", end="", flush=True)
        os.replace(tmp, path)
        print()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def evidence_sets(example):
    """Gold evidence as a list of sets of 'Page::sent' ids (empty for NEI)."""
    out = []
    for group in example.get("evidence", []):
        s = set()
        for ev in group:
            page, sent = ev[2], ev[3]
            if page is not None and sent is not None:
                s.add(f"{page}::{sent}")
        if s:
            out.append(sorted(s))
    return out


def load_split(path):
    rows = []
    for ex in read_jsonl(path):
        rows.append({
            "id": ex["id"],
            "claim": ex["claim"],
            "label": ex["label"],
            "evidence_sets": evidence_sets(ex),
        })
    return rows


def balanced_sample(rows, n, seed):
    """n claims, as equal as possible across the three labels, fixed by seed."""
    rng = random.Random(seed)
    per = n // len(LABELS)
    out = []
    for lab in LABELS:
        pool = [r for r in rows if r["label"] == lab]
        rng.shuffle(pool)
        out.extend(pool[:per])
    rng.shuffle(out)
    return out

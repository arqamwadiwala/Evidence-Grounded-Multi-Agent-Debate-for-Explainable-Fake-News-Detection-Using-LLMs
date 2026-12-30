"""Small Streamlit demo: type a claim, see the evidence, the debate and the verdict.

    streamlit run app.py
Pass --api after Streamlit's argument separator to select Gemini.
"""
import argparse

import streamlit as st
from requests.exceptions import HTTPError, RequestException, Timeout

from fevdebate.cli import DEFAULT_CFG, load_cfg, make_llm, p
from fevdebate.retrieval import Retriever
from fevdebate.systems import build_systems

STAGES = {
    "analyzer": "Analyzing claim",
    "support": "Building support case",
    "challenge": "Checking counterarguments",
    "judge": "Writing verdict",
}

parser = argparse.ArgumentParser(description="Run the claim verification demo.")
parser.add_argument("--api", action="store_true", help="Use Gemini with OPENAI_API_KEY")
parser.add_argument("--wiki-2026", action="store_true", help="Use the 2026 Wikipedia index")
args = parser.parse_args()

cfg = load_cfg(DEFAULT_CFG)
if args.api:
    cfg["llm"].update(load_cfg("configs/gemini.json"))
if args.wiki_2026:
    cfg["work_dir"] = p(cfg, "wiki-2026")
st.set_page_config(page_title="Evidence-grounded debate", layout="wide")
st.title("Evidence-grounded multi-agent fact checking")
st.caption("Research prototype. Verdicts come only from a fixed Wikipedia sample and can be wrong.")


@st.cache_resource
def load():
    return Retriever.load(p(cfg, "retriever.pkl")), build_systems(["debate"], make_llm(cfg), cfg)[0]


retriever, debate = load()
claim = st.text_input("Claim", "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.")
if st.button("Check claim") and claim.strip():
    status = st.status("Retrieving evidence…", expanded=True)
    ev = retriever.retrieve(claim, cfg["retrieval"]["k"])
    model = cfg["llm"]["model"]

    def show_step(role, *, elapsed=None, cached=False):
        stage = STAGES[role]
        if elapsed is None:
            status.update(label=f"{stage}… · {model}")
            print(f"[debate] {stage} started ({model})", flush=True)
        else:
            detail = "cached" if cached else f"{elapsed:.1f}s"
            message = f"{stage} finished ({detail})"
            status.write(message)
            print(f"[debate] {message}", flush=True)

    try:
        out = debate.predict({"claim": claim}, ev, on_step=show_step)
    except RequestException as exc:
        if isinstance(exc, Timeout):
            message = "The model request timed out. Click Check claim to retry."
        elif isinstance(exc, HTTPError) and exc.response is not None:
            code = exc.response.status_code
            message = f"The model rejected the request (HTTP {code})."
            if code == 429:
                message += " The API rate limit or quota was reached."
        else:
            message = "The connection to the model failed. Click Check claim to retry."
        print(f"[debate] {message}", flush=True)
        status.update(state="error")
        status.error(message)
        st.stop()

    status.update(label=f"Debate complete · {model}", state="complete", expanded=False)
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Evidence")
        for i, e in enumerate(ev):
            mark = " (cited)" if e["id"] in out["cited"] else ""
            st.markdown(f"**E{i+1}** · *{e['page'].replace('_', ' ')}*{mark}  \n{e['text']}")
        st.subheader("Propositions")
        for pr in out["transcript"]["propositions"]:
            st.markdown(f"- {pr}")
    with right:
        st.subheader("Support agent")
        st.write(out["transcript"]["support"])
        st.subheader("Challenge agent")
        st.write(out["transcript"]["challenge"])
        st.subheader(f"Verdict: {out['pred']}")
        st.write(f"Confidence {out['confidence']:.2f} · abstain: {out['abstain']} · "
                 f"{out['calls']} calls · {out['prompt_tokens'] + out['completion_tokens']} tokens")
        st.write(out["rationale"])

"""Small Streamlit demo: type a claim, see the evidence, the debate and the verdict.

    streamlit run app.py
Needs `python -m fevdebate.cli index` to have been run first and Ollama running.
"""
import json

import streamlit as st

from fevdebate.cli import make_llm, p
from fevdebate.retrieval import Retriever
from fevdebate.systems import build_systems

cfg = json.load(open("configs/default.json"))
st.set_page_config(page_title="Evidence-grounded debate", layout="wide")
st.title("Evidence-grounded multi-agent fact checking")
st.caption("Research prototype. Verdicts come only from a fixed Wikipedia sample and can be wrong.")


@st.cache_resource
def load():
    return Retriever.load(p(cfg, "retriever.pkl")), build_systems(["debate"], make_llm(cfg), cfg)[0]


retriever, debate = load()
claim = st.text_input("Claim", "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.")
if st.button("Check claim") and claim.strip():
    ev = retriever.retrieve(claim, cfg["retrieval"]["k"])
    with st.spinner("Agents are debating..."):
        out = debate.predict({"claim": claim}, ev)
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

"""Prompt templates. Evidence is shown to agents as E1..Ek so small models can cite it."""

LABEL_HELP = ("SUPPORTS = the evidence shows the claim is true; "
              "REFUTES = the evidence shows the claim is false; "
              "NOT ENOUGH INFO = the evidence does not settle it either way.")

JSON_VERDICT = ('Reply with JSON only: {"verdict": "SUPPORTS" | "REFUTES" | "NOT ENOUGH INFO", '
                '"confidence": number between 0 and 1, "evidence": [list of E ids you relied on], '
                '"abstain": true if you are too unsure to give a verdict, "rationale": one sentence}')


def fmt_evidence(ev):
    return "\n".join(f"[E{i+1}] ({e['page'].replace('_', ' ')}) {e['text']}" for i, e in enumerate(ev)) or "(none)"


def zero_shot(claim):
    sys = "You are a careful fact-checker. " + LABEL_HELP
    user = (f"CLAIM: {claim}\n\nUsing only your own knowledge, judge the claim.\n"
            'Reply with JSON only: {"verdict": ..., "confidence": number between 0 and 1, '
            '"abstain": true/false, "rationale": one sentence}')
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def rag_single(claim, ev, cite=True):
    sys = ("You are a careful fact-checker. Judge the claim using ONLY the evidence passages. "
           + LABEL_HELP)
    rule = "Cite the passages you used by their E ids. " if cite else ""
    user = f"CLAIM: {claim}\n\nEVIDENCE:\n{fmt_evidence(ev)}\n\n{rule}{JSON_VERDICT}"
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def rag_equal_token(claim, ev):
    """Single agent given roughly the same output budget as the whole debate."""
    sys = ("You are a careful fact-checker. Judge the claim using ONLY the evidence passages. "
           + LABEL_HELP)
    user = (f"CLAIM: {claim}\n\nEVIDENCE:\n{fmt_evidence(ev)}\n\n"
            "First, break the claim into its checkable parts. Then write the strongest case "
            "that the evidence supports the claim, citing E ids. Then write the strongest case "
            "against it, pointing out contradictions or missing evidence. Finally weigh both.\n"
            "End your answer with a line containing JSON only: " + JSON_VERDICT.split(": ", 1)[1])
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def analyzer(claim):
    sys = ("You split claims into PROPOSITIONS: short, independently checkable factual "
           "statements. Do not judge them.")
    user = (f"CLAIM: {claim}\n\nList the checkable propositions in the claim. "
            'Reply with JSON only: {"propositions": ["...", "..."]}')
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def support_agent(claim, props, ev, cite=True):
    sys = ("You are the SUPPORT agent in a fact-checking debate. Make the strongest honest "
           "case that the evidence supports the claim. You may only use the evidence passages, "
           "never outside knowledge. If the evidence does not support the claim, say so plainly.")
    rule = ("Every factual statement you make must cite a passage like [E2]. "
            if cite else "")
    user = (f"CLAIM: {claim}\nPROPOSITIONS TO CHECK: {'; '.join(props)}\n\n"
            f"EVIDENCE:\n{fmt_evidence(ev)}\n\n{rule}Write at most 120 words.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def challenge_agent(claim, props, ev, support_arg, cite=True):
    sys = ("You are the CHALLENGE agent in a fact-checking debate. Look for passages that "
           "contradict the claim, for parts of the claim that no passage covers, and for "
           "weak or wrongly cited steps in the support agent's argument. Use only the "
           "evidence passages. If the support argument is actually sound, admit it.")
    rule = "Cite passages like [E3] for every factual statement. " if cite else ""
    user = (f"CLAIM: {claim}\nPROPOSITIONS TO CHECK: {'; '.join(props)}\n\n"
            f"EVIDENCE:\n{fmt_evidence(ev)}\n\nSUPPORT AGENT SAID:\n{support_arg}\n\n"
            f"{rule}Write at most 120 words.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def judge(claim, props, ev, support_arg=None, challenge_arg=None, cite=True):
    sys = ("You are the JUDGE in a fact-checking debate. Decide using ONLY the evidence "
           "passages. Arguments from the agents are not evidence; check every citation "
           "they make against the passages yourself. " + LABEL_HELP)
    parts = [f"CLAIM: {claim}", f"PROPOSITIONS: {'; '.join(props)}", "",
             f"EVIDENCE:\n{fmt_evidence(ev)}"]
    if support_arg is not None:
        parts.append(f"\nSUPPORT AGENT:\n{support_arg}")
    if challenge_arg is not None:
        parts.append(f"\nCHALLENGE AGENT:\n{challenge_arg}")
    rule = ("A SUPPORTS or REFUTES verdict must cite at least one passage that directly "
            "shows it. " if cite else "")
    parts.append(f"\n{rule}{JSON_VERDICT}")
    return [{"role": "system", "content": sys}, {"role": "user", "content": "\n".join(parts)}]

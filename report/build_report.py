"""Builds the IEEE conference-format report (Word) from results/summary_test.json.

    python report/build_report.py                 # uses results/summary_test.json if present
    python report/build_report.py --out report/Project_Report.docx

All numbers in the Results section are read from the summary file, so the text
always matches what was actually run. Without a summary file the tables and
result sentences are marked as pending.
"""
import argparse
import copy
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "template", "ieee_conference_template.docx")
FIG_DIR = os.path.join(HERE, "figures")

NAMES = {
    "tfidf_lr": "TF-IDF + LR (claim only)",
    "zero_shot": "Zero-shot LLM",
    "rag_single": "Single-agent RAG",
    "rag_equal_token": "Single-agent RAG, equal tokens",
    "debate": "Debate (full)",
    "abl_no_challenge": "Debate w/o challenge agent",
    "abl_no_debate": "Debate w/o arguments",
    "abl_no_citation": "Debate w/o citation rule",
}
SHORT = {"zero_shot": "Zero-shot", "rag_single": "RAG", "rag_equal_token": "RAG eq.",
         "debate": "Debate", "abl_no_challenge": "\u2212challenge", "abl_no_debate": "\u2212args",
         "abl_no_citation": "\u2212cite"}
MAIN = ["tfidf_lr", "zero_shot", "rag_single", "rag_equal_token", "debate"]
ABL = ["debate", "abl_no_challenge", "abl_no_debate", "abl_no_citation"]
PENDING = "[pending]"

REFERENCES = [
    'W. Y. Wang, "‘Liar, liar pants on fire’: A new benchmark dataset for fake news detection," in Proc. 55th Annu. Meeting Assoc. Comput. Linguistics (Vol. 2), 2017, pp. 422–426.',
    'J. Thorne, A. Vlachos, C. Christodoulopoulos, and A. Mittal, "FEVER: A large-scale dataset for fact extraction and VERification," in Proc. NAACL-HLT, vol. 1, 2018, pp. 809–819.',
    'T. Schuster, D. Shah, Y. J. S. Yeo, D. Roberto Filizzola Ortiz, E. Santus, and R. Barzilay, "Towards debiasing fact verification models," in Proc. EMNLP-IJCNLP, 2019, pp. 3419–3425.',
    'P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in Advances in Neural Information Processing Systems, vol. 33, 2020, pp. 9459–9474.',
    'Y. Du, S. Li, A. Torralba, J. B. Tenenbaum, and I. Mordatch, "Improving factuality and reasoning in language models through multiagent debate," in Proc. 41st Int. Conf. Machine Learning, PMLR vol. 235, 2024, pp. 11733–11763.',
    'T. Liang et al., "Encouraging divergent thinking in large language models through multi-agent debate," in Proc. EMNLP, 2024.',
    'Y. Nie, H. Chen, and M. Bansal, "Combining fact extraction and verification with neural semantic matching networks," in Proc. AAAI Conf. Artificial Intelligence, vol. 33, 2019, pp. 6859–6866.',
    'A. Pratapa, S. M. Jayanthi, and K. Nerella, "Constrained fact verification for FEVER," in Proc. EMNLP, 2020, pp. 7826–7832.',
    'S. Min et al., "FActScore: Fine-grained atomic evaluation of factual precision in long form text generation," in Proc. EMNLP, 2023, pp. 12076–12100.',
    'S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," Foundations and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009.',
    'A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.',
    'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. 34th Int. Conf. Machine Learning, PMLR vol. 70, 2017, pp. 1321–1330.',
    'Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in Advances in Neural Information Processing Systems, vol. 30, 2017.',
]


# ------------------------------------------------------------------ helpers

def f3(x):
    return PENDING if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def pct(x):
    return PENDING if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100*x:.1f}%"


class Report:
    def __init__(self, summary, meta):
        self.S = summary
        self.sys = summary["systems"] if summary else {}
        self.meta = meta
        self.doc = Document(TEMPLATE)
        body = self.doc.element.body
        paras = self.doc.paragraphs
        self.sect_title = copy.deepcopy(paras[2]._p.pPr.find(qn("w:sectPr")))
        self.sect_auth = copy.deepcopy(paras[4]._p.pPr.find(qn("w:sectPr")))
        self.sect_auth.find(qn("w:cols")).set(qn("w:num"), "2")
        self.sect_body = copy.deepcopy(paras[99]._p.pPr.find(qn("w:sectPr")))
        self.tbl_proto = copy.deepcopy(self.doc.tables[0]._tbl)
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        self.fig_n = 0
        self.styles = {st.name: st for st in self.doc.styles}

    def st(self, name):
        return self.styles[name]

    # -- low-level
    def para(self, text="", style="Body Text", runs=None):
        p = self.doc.add_paragraph(style=self.st(style))
        if runs:
            for t, kw in runs:
                r = p.add_run(t)
                r.bold = kw.get("b")
                r.italic = kw.get("i")
                if kw.get("pending"):
                    r.font.highlight_color = 7  # yellow
        elif text:
            self._add_text(p, text)
        return p

    def _add_text(self, p, text):
        # highlight any pending marker so it is impossible to miss
        parts = text.split(PENDING)
        for i, part in enumerate(parts):
            if part:
                p.add_run(part)
            if i < len(parts) - 1:
                r = p.add_run(PENDING)
                r.font.highlight_color = 7

    def end_section(self, sect):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        p._p.get_or_add_pPr().append(copy.deepcopy(sect))
        return p

    def h1(self, t):
        self.para(t, "Heading 1")

    def h2(self, t):
        self.para(t, "Heading 2")

    def table(self, title, header, rows, widths):
        self.para(title, "table head")
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "bottom", "insideH", "left", "right", "insideV"):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), "4")
            b.set(qn("w:color"), "000000")
            borders.append(b)
        tblPr.append(borders)
        t.autofit = False
        grid = t._tbl.tblGrid
        for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[j] * 1440)))
        tw = OxmlElement("w:tblW")
        tw.set(qn("w:w"), str(int(sum(widths) * 1440)))
        tw.set(qn("w:type"), "dxa")
        for old in tblPr.findall(qn("w:tblW")):
            tblPr.remove(old)
        tblPr.append(tw)
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblPr.append(lay)
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Inches(w)
        for j, h in enumerate(header):
            c = t.rows[0].cells[j]
            c.paragraphs[0].style = self.st("table col head")
            self._add_text(c.paragraphs[0], h)
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                c = t.rows[i + 1].cells[j]
                c.paragraphs[0].style = self.st("table copy")
                if j > 0:
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                self._add_text(c.paragraphs[0], str(v))
        sp = self.doc.add_paragraph(style=self.st("Normal"))
        sp.paragraph_format.space_after = Pt(2)
        return t

    def figure(self, path, caption, width=3.3):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=Inches(width))
        self.para(caption, "figure caption")

    # -- numbers
    def m(self, sys_, key):
        return self.sys.get(sys_, {}).get(key)

    def have(self, *names):
        return all(n in self.sys for n in names)


# ------------------------------------------------------------------ figures

def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(3.4, 2.15), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, t, fc="#ffffff"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fc, ec="#222222", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.2,
                family="serif")

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#222222",
                                    mutation_scale=7))

    box(0.1, 4.9, 2.2, 1.0, "Claim")
    box(3.0, 4.9, 3.0, 1.0, "BM25 retrieval\n(closed corpus)", "#eeeeee")
    box(6.7, 4.9, 3.2, 1.0, "Shared evidence\nE1 … E5", "#eeeeee")
    box(0.1, 2.9, 2.6, 1.1, "Claim analyzer\n(propositions)")
    box(3.4, 2.9, 2.6, 1.1, "Support agent\n(cites E ids)")
    box(6.7, 2.9, 3.2, 1.1, "Challenge agent\n(contradictions,\ngaps)")
    box(2.2, 0.4, 5.6, 1.4, "Judge: verdict + confidence\n+ cited evidence + abstain\n"
                            "(no valid citation → NEI)", "#dddddd")
    arr(2.3, 5.4, 3.0, 5.4)
    arr(6.0, 5.4, 6.7, 5.4)
    arr(1.2, 4.9, 1.4, 4.0)
    arr(2.7, 3.45, 3.4, 3.45)
    arr(6.0, 3.45, 6.7, 3.45)
    arr(8.3, 4.9, 8.3, 4.0)
    arr(4.7, 4.9, 4.7, 4.0)
    arr(1.4, 2.9, 3.2, 1.8)
    arr(4.7, 2.9, 4.9, 1.8)
    arr(8.3, 2.9, 6.8, 1.8)
    fig.tight_layout(pad=0.1)
    fig.savefig(path)
    plt.close(fig)


def fig_cost(R, path):
    names = [n for n in MAIN[1:] + ABL[1:] if n in R.sys]
    fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=300)
    for n in names:
        s = R.sys[n]
        x, y = s["mean_tokens"], s["macro_f1"]
        lo, hi = s["macro_f1_ci"]
        abl = n.startswith("abl")
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="s" if abl else "o",
                    ms=4.5, mfc="white" if abl else "#1f3b73", mec="#1f3b73",
                    ecolor="#9aa5bd", elinewidth=0.8, capsize=2)
        ax.annotate(SHORT[n],
                    (x, y), xytext=(4, 3), textcoords="offset points", fontsize=5.5,
                    family="serif")
    ax.set_xlabel("Mean tokens per claim (prompt + completion)", fontsize=6.5, family="serif")
    ax.set_ylabel("Macro-F1 (95% CI)", fontsize=6.5, family="serif")
    ax.tick_params(labelsize=6)
    ax.grid(alpha=0.25, lw=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ content

def build(summary, meta, out):
    R = Report(summary, meta)
    cfg = summary["config"] if summary else json.load(open(os.path.join(HERE, "..", "configs", "default.json")))
    model = cfg["llm"]["model"]
    n_test = cfg["sample"]["test_n"]
    n_dev = cfg["sample"]["dev_n"]
    corpus = (summary or {}).get("corpus", {})
    pages = f"{corpus['pages']:,}" if corpus else PENDING
    sentences = f"{corpus['sentences']:,}" if corpus else PENDING
    hw = meta.get("hardware") or "a single consumer laptop"
    recall = R.m("rag_single", "evidence_recall_at5")

    # ---------------- title + authors
    R.para(meta["title"], "paper title")
    n_a = len(meta["authors"])
    at = R.doc.add_table(rows=1, cols=n_a)
    at.alignment = WD_TABLE_ALIGNMENT.CENTER
    at.autofit = False
    for i, a in enumerate(meta["authors"]):
        c = at.rows[0].cells[i]
        c.width = Inches(7.0 / n_a)
        p = c.paragraphs[0]
        p.style = R.st("Author")
        lines = [a["name"], a["dept"], a["org"], a["city"]] + ([a["email"]] if a.get("email") else [])
        for k, line in enumerate(lines):
            r = p.add_run(line)
            if k < len(lines) - 1:
                r.add_break()
    for gc in at._tbl.tblGrid.findall(qn("w:gridCol")):
        gc.set(qn("w:w"), str(int(7.0 / n_a * 1440)))
    R.para("", "Normal")
    R.end_section(R.sect_title)

    # ---------------- abstract
    if R.have("debate", "rag_single"):
        d, s = R.sys["debate"], R.sys["rag_single"]
        cmp_ = R.S["paired"].get("debate_vs_rag_single", {})
        sig = cmp_ and (cmp_["lo"] > 0 or cmp_["hi"] < 0)
        res = (f"On a balanced sample of {n_test} FEVER claims, the full debate reached a macro-F1 "
               f"of {d['macro_f1']:.3f} against {s['macro_f1']:.3f} for a single agent using the "
               f"same evidence, a difference that was {'' if sig else 'not '}statistically reliable "
               f"under a paired bootstrap, while using about {d['mean_tokens']/max(s['mean_tokens'],1):.1f} "
               f"times as many tokens per claim.")
    else:
        res = (f"On a balanced sample of {n_test} FEVER claims, the full debate reached a macro-F1 "
               f"of {PENDING} against {PENDING} for a single agent using the same evidence.")
    R.para(style="Abstract", runs=[
        ("Abstract—", {"b": True, "i": True}),
        ("Language models are increasingly used to check claims, but a fluent answer is not the "
         "same as a verified one. We built and tested an evidence-grounded multi-agent debate for "
         "claim verification. A claim analyzer splits the claim into checkable parts, a support "
         "agent and a challenge agent argue only from a shared set of retrieved Wikipedia "
         "sentences, and a judge returns SUPPORTS, REFUTES or NOT ENOUGH INFO together with the "
         "sentences it relied on. A verdict without a valid citation is turned into NOT ENOUGH "
         "INFO. We compare the debate with a claim-only TF-IDF classifier, a zero-shot model, a "
         "single-agent retrieval-augmented model and a single agent given the same token budget, "
         f"all running the same open model ({model}) on the same evidence. " + res +
         " We also report the FEVER score, calibration, abstention, citation quality and an "
         "error breakdown, and we release the code so every number can be reproduced.", {}),
    ])
    R.para(style="Keywords", runs=[
        ("Keywords—", {"b": True, "i": True}),
        ("fact verification, fake news detection, multi-agent debate, large language models, "
         "retrieval, explainable AI, FEVER", {}),
    ])

    # ---------------- I. Introduction
    R.h1("Introduction")
    R.para("False and misleading claims spread quickly online, and checking them by hand does "
           "not scale. Early automatic detectors treated the problem as text classification: "
           "given a statement, predict how true it is from its wording [1]. The weakness of this "
           "approach is easy to see in practice. A classifier can learn that negations or "
           "certain topics tend to appear in false claims, and then score a claim without ever "
           "asking whether it is actually true. On FEVER [2], claim-only models do surprisingly "
           "well for exactly this reason [3].")
    R.para("Evidence-based verification asks a narrower and more useful question: do trusted "
           "sources support the claim, contradict it, or say nothing about it? Large language "
           "models (LLMs) can answer this when they are given the right passages [4], but they "
           "also write confidently when the passages are weak. Multi-agent debate has been "
           "proposed as a fix, on the idea that a second model arguing the other side will "
           "expose weak reasoning [5], [6]. What is less clear is whether the gain comes from "
           "the debate itself or simply from the extra retrieval and the extra tokens that a "
           "debate consumes.")
    R.para("This project tests that question directly. Every system we compare sees the same "
           "five retrieved sentences and uses the same model, and one baseline is given roughly "
           "the same output budget as the whole debate. We set out to answer three research "
           "questions. RQ1: does evidence-grounded debate improve macro-F1 over equally "
           "resourced single-agent baselines? RQ2: does it improve citation quality and "
           "abstention on claims the evidence cannot settle? RQ3: what does it cost in latency "
           "and tokens? Our contributions are a citation-constrained debate protocol, a "
           "controlled comparison with matched baselines and three ablations, and an open, "
           "reproducible pipeline that runs on a laptop with a free local model.")

    # ---------------- II. Related work
    R.h1("Related Work")
    R.para("LIAR [1] collected short political statements with six truthfulness grades and "
           "showed how hard the task is from text alone. FEVER [2] reframed the problem around "
           "evidence: each of its 185k claims is labelled SUPPORTS, REFUTES or NOT ENOUGH INFO "
           "against Wikipedia, and a system only gets full credit when it also returns a correct "
           "evidence set. Schuster et al. [3] later showed that many FEVER claims can be "
           "classified without evidence because of cue words in the claims, which is why we "
           "keep a claim-only classifier as a reference point rather than as a serious "
           "competitor.")
    R.para("Strong FEVER systems of the pre-LLM period chained document retrieval, sentence "
           "selection and a natural language inference model [7]. Pratapa et al. [8] restricted "
           "verification to the extracted evidence, which is the same spirit as our judge rule. "
           "Retrieval-augmented generation [4] gave LLMs access to external text and is now the "
           "default way to ground them. Du et al. [5] found that letting several model instances "
           "debate improved factuality and reasoning, and Liang et al. [6] argued that debate "
           "helps a model leave a wrong first answer. Neither work held retrieval and compute "
           "fixed across conditions in the way we need for claim verification. FActScore [9] "
           "checks long generated text against a knowledge source; we do not use it as a metric, "
           "but it shaped our decision to check citations instead of trusting them.")

    # ---------------- III. Method
    R.h1("Method")
    R.h2("Task and Data")
    R.para("We use FEVER 1.0 [2]. The official test labels are hidden, so we follow common "
           "practice and use the labelled paper_dev and paper_test halves of the shared-task "
           f"development set. We draw a fixed, label-balanced sample of {n_dev} paper_dev claims "
           f"for prompt checks and threshold choices, and {n_test} paper_test claims "
           f"({n_test // 3} per label) for the final numbers. The test sample was run once, after "
           "the prompts were frozen. The full FEVER training set (145,449 claims) is used only "
           "to train the TF-IDF baseline.")
    R.h2("Closed Corpus and Retrieval")
    R.para("Indexing all 5.4 million Wikipedia pages was not practical on our hardware, so we "
           "built a fixed closed corpus. It holds every page cited as evidence anywhere in "
           "paper_dev or paper_test, plus a hash-selected set of unrelated pages (about 0.4% of "
           f"the dump) that act as distractors. The result has {pages} pages and {sentences} "
           "sentences. Retrieval has two stages. First, pages are ranked with BM25 [10] over "
           "title and opening text, and pages whose title appears word for word in the claim "
           "are added in front. Second, sentences from those pages are ranked with BM25 (each "
           "sentence is prefixed by its page title, since many FEVER sentences start with a "
           "pronoun), and the top five are kept. These five sentences, shown to the agents as "
           "E1 to E5, are identical for every retrieval-based system, and no system may retrieve "
           f"more during reasoning. Evidence recall@5 on the test sample was {pct(recall)}, which "
           "puts a ceiling on every system's FEVER score.")
    R.h2("Agents and Judge")
    R.figure(os.path.join(FIG_DIR, "fig_pipeline.png"),
             "Debate pipeline. All agents share the same five evidence sentences; only the "
             "judge's verdict is scored.")
    R.para("The debate has four roles, all played by the same model with different prompts "
           "(Fig. 1). The claim analyzer lists up to four checkable propositions in the claim. "
           "The support agent then makes the best honest case that the evidence supports the "
           "claim, and must cite a passage for each factual statement. The challenge agent "
           "reads that argument and looks for contradicting passages, parts of the claim no "
           "passage covers, and citations that do not say what the support agent says they do. "
           "We allow a single exchange to keep the cost bounded. Finally the judge reads the "
           "claim, propositions, evidence and both arguments and returns a JSON object with the "
           "verdict, a confidence between 0 and 1, the list of passages it relied on, and an "
           "abstain flag.")
    R.para("Two rules make the judge evidence-bound. Citations to passages that do not exist "
           "(for example E7 when only five were shown) are dropped and counted. And a SUPPORTS "
           "or REFUTES verdict that is left with no valid citation is changed to NOT ENOUGH "
           "INFO. NOT ENOUGH INFO is a benchmark label; abstention is a separate signal that "
           "lets the system decline to answer, and it is scored separately.")
    R.h2("Baselines and Ablations")
    R.para("We compare against four baselines. TF-IDF + LR is a logistic regression on word "
           "uni- and bigrams of the claim alone, with its regularization chosen on paper_dev. "
           "Zero-shot LLM sees only the claim. Single-agent RAG sees the claim and the same five "
           "sentences and answers in one call. Single-agent RAG with equal tokens gets the same "
           "evidence and is asked to break down the claim, argue both sides and then decide, "
           f"with an output budget of {cfg.get('equal_token_budget', 700)} tokens, close to the "
           "combined output of the four debate calls. This last baseline is the one that tells "
           "us whether structure matters or only extra thinking does. The three ablations remove "
           "the challenge agent, remove both arguments (analyzer and judge only), or remove the "
           "citation rule from the prompts and the judge.")
    R.h2("Evaluation")
    R.para("We report accuracy and macro-F1 over the three labels, with 95% bootstrap "
           "confidence intervals (1,000 resamples). The FEVER score counts a claim as correct "
           "only if the label is right and, for SUPPORTS and REFUTES, a complete gold evidence "
           "set lies within the five retrieved sentences. Calibration is measured with expected "
           "calibration error (ECE, 10 bins) on the stated confidence [12]. For abstention we "
           "report coverage and accuracy on the claims that were answered [13]. Citation "
           "quality is measured by the share of cited sentences that belong to a gold evidence "
           "set, and by invalid citations per claim. Cost is the mean number of calls, tokens "
           "and seconds per claim. Differences between the debate and each other system use a "
           "paired bootstrap over the same claims.")

    # ---------------- IV. Setup
    R.h1("Experimental Setup")
    R.para(f"All LLM systems use {model} [11] served locally through Ollama on {hw}, with "
           f"temperature 0, a fixed seed of {cfg['llm']['seed']} and an {cfg['llm']['num_ctx']}-token "
           "context window. Judges and single agents are forced into JSON mode; the debaters "
           "write free text of at most about 120 words. Every model call is cached on disk "
           "with its original latency and token counts, so a run can be resumed and repeated "
           "without changing any number. The whole pipeline, from download to this report, is "
           "driven by one configuration file and five commands, listed in the repository README.")

    # ---------------- V. Results
    R.h1("Results")
    R.h2("Main Comparison (RQ1)")
    rows = []
    for n in MAIN:
        s = R.sys.get(n)
        if s:
            ci = f"{s['macro_f1_ci'][0]:.2f}–{s['macro_f1_ci'][1]:.2f}"
            rows.append([NAMES[n], f3(s["accuracy"]), f3(s["macro_f1"]), ci,
                         f3(s["fever_score"]), f3(s["ece"])])
        else:
            rows.append([NAMES[n]] + ["\u2014"] * 5)
    R.table("Label and Evidence Results on the Test Sample",
            ["System", "Acc.", "Macro-F1", "95% CI", "FEVER", "ECE"], rows,
            [1.3, 0.38, 0.45, 0.55, 0.4, 0.37])
    R.para(main_text(R, n_test))
    R.h2("Ablations")
    rows = []
    for n in ABL:
        s = R.sys.get(n)
        if s:
            rows.append([NAMES[n], f3(s["macro_f1"]), f3(s["fever_score"]),
                         pct(s["cited_gold_precision"]), f"{s['invalid_citations_per_claim']:.2f}",
                         f"{s['mean_tokens']:.0f}"])
        else:
            rows.append([NAMES[n]] + ["\u2014"] * 5)
    R.table("Ablations of the Debate",
            ["Variant", "Macro-F1", "FEVER", "Cited gold", "Bad cites", "Tokens"], rows,
            [1.3, 0.45, 0.42, 0.45, 0.4, 0.43])
    R.para(ablation_text(R))
    R.h2("Evidence, Calibration and Abstention (RQ2)")
    rows = []
    for n in ("tfidf_lr", "rag_single", "rag_equal_token", "debate"):
        s = R.sys.get(n)
        if s:
            pc = s["per_class_f1"]
            rows.append([NAMES[n], f3(pc["SUPPORTS"]), f3(pc["REFUTES"]), f3(pc["NOT ENOUGH INFO"]),
                         pct(s["coverage"])])
        else:
            rows.append([NAMES[n]] + ["\u2014"] * 4)
    R.table("Per-Class F1 and Coverage", ["System", "SUP", "REF", "NEI", "Coverage"], rows,
            [1.45, 0.45, 0.45, 0.45, 0.6])
    R.para(evidence_text(R))
    R.h2("Cost (RQ3)")
    if R.have("debate", "rag_single"):
        fig_cost(R, os.path.join(FIG_DIR, "fig_cost.png"))
        R.figure(os.path.join(FIG_DIR, "fig_cost.png"),
                 "Macro-F1 against mean tokens per claim. Filled circles are systems, open "
                 "squares are ablations; bars are 95% bootstrap intervals.")
    R.para(cost_text(R))
    R.h2("Error Analysis")
    R.para(error_text(R))

    # ---------------- VI. Discussion
    R.h1("Discussion and Limitations")
    R.para(discussion_text(R))
    R.para("Several limits apply to these results. The corpus is closed, so retrieval is easier "
           "than in open Wikipedia, and claims labelled NOT ENOUGH INFO have no gold pages in it, "
           "which may make some of them look easier than they are. The test sample is a few "
           "hundred claims, so differences of one or two points sit inside the confidence "
           "intervals. We used one open model; a stronger model might gain more, or less, "
           "from debate. FEVER claims are short, single-hop and written from Wikipedia, "
           "which is far from the messy claims seen in real news.")

    # ---------------- VII. Ethics
    R.h1("Ethical Considerations")
    R.para("A fact-checker that is wrong with confidence can do harm, especially if it labels a "
           "person or group as spreading false news. Our system shows the sentences behind each "
           "verdict, can answer NOT ENOUGH INFO or abstain, and is meant as a research and "
           "teaching aid, not as an automatic moderator. We used FEVER and Wikipedia under their "
           "licenses and did not collect personal data.")

    # ---------------- VIII. Conclusion
    R.h1("Conclusion")
    R.para(conclusion_text(R))

    R.para("Acknowledgment", "Heading 5")
    R.para("We thank our course instructor for feedback on the proposal. The FEVER dataset and "
           "Wikipedia dump were provided by the FEVER organizers.")
    R.para("Declaration of AI Use", "Heading 5")
    R.para(meta.get("ai_declaration", ""))
    R.para("References", "Heading 5")
    for ref in REFERENCES:
        R.para(ref, "references")
    R.end_section(R.sect_body)
    R.doc.save(out)
    print(f"[report] wrote {out}")


# ------------------------------------------------------------------ result prose

def _sig(c):
    return c and (c["lo"] > 0 or c["hi"] < 0)


def main_text(R, n):
    if not R.have("debate", "rag_single", "rag_equal_token", "tfidf_lr", "zero_shot"):
        return ("Table I will be filled in from results/summary_test.json. "
                f"Result sentences for this subsection are {PENDING}.")
    s = R.sys
    P = R.S["paired"]
    d, rs, eq = s["debate"], s["rag_single"], s["rag_equal_token"]
    c1, c2 = P.get("debate_vs_rag_single"), P.get("debate_vs_rag_equal_token")
    t = (f"Table I gives the main results on the {n} test claims. The claim-only classifier "
         f"reached a macro-F1 of {s['tfidf_lr']['macro_f1']:.3f}, well above the chance level of "
         f"0.333, which confirms that FEVER claims leak label information through their wording. "
         f"The zero-shot model scored {s['zero_shot']['macro_f1']:.3f}. Adding the five retrieved "
         f"sentences in a single call moved macro-F1 to {rs['macro_f1']:.3f}. ")
    t += (f"The full debate scored {d['macro_f1']:.3f}. Compared with single-agent RAG the paired "
          f"difference was {c1['diff']:+.3f} (95% CI {c1['lo']:+.3f} to {c1['hi']:+.3f}), ")
    t += ("so the gain is unlikely to be noise. " if c1["lo"] > 0 else
          "so on this sample the debate is reliably worse. " if c1["hi"] < 0 else
          "an interval that includes zero, so we cannot claim a real difference. ")
    t += (f"Against the equal-token single agent ({eq['macro_f1']:.3f}) the difference was "
          f"{c2['diff']:+.3f} ({c2['lo']:+.3f} to {c2['hi']:+.3f}). ")
    if _sig(c1) and c1["lo"] > 0 and not (c2["lo"] > 0):
        t += ("In other words, most of what the debate adds over one call can also be had by "
              "giving a single agent more room to reason.")
    elif c2["lo"] > 0:
        t += ("Because the debate also beats a single agent with the same token budget, the "
              "benefit cannot be explained by extra computation alone.")
    else:
        t += "For RQ1 the honest answer on this sample is no clear improvement."
    return t


def ablation_text(R):
    if not R.have(*ABL):
        return f"Ablation results are {PENDING}."
    s, P = R.sys, R.S["paired"]
    d = s["debate"]["macro_f1"]
    parts = []
    for n, what in (("abl_no_challenge", "Removing the challenge agent"),
                    ("abl_no_debate", "Dropping both arguments"),
                    ("abl_no_citation", "Removing the citation rule")):
        c = P.get(f"debate_vs_{n}")
        verb = ("lowered" if s[n]["macro_f1"] < d else "raised" if s[n]["macro_f1"] > d else "left")
        note = "" if _sig(c) else ", within the noise of the sample"
        parts.append(f"{what} {verb} macro-F1 to {s[n]['macro_f1']:.3f}{note}")
    nc = s["abl_no_citation"]
    t = ("Table II shows what each part of the debate contributes. " + "; ".join(parts) + ". ")
    t += (f"The citation rule matters most for traceability: without it, the share of cited "
          f"sentences that are gold evidence was {pct(nc['cited_gold_precision'])} against "
          f"{pct(s['debate']['cited_gold_precision'])} with it, and the full debate changed "
          f"{pct(s['debate']['downgraded_rate'])} of its verdicts to NOT ENOUGH INFO because the "
          f"judge gave no valid citation.")
    return t


def evidence_text(R):
    if not R.have("debate", "rag_single"):
        return f"Citation, calibration and abstention results are {PENDING}."
    s = R.sys
    d, r = s["debate"], s["rag_single"]
    nei_d = d["per_class_f1"]["NOT ENOUGH INFO"]
    nei_r = r["per_class_f1"]["NOT ENOUGH INFO"]
    t = (f"When the debate gave a SUPPORTS or REFUTES verdict, {pct(d['cited_gold_precision'])} of "
         f"the sentences it cited were gold evidence, against {pct(r['cited_gold_precision'])} for "
         f"single-agent RAG. Debaters produced {d['invalid_citations_per_claim']:.2f} citations "
         f"to non-existent passages per claim. On NOT ENOUGH INFO claims the debate's F1 was "
         f"{nei_d:.3f} against {nei_r:.3f} for single-agent RAG. ECE was {d['ece']:.3f} for the "
         f"debate and {r['ece']:.3f} for single-agent RAG; "
         + ("the debate's confidence was better matched to its accuracy. " if d["ece"] < r["ece"]
            else "the debate was not better calibrated, which suggests that agreement between "
                 "agents inflates the judge's confidence. "))
    t += (f"The judge abstained on {pct(1 - d['coverage'])} of claims; on the rest its accuracy "
          f"was {pct(d['selective_accuracy'])} against {pct(d['accuracy'])} overall.")
    a = R.S.get("audit")
    if a:
        t += (f" In a manual audit of {a['n']} debate verdicts with citations, {pct(a['faithful'])} "
              f"of the cited passages said what the verdict needed and {pct(a['sufficient'])} "
              f"were sufficient on their own.")
    else:
        t += f" The manual evidence audit is {PENDING}."
    return t


def cost_text(R):
    if not R.have("debate", "rag_single"):
        return f"Cost figures are {PENDING}."
    s = R.sys
    d, r, e = s["debate"], s["rag_single"], s.get("rag_equal_token", {})
    t = (f"The debate made {d['mean_calls']:.0f} model calls per claim and used "
         f"{d['mean_tokens']:.0f} tokens on average, against {r['mean_tokens']:.0f} for single-agent "
         f"RAG and {e.get('mean_tokens', float('nan')):.0f} for the equal-token baseline. Mean "
         f"latency was {d['mean_latency_s']:.1f} s per claim against {r['mean_latency_s']:.1f} s. "
         "Fig. 2 places each system on the accuracy-cost plane.")
    return t


def error_text(R):
    if "debate" not in R.sys:
        return f"Error analysis is {PENDING}."
    fm = R.sys["debate"]["failure_modes"]
    wrong = sum(v for k, v in fm.items() if k != "correct") or 1
    return (f"We grouped the debate's {wrong} errors by cause. In {fm['retrieval_miss']} cases "
            f"({100*fm['retrieval_miss']/wrong:.0f}%) no complete gold evidence set was retrieved, "
            f"so the judge never saw what it needed. In {fm['false_nei']} cases the gold evidence "
            f"was present but the judge still answered NOT ENOUGH INFO. {fm['reasoning_with_gold']} errors were wrong "
            f"SUPPORTS/REFUTES calls with gold evidence in view, and {fm['missed_nei']} were NOT "
            f"ENOUGH INFO claims that the system decided anyway.")


def discussion_text(R):
    if not R.have("debate", "rag_single", "rag_equal_token"):
        return f"Discussion of the results is {PENDING}."
    P = R.S["paired"]
    c1, c2 = P["debate_vs_rag_single"], P["debate_vs_rag_equal_token"]
    if c1["lo"] > 0 and c2["lo"] > 0:
        head = ("The main finding is positive: structured disagreement helped even when retrieval "
                "and output budget were held fixed. ")
    elif c1["lo"] > 0:
        head = ("The debate beat a plain single call, but not a single agent with the same "
                "budget, so the gain looks more like extra reasoning than like debate as such. ")
    else:
        head = ("We did not find a reliable accuracy gain from debate once retrieval was held "
                "fixed, which is itself a useful result given how often debate is presented as "
                "an improvement. ")
    fm = R.sys["debate"]["failure_modes"]
    wrong = sum(v for k, v in fm.items() if k != "correct") or 1
    share = fm["retrieval_miss"] / wrong
    tail = ("Each debate verdict also comes with checked citations and a short argument on both "
            "sides, which a reviewer can read quickly; this traceability is independent of the "
            "accuracy result. ")
    if share >= 0.3:
        tail += (f"Since {100*share:.0f}% of the debate's errors start with a retrieval miss, "
                 "better retrieval is likely to pay off more than extra debate rounds.")
    else:
        tail += ("Most errors happened with the right evidence in view, so the reasoning step, "
                 "not retrieval, is the main bottleneck for a model of this size.")
    return head + tail


def conclusion_text(R):
    base = ("We built an evidence-grounded debate for claim verification and compared it with "
            "single-agent baselines under the same retrieval, model and, in one case, the same "
            "token budget. ")
    if R.have("debate", "rag_single"):
        d, r = R.sys["debate"], R.sys["rag_single"]
        base += (f"On {R.S['config']['sample']['test_n']} FEVER claims the debate scored "
                 f"{d['macro_f1']:.3f} macro-F1 against {r['macro_f1']:.3f} for a single call, at "
                 f"about {d['mean_tokens']/max(r['mean_tokens'],1):.1f} times the token cost. ")
    else:
        base += f"Headline numbers are {PENDING}. "
    return base + ("Future work should test open-domain retrieval over the full Wikipedia dump, "
                   "multi-hop claims, more than one debate round and larger models, and should "
                   "extend the manual audit to more claims.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary_test.json")
    ap.add_argument("--meta", default=os.path.join(HERE, "meta.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "Project_Report.docx"))
    a = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_pipeline(os.path.join(FIG_DIR, "fig_pipeline.png"))
    summary = json.load(open(a.summary)) if os.path.exists(a.summary) else None
    if summary is None:
        print(f"[report] {a.summary} not found: building draft with pending results")
    meta = json.load(open(a.meta))
    build(summary, meta, a.out)


if __name__ == "__main__":
    main()

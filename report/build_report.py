"""Build the final report from report_template.md and the files in results/ and images/.

    python report/build_report.py            -> report/report.md and report.docx
    (then convert report.docx to report.pdf with Word, LibreOffice or pandoc)

Anything that has not been measured yet is shown as "Pending" rather than invented.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, IMG, OUT = ROOT / "results", ROOT / "images", ROOT / "report"
sys.path.insert(0, str(ROOT))
from src import project as P  # noqa: E402

TARGETS = {"recall@5": 0.85, "mrr": 0.70, "dense_gain": 0.10, "faithfulness": 0.85, "time_s": 10.0}
METHOD = {"tfidf": "TF-IDF + cosine", "dense": "Dense K-NN (FAISS)", "kmeans": "K-means filtered"}


def csv(name):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def pending(what):
    return f"*Pending: {what}.*"


def md_table(df, digits=3, caption=None):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    if "method" in df.columns:
        df["method"] = df["method"].map(lambda m: METHOD.get(m, m))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))
    return (f"**Table: {caption}**\n\n" if caption else "") + head + body


TABLES = {
    "kmeans_k_scan": ("Number of K-means clusters: inertia and silhouette", "notebook 02"),
    "grid_search_dev": ("Grid search on the development questions (top 10 settings by Recall@5)", "notebook 02"),
    "cv_folds": ("5-fold cross-validation of the model selection", "notebook 02"),
    "test_retrieval": ("Retrieval on the held-out test questions", "notebook 02"),
    "test_not_found": ("'Not found' threshold decisions on the test set", "notebook 02"),
    "test_not_found_final": ("Final 'not found' decisions (threshold and model)", "notebook 03"),
    "test_answer_quality": ("Answer quality on the test questions: RAG vs closed-book", "notebook 03"),
    "faithfulness_summary": ("Faithfulness and correctness of reviewed answers", "notebook 03"),
    "response_time": ("Response time in seconds", "notebook 03"),
    "squad_external_check": ("External check on 2,000 SQuAD 2.0 questions", "notebook 04"),
}


def table(name):
    caption, nb = TABLES[name]
    df = csv(name)
    if df is None:
        return pending(f"{caption[0].lower() + caption[1:]}, from {nb}")
    if name == "grid_search_dev":
        df = df.sort_values("recall@5", ascending=False).head(10)
    if name == "test_not_found_final":
        df = df.drop(columns="threshold")  # placeholder cut-off on a yes/no decision, not a similarity threshold
    if name == "response_time":
        df = df.rename(columns={df.columns[0]: "statistic"})
    return md_table(df, caption=caption)


def fig(name, caption):
    p = IMG / f"{name}.png"
    if not p.exists():
        return pending(f"figure '{caption}'")
    return f"![{caption}](../images/{name}.png){{width=85%}}"


def corpus_values():
    pages, chunks, ev = P.load_kb(), pd.read_parquet(P.DATA / "chunks_300.parquet"), P.load_eval()
    sec = pages.words
    style = ev[P.STYLE_COL].value_counts()
    qt = ev.qtype.value_counts()
    v = {"n_docs": pages.document.nunique(), "n_sections": f"{len(pages):,}", "n_words": f"{sec.sum():,}",
         "n_pages": f"{round(sec.sum() / 350):,}", "n_chunks": f"{len(chunks):,}",
         "n_direct": style.get("direct", 0), "n_para": style.get("paraphrase", 0),
         "n_unans": style.get("unanswerable", 0), "n_dupes": int(pages.text.duplicated().sum()),
         "sec_mean": f"{sec.mean():.0f}", "sec_median": f"{sec.median():.0f}", "sec_max": f"{sec.max():,}",
         "chunk_mean": f"{chunks.chunk_text.str.split().str.len().mean():.0f}"}
    v.update({f"qt_{k}": n for k, n in qt.items()})
    return v


def best_row(tr, method, style="all"):
    r = tr[(tr.method == method) & (tr.questions == style)]
    return None if r.empty else r.iloc[0]


def summaries():
    s = {}
    cfg_path = P.MODELS / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    s["selected_config"] = (pending("selected settings, from notebook 02") if cfg is None else
        f"**Selected settings.** Default retriever: {METHOD.get(cfg['default_method'], cfg['default_method'])}; "
        f"chunk size {cfg['chunk_size']} words; embedding model {cfg['embedding_model']}; top-k {cfg['top_k']}; "
        f"K-means with {cfg['n_clusters']} clusters, searching the {cfg['n_probe']} nearest; "
        "'not found' thresholds " + ", ".join(f"{METHOD.get(k, k)} {v:.3f}" for k, v in cfg["thresholds"].items()) + ".")

    tr = csv("test_retrieval")
    rows, best = [], None
    if tr is None:
        s["summary_retrieval"] = ""
    else:
        allq = tr[tr.questions == "all"].sort_values("recall@5", ascending=False)
        best = allq.iloc[0]
        t, d = best_row(tr, "tfidf", "paraphrase"), best_row(tr, "dense", "paraphrase")
        gain = None if t is None or d is None else d["recall@5"] - t["recall@5"]
        txt = (f"On the {int(best.n)} answerable test questions, {METHOD[best.method]} had the highest Recall@5 "
               f"({best['recall@5']:.3f}) with MRR {best.mrr:.3f}.")
        if gain is not None:
            txt += (f" On paraphrased questions, dense retrieval reached Recall@5 {d['recall@5']:.3f} against "
                    f"{t['recall@5']:.3f} for TF-IDF, a difference of {gain * 100:+.1f} percentage points.")
        txt += (" With only about 26 answerable test questions, one question changes Recall@5 by about 4 points, "
                "so small differences between methods are within noise; the cross-validation results above are the steadier comparison.")
        s["summary_retrieval"] = txt
        rows += [("Recall@5 on held-out answerable questions", "≥ 0.85", f"{best['recall@5']:.3f}", best["recall@5"] >= TARGETS["recall@5"]),
                 ("MRR", "≥ 0.70", f"{best.mrr:.3f}", best.mrr >= TARGETS["mrr"])]
        if gain is not None:
            rows.append(("Dense vs TF-IDF, Recall@5 on paraphrased questions", "≥ +10 points", f"{gain * 100:+.1f} points", gain >= TARGETS["dense_gain"]))

    nf = csv("test_not_found_final") if csv("test_not_found_final") is not None else None
    fs, q, rt = csv("faithfulness_summary"), csv("test_answer_quality"), csv("response_time")
    parts = []
    if q is not None:
        r, c = q.iloc[0], q.iloc[1]
        parts.append(f"RAG answers scored ROUGE-L {r['ROUGE-L']:.3f} and BERTScore F1 {r['BERTScore F1']:.3f}, "
                     f"against {c['ROUGE-L']:.3f} and {c['BERTScore F1']:.3f} for the same model without retrieved passages (closed-book).")
    if fs is not None:
        f = fs.iloc[0]
        parts.append(f"The judge ({f.judge}) found {f.faithfulness:.0%} of {int(f.answers_scored)} answers faithful to their passages, "
                     f"with mean correctness {f.mean_correctness:.2f} out of 5."
                     + (" The judge was the same model that wrote the answers, so these scores may be optimistic;"
                        " a different judge model or a human check of a sample would make them more reliable."
                        if "Groq" not in str(f.judge) else ""))
        rows.append(("Faithfulness of reviewed answers", "≥ 85%", f"{f.faithfulness:.0%}", f.faithfulness >= TARGETS["faithfulness"]))
    if nf is not None:
        rows.append(("'Not found' F1", "reported", f"{nf.iloc[0].f1:.3f}", None))
    if rt is not None:
        mean = float(rt.set_index(rt.columns[0]).loc["mean", "total_s"])
        parts.append(f"The average end-to-end time was {mean:.2f} s on the Colab GPU.")
        rows.append(("Average response time", "< 10 s", f"{mean:.2f} s", mean < TARGETS["time_s"]))
    s["summary_answers"] = " ".join(parts)

    sq = csv("squad_external_check")
    s["summary_squad"] = "" if sq is None else (
        "On SQuAD 2.0, which the system was never tuned on, " + "; ".join(
            f"{METHOD[r.method]} reached Recall@5 {r['recall@5']:.3f} and 'not found' F1 {r.not_found_f1:.3f}" for _, r in sq.iterrows()) +
        ". The thresholds were tuned on course questions, so 'not found' results on SQuAD show how well they transfer to another domain.")

    if rows:
        tab = "| Measure | Target | Result | Met |\n|---|---|---|---|\n" + "".join(
            f"| {a} | {b} | {c} | {'' if m is None else ('Yes' if m else 'No')} |\n" for a, b, c, m in rows)
    else:
        tab = pending("targets table, after notebooks 02 and 03")
    s["targets"] = tab

    # error analysis from per-style results and judged answers
    ea = []
    if tr is not None:
        for m in tr.method.unique():
            di, pa = best_row(tr, m, "direct"), best_row(tr, m, "paraphrase")
            if di is not None and pa is not None:
                ea.append(f"* {METHOD[m]}: Recall@5 {di['recall@5']:.3f} on questions in the book's wording vs {pa['recall@5']:.3f} on paraphrased ones.")
    ans = csv("test_answers")
    if ans is not None:
        miss = ans[~ans.is_unanswerable & ans.predicted_not_found]
        wrong = ans[ans.is_unanswerable & ~ans.predicted_not_found]
        ea.append(f"* {len(miss)} answerable test question(s) were wrongly answered 'not found', and {len(wrong)} unanswerable ones received an answer.")
        for r in pd.concat([miss, wrong]).head(4).itertuples():
            ea.append(f"    * {r.eval_id} ({r.style}): \"{r.question}\" (top similarity {r.top_score:.3f})")
    if fs is not None and (RES / "faithfulness_scored.csv").exists():
        sc = pd.read_csv(RES / "faithfulness_scored.csv")
        bad = sc[sc.faithful == 0]
        ea.append(f"* {len(bad)} of {len(sc)} judged answers contained a claim not supported by the passages.")
    s["error_analysis"] = ("\n".join(ea)) if ea else pending("error analysis, after notebooks 02 and 03")

    s["abstract_results"] = ("" if best is None else
        f"The best retriever, {METHOD[best.method]}, reached Recall@5 {best['recall@5']:.3f} and MRR {best.mrr:.3f} on the held-out questions"
        + (f", and {fs.iloc[0].faithfulness:.0%} of judged answers were faithful to their sources." if fs is not None else "."))
    s["conclusion"] = ("We built and evaluated a RAG study assistant over open machine-learning textbooks, compared three retrieval "
                       "methods with cross-validation, and delivered a Streamlit app that answers with citations and says "
                       "'not found' when the material does not cover a question. " + s["abstract_results"])
    s["app_url"] = (ROOT / "report" / "app_url.txt").read_text().strip() if (ROOT / "report" / "app_url.txt").exists() else "*Pending: add the URL to report/app_url.txt.*"
    return s


def build():
    text = (OUT / "report_template.md").read_text(encoding="utf-8")
    values = {**corpus_values(), **summaries()}
    text = re.sub(r"\{\{table:(\w+)\}\}", lambda m: table(m.group(1)), text)
    text = re.sub(r"\{\{fig:([\w]+)\|([^}]*)\}\}", lambda m: fig(m.group(1), m.group(2)), text)
    text = re.sub(r"\{\{([\w-]+)\}\}", lambda m: str(values.get(m.group(1), pending(m.group(1)))), text)
    md = OUT / "report.md"
    md.write_text(text, encoding="utf-8")
    print("wrote", md)
    if shutil.which("pandoc"):
        docx = OUT / "report.docx"
        subprocess.run(["pandoc", md.name, "-o", docx.name, "--toc", "--resource-path=.:../images"], cwd=OUT, check=True)
        print("wrote", docx)


if __name__ == "__main__":
    build()

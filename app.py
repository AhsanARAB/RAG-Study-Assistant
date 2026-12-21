"""RAG Study Assistant - Streamlit app.

Ask questions about machine-learning course material and get answers that cite
the document, section and page they come from.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src import project as P
from src.generate import NOT_FOUND, GroqClient, condense_question
from src.loaders import READERS, load_document
from src.accounts import Accounts, new_conversation_id
from src.pipeline import APP_FLOOR, METHODS, RAGPipeline

st.set_page_config(page_title="RAG Study Assistant", page_icon="📚", layout="wide")
MAX_CHARS = 500


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading the course index...")
def load_pipeline(code_version: str) -> RAGPipeline:
    # code_version is part of the cache key, so a code update builds a fresh pipeline
    return RAGPipeline(P.MODELS, P.cite_label, P.DOMAIN_RULES)


def secret(name: str):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:  # no secrets file (e.g. local run)
        return os.environ.get(name)


@st.cache_resource(show_spinner=False)
def load_llm(key):
    # the key is an argument so the cache refreshes when the secret is added or changed
    if not key:
        return None, "No GROQ_API_KEY set: showing retrieved passages only."
    model = secret("GROQ_MODEL")
    try:
        return GroqClient(api_key=key, model=model), ""
    except Exception as e:  # pragma: no cover
        return None, f"Language model unavailable ({e}). Showing retrieved passages only."


@st.cache_data(show_spinner=False)
def corpus_summary() -> pd.DataFrame:
    pages = P.load_kb()
    return (pages.groupby(["document", "licence"]).agg(sections=("section", "count"), words=("words", "sum"),
                                                      pages=("page", "max")).reset_index()
            .sort_values("document"))


def index_uploads(files, base: RAGPipeline) -> RAGPipeline | None:
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            path = Path(tmp) / f.name
            path.write_bytes(f.getvalue())
            try:
                records.extend(load_document(path, title=Path(f.name).stem))
            except Exception as e:
                st.warning(f"Could not read {f.name}: {e}")
    if not records:
        return None
    pages = pd.DataFrame(records)
    pages["section_key"] = pages.document + "|" + pages.page.astype(str)
    chunks = P.make_chunks(base.config["chunk_size"], pages=pages)
    return RAGPipeline.from_chunks(chunks, base)


def validate(q: str) -> str | None:
    if not q or not q.strip():
        return "Please type a question."
    if len(q) > MAX_CHARS:
        return f"Please keep the question under {MAX_CHARS} characters."
    if sum(ch.isalpha() for ch in q) < 3:
        return "Please ask the question in words."
    return None


# ---------------------------------------------------------------- sidebar
base = load_pipeline(hashlib.md5(Path(P.__file__).with_name("pipeline.py").read_bytes()).hexdigest())
llm, llm_note = load_llm(secret("GROQ_API_KEY"))

with st.sidebar:
    st.header("Settings")
    source = st.radio("Material", ["Course textbooks (built in)", "Upload my own documents"])
    rag = base
    if source.startswith("Upload"):
        files = st.file_uploader("PDF, DOCX, PPTX, TXT or Markdown", accept_multiple_files=True,
                                 type=[e.strip(".") for e in READERS])
        if files:
            key = tuple((f.name, f.size) for f in files)
            if st.session_state.get("upload_key") != key:
                with st.spinner("Reading and indexing your documents..."):
                    st.session_state.upload_rag = index_uploads(files, base)
                    st.session_state.upload_key = key
            rag = st.session_state.get("upload_rag") or base
            if rag is base:
                st.error("No readable text found in the uploaded files.")
            else:
                st.success(f"Indexed {rag.chunks.document.nunique()} document(s), {len(rag.chunks)} chunks.")
        else:
            st.info("Upload files to search them instead of the built-in textbooks.")
    methods = [m for m in METHODS if m in rag.retrievers]
    method = st.selectbox("Retrieval method", methods, index=methods.index(rag.config["default_method"])
                          if rag.config["default_method"] in methods else 0, format_func=METHODS.get)
    top_k = st.select_slider("Passages given to the model (top-k)", [3, 5, 8], value=rag.config["top_k"]
                             if rag.config["top_k"] in (3, 5, 8) else 5)
    show_scores = st.checkbox("Show similarity scores", value=False)
    st.caption(f"'Not found' below similarity {APP_FLOOR.get(method, 0):.2f}; above it the model "
               "also says 'not found' when the passages lack the answer.")
    if llm is None:
        st.warning(llm_note)
    else:
        st.caption(f"Answers by {llm.model} via Groq")
    if st.button("Clear chat"):
        st.session_state.history = []
        st.session_state.conv_id = new_conversation_id()

# ---------------------------------------------------------------- accounts (optional)
st.session_state.setdefault("history", [])
st.session_state.setdefault("conv_id", new_conversation_id())
acct = None
if secret("SUPABASE_URL") and secret("SUPABASE_KEY"):
    if "acct" not in st.session_state:  # one client per browser session, so users never share a login
        try:
            st.session_state.acct = Accounts(secret("SUPABASE_URL"), secret("SUPABASE_KEY"))
        except Exception as e:  # pragma: no cover
            st.session_state.acct = None
            st.sidebar.warning(f"Accounts unavailable ({e}).")
    acct = st.session_state.acct


def start_new_chat(history=None, conv_id=None):
    st.session_state.history = history or []
    st.session_state.conv_id = conv_id or new_conversation_id()


if acct is not None:
    with st.sidebar:
        st.divider()
        st.subheader("Account")
        if acct.user is None:
            with st.form("login", clear_on_submit=False):
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                c1, c2 = st.columns(2)
                do_login = c1.form_submit_button("Sign in")
                do_signup = c2.form_submit_button("Create account")
            if do_login or do_signup:
                try:
                    msg = acct.sign_up(email, password) if do_signup else acct.sign_in(email, password)
                    if msg:
                        st.info(msg)
                    else:
                        start_new_chat()
                        st.rerun()
                except Exception as e:
                    st.error(str(e) or "Sign-in failed.")
            st.caption("Sign in to save your chats and see them again on any computer. "
                       "Without an account nothing is stored.")
        else:
            st.write(f"Signed in as **{acct.email}**")
            c1, c2 = st.columns(2)
            if c1.button("New chat"):
                start_new_chat()
                st.rerun()
            if c2.button("Sign out"):
                acct.sign_out()
                start_new_chat()
                st.rerun()
            try:
                convs = acct.conversations()
            except Exception as e:
                convs = []
                st.warning(f"Could not load saved chats ({e}).")
            if convs:
                st.caption("Your saved chats")
            for c in convs:
                label = (c["title"][:45] + ("..." if len(c["title"]) > 45 else "")) + f" ({c['turns']})"
                current = c["id"] == st.session_state.conv_id
                if st.button(("▸ " if current else "") + label, key=f"conv_{c['id']}", use_container_width=True):
                    start_new_chat(acct.load(c["id"]), c["id"])
                    st.rerun()


# ---------------------------------------------------------------- main
st.title("📚 RAG Study Assistant")
st.caption("Answers come only from the course material and cite document, section and page. "
           "If the material does not cover a question, the assistant says so.")

tab_ask, tab_topics, tab_about = st.tabs(["Ask", "Topics", "About the material"])

with tab_ask:
    if st.session_state.get("save_error"):
        st.warning(f"This answer was not saved ({st.session_state.pop('save_error')}).")
    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            st.markdown(turn["md"])
            if turn["sources"]:
                with st.expander("Retrieved passages"):
                    for i, s in enumerate(turn["sources"], 1):
                        score = f" (score {s['score']:.3f})" if show_scores else ""
                        st.markdown(f"**[{i}] {P.cite_label(s)}**{score}")
                        st.write(s["chunk_text"])

    q = st.chat_input("Ask a question, e.g. 'Why does my model do well on training data but badly on new data?'")
    if q:
        err = validate(q)
        if err:
            st.warning(err)
        else:
            with st.spinner("Searching the material..."):
                # a follow-up ("explain that more simply") is rewritten using the last turns
                sq = condense_question(llm, st.session_state.history, q)
                r = rag.answer(sq, llm, method=method, k=top_k,
                               threshold=APP_FLOOR.get(method) if llm is not None else None,
                               keyword_fallback=llm is not None)
            if r["not_found"]:
                md = "**Not found in the material.** The course documents do not seem to cover this question."
            elif r["answer"] is None:
                md = ("_The language model is unavailable, so here are the most relevant passages._"
                      if llm is not None else "_Retrieval-only mode: the most relevant passages are listed below._")
            else:
                cites = "\n".join(f"- [{i}] {P.cite_label(s)}" for i, s in enumerate(r["sources"], 1))
                md = f"{r['answer']}\n\n**Sources**\n{cites}"
            if sq != q:
                md += f"\n\n_Searched for: {sq}_"
            md += f"\n\n_{METHODS[r['method']]} · retrieval {r['retrieval_s']:.2f}s · " \
                  f"answer {r['generation_s']:.1f}s_"
            turn = {"q": q, "a": "" if r["not_found"] else (r["answer"] or ""), "md": md,
                    "sources": [] if r["not_found"] else r["sources"]}
            st.session_state.history.append(turn)
            if acct is not None and acct.user is not None:
                try:
                    acct.save_turn(st.session_state.conv_id, turn)
                except Exception as e:
                    st.session_state.save_error = str(e)
            st.rerun()

with tab_topics:
    tm_path = P.MODELS / "topic_map.parquet"
    if tm_path.exists():
        import plotly.express as px
        tm = pd.read_parquet(tm_path)
        tm["document"] = base.chunks.document.values[: len(tm)]
        st.subheader("Topic clusters of the course material (K-means on sentence embeddings)")
        fig = px.scatter(tm, x="x", y="y", color="topic", hover_data=["document"], opacity=0.7, height=600)
        fig.update_layout(legend_title_text="Cluster (top terms)", xaxis_title="PCA 1", yaxis_title="PCA 2")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(tm.groupby("topic").size().rename("chunks").sort_values(ascending=False))
    else:
        st.info("Topic map not built yet.")

with tab_about:
    st.subheader("Built-in course material")
    st.write("Open-licensed machine-learning textbooks on the course topics, split into "
             f"{len(base.chunks):,} chunks.")
    st.dataframe(corpus_summary(), width="stretch", hide_index=True)
    st.caption("Sources: scikit-learn User Guide (BSD-3), Python Data Science Handbook by Jake VanderPlas "
               "(text CC BY-NC-ND 3.0), Dive into Deep Learning by Zhang, Lipton, Li and Smola (CC BY-SA 4.0). "
               "Passages are shown for study purposes with attribution.")
    st.caption("A study aid for revision. It is not for completing graded assessments.")

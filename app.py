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
from src import ui
from src.pipeline import APP_FLOOR, METHODS, RAGPipeline

st.set_page_config(page_title="RAG Study Assistant", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")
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


EXAMPLES = [
    "Why does my model do well on training data but badly on new data?",
    "How does k-means clustering work?",
    "What is the difference between bagging and boosting?",
    "How does an SVM choose its decision boundary?",
]


def start_new_chat(history=None, conv_id=None):
    st.session_state.history = history or []
    st.session_state.conv_id = conv_id or new_conversation_id()


def from_saved(turn: dict) -> dict:
    """Saved rows keep the answer as Markdown; recover the parts the chat view shows."""
    md = turn.get("md") or ""
    parts = [p.strip() for p in md.split("\n\n")]
    turn.setdefault("nf", md.startswith("**Not found"))
    turn.setdefault("meta", " · ".join(p.strip("_") for p in parts if p.startswith("_") and p.endswith("_")
                                       and not p.startswith("_Searched")))
    turn.setdefault("searched", next((p.strip("_")[len("Searched for: "):] for p in parts
                                      if p.startswith("_Searched for: ")), ""))
    return turn


def render_answer(turn: dict, show_scores: bool):
    if turn.get("nf"):
        st.markdown(ui.not_found(), unsafe_allow_html=True)
    elif turn.get("a"):
        st.markdown(turn["a"])
        if turn["sources"]:
            st.markdown(ui.source_cards(turn["sources"], P.cite_label, show_scores), unsafe_allow_html=True)
    else:
        st.markdown((turn["md"] or "").split("\n\n")[0])
    line = turn.get("meta", "")
    if turn.get("searched"):
        line = f"Searched for: {turn['searched']}" + (f" · {line}" if line else "")
    if line:
        st.markdown(ui.meta(line), unsafe_allow_html=True)
    if turn["sources"] and not turn.get("nf"):
        with st.expander("Show retrieved passages"):
            for i, s in enumerate(turn["sources"], 1):
                score = f" · score {s['score']:.3f}" if show_scores and s.get("score") is not None else ""
                st.markdown(f"**[{i}] {P.cite_label(s)}**{score}")
                st.caption(s.get("chunk_text", ""))


def render_turn(turn: dict, show_scores: bool):
    with st.chat_message("user", avatar="👤"):
        st.markdown(turn["q"])
    with st.chat_message("assistant", avatar="✨"):
        render_answer(turn, show_scores)


@st.cache_resource(show_spinner=False)
def topic_figure():
    import plotly.express as px
    tm = pd.read_parquet(P.MODELS / "topic_map.parquet")
    fig = px.scatter(tm, x="x", y="y", color="topic", opacity=0.75, height=600, template="plotly_dark")
    fig.update_layout(legend_title_text="Cluster (top terms)", xaxis_title="PCA 1", yaxis_title="PCA 2",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,24,41,0.6)", font_family="Inter")
    return fig


# ---------------------------------------------------------------- state and accounts
st.markdown(ui.CSS, unsafe_allow_html=True)
st.session_state.setdefault("history", [])
st.session_state.setdefault("conv_id", new_conversation_id())
acct = None
if secret("SUPABASE_URL") and secret("SUPABASE_KEY"):
    if "acct" not in st.session_state:  # one client per browser session, so users never share a login
        try:
            st.session_state.acct = Accounts(secret("SUPABASE_URL"), secret("SUPABASE_KEY"))
        except Exception as e:  # pragma: no cover
            st.session_state.acct = None
            st.error(f"Accounts unavailable ({e}).")
    acct = st.session_state.acct

# ---------------------------------------------------------------- login screen (before anything else)
if acct is not None and acct.user is None:
    st.markdown(ui.HIDE_SIDEBAR, unsafe_allow_html=True)
    st.markdown('<div class="login-wrap"><div class="login-logo">📚</div><h1>RAG Study Assistant</h1>'
                '<p>Sign in to ask questions about your course material and keep your chat history.</p></div>',
                unsafe_allow_html=True)
    tab_in, tab_up = st.tabs(["Sign in", "Create account"])
    with tab_in:
        with st.form("sign_in"):
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password")
            ok = st.form_submit_button("Sign in", use_container_width=True)
        if ok:
            try:
                acct.sign_in(email.strip(), password)
                start_new_chat()
                st.rerun()
            except Exception as e:
                st.error(str(e) or "Sign-in failed.")
    with tab_up:
        with st.form("sign_up"):
            email2 = st.text_input("Email", placeholder="you@example.com", key="su_email")
            password2 = st.text_input("Password (at least 6 characters)", type="password", key="su_pw")
            ok2 = st.form_submit_button("Create account", use_container_width=True)
        if ok2:
            try:
                msg = acct.sign_up(email2.strip(), password2)
                if msg:
                    st.info(msg)
                else:
                    start_new_chat()
                    st.rerun()
            except Exception as e:
                st.error(str(e) or "Could not create the account.")
    st.markdown('<div class="features"><span class="pill"><b>Cited</b> answers</span>'
                '<span class="pill"><b>Upload</b> your notes</span><span class="pill"><b>Saved</b> chat history</span>'
                '<span class="pill">Says <b>not found</b> instead of guessing</span></div>', unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------- shared resources
base = load_pipeline(hashlib.md5(Path(P.__file__).with_name("pipeline.py").read_bytes()).hexdigest())
llm, llm_note = load_llm(secret("GROQ_API_KEY"))
st.session_state.setdefault("method", base.config["default_method"])  # search settings kept per session
st.session_state.setdefault("top_k", base.config["top_k"] if base.config["top_k"] in (3, 5, 8) else 5)
st.session_state.setdefault("show_scores", False)


def saved_chats() -> list[dict]:
    """The sidebar list, fetched once and refreshed only when it changes (fewer database calls)."""
    if acct is None:
        return []
    if st.session_state.get("convs") is None:
        try:
            st.session_state.convs = acct.conversations()
        except Exception as e:
            st.session_state.convs = []
            st.sidebar.warning(f"Could not load saved chats ({e}).")
    return st.session_state.convs


def clear_uploads():
    for k in ("upload_rag", "upload_names"):
        st.session_state.pop(k, None)


# ---------------------------------------------------------------- sidebar: new chat + history only
with st.sidebar:
    st.markdown(ui.brand(), unsafe_allow_html=True)
    if st.button("＋  New chat", type="primary", use_container_width=True):
        start_new_chat()
        clear_uploads()
        st.rerun()
    if acct is not None:
        st.markdown('<div class="side-label">Your chats</div>', unsafe_allow_html=True)
        convs = saved_chats()
        if not convs:
            st.caption("No saved chats yet. Ask a question to start one.")
        for c in convs:
            title = c["title"][:38] + ("…" if len(c["title"]) > 38 else "")
            current = c["id"] == st.session_state.conv_id
            if st.button(("▸ " if current else "💬 ") + title, key=f"conv_{c['id']}", use_container_width=True,
                         help=f"{c['turns']} question(s)"):
                start_new_chat([from_saved(t) for t in acct.load(c["id"])], c["id"])
                clear_uploads()  # attached files belong to the chat they were added in
                st.rerun()

# ---------------------------------------------------------------- top bar: pages, settings, account
nav_col, set_col, acc_col = st.columns([6, 1.1, 1.4], vertical_alignment="center")
with nav_col:
    page = st.segmented_control("Page", ["💬 Chat", "🗺️ Topics", "📚 Library"], default="💬 Chat",
                                label_visibility="collapsed", key="page") or "💬 Chat"
with set_col, st.popover("⚙️ Settings", use_container_width=True):
    uploaded = st.session_state.get("upload_rag")
    rag_for_methods = uploaded or base
    methods = [m for m in METHODS if m in rag_for_methods.retrievers]
    if st.session_state.method not in methods:
        st.session_state.method = methods[0]
    # plain widgets with the saved choice as their starting value (keeps the choice when the options change)
    st.session_state.method = st.selectbox("Retrieval method", methods, format_func=METHODS.get,
                                           index=methods.index(st.session_state.method))
    st.session_state.top_k = st.select_slider("Passages given to the model (top-k)", [3, 5, 8],
                                              value=st.session_state.top_k)
    st.session_state.show_scores = st.toggle("Show similarity scores", value=st.session_state.show_scores)
    st.caption(f"'Not found' below similarity {APP_FLOOR.get(st.session_state.method, 0):.2f}; above it the "
               "model also says 'not found' when the passages lack the answer.")
    st.caption(f"Answers by {llm.model} via Groq" if llm else llm_note)
if acct is not None:
    with acc_col, st.popover(f"👤 {acct.email.split('@')[0][:14]}", use_container_width=True):
        st.markdown(ui.user_chip(acct.email), unsafe_allow_html=True)
        if st.button("↩  Sign out", use_container_width=True):
            acct.sign_out()
            st.session_state.convs = None
            start_new_chat()
            clear_uploads()
            st.rerun()

method, top_k, show_scores = st.session_state.method, st.session_state.top_k, st.session_state.show_scores

# ---------------------------------------------------------------- chat page
if page == "💬 Chat":
    rag = st.session_state.get("upload_rag") or base
    pending = st.session_state.pop("pending_q", None)
    if not st.session_state.history and not pending:
        st.markdown(ui.hero(len(base.chunks), llm.model if llm else "retrieval only"), unsafe_allow_html=True)
        st.markdown('<div class="welcome-title">Try one of these, or attach your own notes with ＋</div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            with cols[i % 2], st.container(key=f"example{i}"):
                if st.button(ex, key=f"ex_{i}", use_container_width=True):
                    st.session_state.pending_q = ex
                    st.rerun()
    if st.session_state.get("save_error"):
        st.warning(f"This answer was not saved ({st.session_state.pop('save_error')}).")
    for turn in st.session_state.history:
        render_turn(turn, show_scores)

    # which material is searched: a small bar above the chat box
    if st.session_state.get("upload_names"):
        b1, b2 = st.columns([5, 1.3], vertical_alignment="center")
        b1.markdown(ui.attach_bar(st.session_state.upload_names), unsafe_allow_html=True)
        if b2.button("Use textbooks", use_container_width=True):
            clear_uploads()
            st.rerun()

    msg = st.chat_input("Ask anything about the course material…  (＋ to attach PDF, PPTX, DOCX, TXT)",
                        accept_file="multiple", file_type=[e.strip(".") for e in READERS])
    q, files = pending, []
    if msg is not None:
        q = (msg.text or "").strip() if hasattr(msg, "text") else str(msg)
        files = list(getattr(msg, "files", []) or [])

    if files:
        with st.spinner(f"Reading and indexing {len(files)} file(s)…"):
            fresh = index_uploads(files, base)
            prev = st.session_state.get("upload_rag")
            if fresh is not None and prev is not None:  # add to the files already attached in this chat
                fresh = RAGPipeline.from_chunks(pd.concat([prev.chunks, fresh.chunks], ignore_index=True), base)
        if fresh is None:
            st.error("No readable text found in the attached files.")
        else:
            st.session_state.upload_rag = rag = fresh
            st.session_state.upload_names = sorted(set((st.session_state.get("upload_names") or [])
                                                       + [f.name for f in files]))
            if not q:
                st.toast(f"Attached {len(files)} file(s). Ask a question about them.", icon="📎")
                st.rerun()

    if q:
        err = validate(q)
        if err:
            st.warning(err)
        else:
            with st.chat_message("user", avatar="👤"):
                st.markdown(q)
            with st.chat_message("assistant", avatar="✨"):
                with st.spinner("Searching the material…"):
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
                meta = (f"{METHODS[r['method']]} · retrieval {r['retrieval_s']:.2f}s · "
                        f"answer {r['generation_s']:.1f}s")
                if sq != q:
                    md += f"\n\n_Searched for: {sq}_"
                md += f"\n\n_{meta}_"
                turn = {"q": q, "a": "" if r["not_found"] else (r["answer"] or ""), "md": md,
                        "sources": [] if r["not_found"] else r["sources"], "nf": r["not_found"], "meta": meta,
                        "searched": sq if sq != q else ""}
                render_answer(turn, show_scores)  # shown in place: no full redraw needed
            first_turn = not st.session_state.history
            st.session_state.history.append(turn)
            if acct is not None and acct.user is not None:
                try:
                    acct.save_turn(st.session_state.conv_id, turn)
                    if first_turn:
                        st.session_state.convs = None  # a new chat: refresh the sidebar list
                except Exception as e:
                    st.session_state.save_error = str(e)
            if first_turn or files:  # refresh the sidebar list / show the attached-files bar
                st.rerun()

# ---------------------------------------------------------------- topics page (drawn only when open)
elif page == "🗺️ Topics":
    tm_path = P.MODELS / "topic_map.parquet"
    if tm_path.exists():
        st.markdown("### Topic map of the course material")
        st.caption("Each dot is a passage, placed by its meaning (sentence embeddings reduced with PCA) and "
                   "coloured by its K-means topic cluster.")
        st.plotly_chart(topic_figure(), width="stretch")
    else:
        st.info("Topic map not built yet.")

# ---------------------------------------------------------------- library page
else:
    st.markdown("### Built-in course material")
    s = corpus_summary()
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", f"{len(s):,}")
    c2.metric("Words", f"{int(s.words.sum()):,}")
    c3.metric("Passages", f"{len(base.chunks):,}")
    st.dataframe(s, width="stretch", hide_index=True)
    st.caption("Sources: scikit-learn User Guide (BSD-3), Python Data Science Handbook by Jake VanderPlas "
               "(text CC BY-NC-ND 3.0), Dive into Deep Learning by Zhang, Lipton, Li and Smola (CC BY-SA 4.0). "
               "Passages are shown for study purposes with attribution.")
    st.caption("A study aid for revision. It is not for completing graded assessments.")

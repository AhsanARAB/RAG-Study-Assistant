"""Look and feel of the Streamlit app: dark theme styles and small HTML pieces."""
from __future__ import annotations

import html

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg: #0B0F19; --panel: #121829; --panel-2: #182036; --line: #24304A;
  --text: #E6E9F2; --muted: #93A0BA; --accent: #7C5CFF; --accent-2: #22D3EE; --ok: #34D399; --warn: #F59E0B;
}
html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton, .stChatInput { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(124,92,255,0.18), transparent 60%),
    radial-gradient(700px 420px at -10% 10%, rgba(34,211,238,0.10), transparent 60%),
    var(--bg);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1080px; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.01em; }

/* sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0F1424 0%, #0B0F19 100%); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .stButton > button { width: 100%; justify-content: flex-start; text-align: left;
  background: transparent; border: 1px solid transparent; color: var(--text); border-radius: 10px; padding: 0.45rem 0.7rem; }
section[data-testid="stSidebar"] .stButton > button div, section[data-testid="stSidebar"] .stButton > button p { justify-content: flex-start !important; text-align: left !important; width: 100%; }
section[data-testid="stSidebar"] .stButton > button:hover { background: var(--panel-2); border-color: var(--line); }
section[data-testid="stSidebar"] .stButton > button[kind="primary"] { background: linear-gradient(135deg, var(--accent), #5B8CFF);
  border: none; justify-content: center; font-weight: 600; }
.brand { display: flex; align-items: center; gap: 10px; margin: 0.2rem 0 1.1rem; }
.brand .logo { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-size: 18px;
  background: linear-gradient(135deg, var(--accent), var(--accent-2)); }
.brand .name { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.08rem; line-height: 1.1; }
.brand .sub { color: var(--muted); font-size: 0.74rem; }
.user-chip { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel); margin-bottom: 0.6rem; }
.user-chip .av { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; font-weight: 700;
  background: linear-gradient(135deg, #F472B6, var(--accent)); color: white; font-size: 0.85rem; }
.user-chip .em { font-size: 0.82rem; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.user-chip .st { font-size: 0.7rem; color: var(--ok); }
.side-label { color: var(--muted); font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase; margin: 1rem 0 0.35rem; }

/* hero */
.hero { padding: 1.6rem 1.8rem; border: 1px solid var(--line); border-radius: 20px; margin-bottom: 1.2rem;
  background: linear-gradient(135deg, rgba(124,92,255,0.16), rgba(34,211,238,0.06)); }
.hero h1 { font-size: 2.3rem; margin: 0 0 0.3rem; background: linear-gradient(90deg, #FFFFFF, #B9A8FF 60%, #67E8F9);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: var(--muted); margin: 0 0 0.9rem; font-size: 1rem; }
.pill { display: inline-block; padding: 4px 11px; margin: 0 6px 6px 0; border-radius: 999px; font-size: 0.76rem;
  border: 1px solid var(--line); background: rgba(18,24,41,0.7); color: var(--text); }
.pill b { color: var(--accent-2); font-weight: 600; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 8px 14px; border-radius: 10px 10px 0 0; }

/* chat */
[data-testid="stChatMessage"] { background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
  padding: 0.9rem 1rem; margin-bottom: 0.7rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--panel-2); }
[data-testid="stChatInput"] { border-radius: 14px; }
[data-testid="stChatInput"] textarea { font-size: 0.98rem; }

/* sources */
.src-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 8px; margin: 0.6rem 0 0.2rem; }
.src { border: 1px solid var(--line); background: rgba(11,15,25,0.6); border-radius: 12px; padding: 9px 11px; }
.src .n { display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: 6px; font-size: 0.72rem;
  font-weight: 700; background: var(--accent); color: white; margin-right: 6px; }
.src .doc { font-size: 0.8rem; font-weight: 600; color: var(--text); }
.src .sec { font-size: 0.75rem; color: var(--muted); margin-top: 3px; }
.src .chip { display: inline-block; font-size: 0.68rem; padding: 1px 7px; border-radius: 999px; margin-top: 6px;
  border: 1px solid var(--line); color: var(--accent-2); margin-right: 4px; }
.meta { color: var(--muted); font-size: 0.75rem; margin-top: 0.4rem; }
.nf { border: 1px solid rgba(245,158,11,0.35); background: rgba(245,158,11,0.08); border-radius: 12px; padding: 10px 12px; }
.nf b { color: var(--warn); }

/* example cards on the welcome screen */
.welcome-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.05rem; margin: 0.4rem 0 0.6rem; color: var(--muted); }
[class*="st-key-example"] .stButton > button { height: 100%; min-height: 84px;
  text-align: left; white-space: normal; border-radius: 14px; border: 1px solid var(--line);
  background: var(--panel); color: var(--text); padding: 0.8rem 0.9rem; }
[class*="st-key-example"] .stButton > button { justify-content: flex-start; }
[class*="st-key-example"] .stButton > button div, [class*="st-key-example"] .stButton > button p { text-align: left !important; width: 100%; font-size: 0.92rem; }
[class*="st-key-example"] .stButton > button:hover { border-color: var(--accent); background: var(--panel-2); }

.attach { border: 1px dashed var(--accent); background: rgba(124,92,255,0.08); border-radius: 12px;
  padding: 8px 12px; font-size: 0.85rem; color: var(--text); }
.attach b { color: var(--accent-2); font-weight: 600; }
/* login */
.login-wrap { text-align: center; margin-top: 4vh; }
.login-logo { width: 64px; height: 64px; border-radius: 18px; margin: 0 auto 0.8rem; display: grid; place-items: center;
  font-size: 32px; background: linear-gradient(135deg, var(--accent), var(--accent-2)); box-shadow: 0 10px 40px rgba(124,92,255,0.35); }
.login-wrap h1 { font-size: 2.2rem; margin: 0; background: linear-gradient(90deg, #FFFFFF, #B9A8FF 60%, #67E8F9);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.login-wrap p { color: var(--muted); margin: 0.4rem 0 1.4rem; }
div[data-testid="stForm"] { background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 1.2rem 1.2rem 0.6rem; }
.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button {
  background: linear-gradient(135deg, var(--accent), #5B8CFF); border: none; color: white; font-weight: 600; border-radius: 10px; }
.features { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin-top: 1.2rem; }
.features .pill { font-size: 0.74rem; }
</style>
"""

HIDE_SIDEBAR = """
<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none; }
.block-container { max-width: 560px; }
</style>
"""


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def brand() -> str:
    return ('<div class="brand"><div class="logo">📚</div><div><div class="name">RAG Study Assistant</div>'
            '<div class="sub">AIL-301 · Machine Learning Lab</div></div></div>')


def user_chip(email: str) -> str:
    initial = esc((email or "?")[0].upper())
    return (f'<div class="user-chip"><div class="av">{initial}</div><div style="min-width:0">'
            f'<div class="em">{esc(email)}</div><div class="st">● Signed in · chats are saved</div></div></div>')


def hero(n_chunks: int, model: str) -> str:
    return ('<div class="hero"><h1>Ask your course material</h1>'
            '<p>Answers come only from the course material, with the document, section and page of every source. '
            'If the material does not cover a question, the assistant says so.</p>'
            f'<span class="pill"><b>{n_chunks:,}</b> passages indexed</span>'
            '<span class="pill"><b>3</b> retrieval methods</span>'
            '<span class="pill"><b>Cited</b> answers</span>'
            f'<span class="pill">Model <b>{esc(model)}</b></span></div>')


def source_cards(sources: list[dict], cite_label, show_scores: bool) -> str:
    cards = []
    for i, s in enumerate(sources, 1):
        chips = f'<span class="chip">p. {esc(s.get("page"))}</span>'
        if show_scores and s.get("score") is not None:
            chips += f'<span class="chip">score {float(s["score"]):.2f}</span>'
        cards.append(f'<div class="src"><span class="n">{i}</span><span class="doc">{esc(s.get("document"))}</span>'
                     f'<div class="sec">{esc(s.get("section") or "")}</div>{chips}</div>')
    return '<div class="src-grid">' + "".join(cards) + "</div>"


def not_found() -> str:
    return ('<div class="nf"><b>Not found in the material.</b> The course documents do not seem to cover this '
            'question. Try rephrasing it, or upload the notes that cover it.</div>')


def meta(text: str) -> str:
    return f'<div class="meta">{esc(text)}</div>'


def attach_bar(names: list[str]) -> str:
    files = ", ".join(esc(n) for n in names)
    return (f'<div class="attach">📎 Searching your attached file(s): <b>{files}</b></div>')

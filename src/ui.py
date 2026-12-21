"""Look and feel of the Streamlit app: dark theme styles and small HTML pieces."""
from __future__ import annotations

import html

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

:root {
  --bg: #0A0A0A; --side: #0F0F0F; --panel: #141414; --panel-2: #1C1C1C; --line: #262626; --line-2: #333333;
  --text: #EDEDED; --muted: #8A8A8A; --faint: #5C5C5C; --warn: #D4A24C;
}
html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton, .stChatInput, h1, h2, h3 {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: var(--bg); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 820px; }
h1, h2, h3 { letter-spacing: -0.02em; font-weight: 600; }
p, li { line-height: 1.65; }

/* buttons: plain, hairline borders, white primary */
.stButton button, [data-testid="stPopover"] button, div[data-testid="stFormSubmitButton"] button {
  background: transparent; border: 1px solid var(--line); color: var(--text); border-radius: 10px;
  box-shadow: none; font-weight: 500; }
.stButton button:hover, [data-testid="stPopover"] button:hover { background: var(--panel-2); border-color: var(--line-2); color: var(--text); }
.stButton button[kind="primary"], div[data-testid="stFormSubmitButton"] button {
  background: #EDEDED; color: #0A0A0A; border: 1px solid #EDEDED; font-weight: 600; }
.stButton button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] button:hover {
  background: #FFFFFF; color: #0A0A0A; border-color: #FFFFFF; }

/* sidebar: new chat + a plain list of chats */
section[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .stButton button { width: 100%; justify-content: flex-start !important; text-align: left !important;
  border: 1px solid transparent; padding: 0.4rem 0.65rem; font-weight: 400; color: #CFCFCF; font-size: 0.9rem; }
section[data-testid="stSidebar"] .stButton button div, section[data-testid="stSidebar"] .stButton button p {
  justify-content: flex-start !important; text-align: left !important; width: 100%; }
section[data-testid="stSidebar"] .stButton button:hover { background: var(--panel-2); border-color: transparent; }
section[data-testid="stSidebar"] .stButton button[kind="primary"] { background: transparent; color: var(--text);
  border: 1px solid var(--line); font-weight: 500; }
section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover { background: var(--panel-2); }
[class*="st-key-current"] .stButton button { background: var(--panel-2) !important; color: var(--text) !important; }
.brand { margin: 0.1rem 0 1.1rem 0.2rem; }
.brand .name { font-weight: 600; font-size: 1rem; color: var(--text); letter-spacing: -0.01em; }
.brand .sub { color: var(--muted); font-size: 0.75rem; margin-top: 2px; }
.side-label { color: var(--faint); font-size: 0.75rem; font-weight: 500; margin: 1.2rem 0 0.3rem 0.65rem; }
.user-chip { padding: 2px 2px 10px; margin-bottom: 0.4rem; border-bottom: 1px solid var(--line); }
.user-chip .em { font-size: 0.85rem; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.user-chip .st { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }

/* page switcher */
[data-testid="stButtonGroup"] button { background: transparent; border: none; color: var(--muted); box-shadow: none; }
[data-testid="stButtonGroup"] button[kind*="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"] {
  background: var(--panel-2); color: var(--text); }

/* welcome */
.hero { text-align: center; margin: 9vh 0 1.6rem; }
.hero h1 { font-size: 2rem; margin: 0 0 0.5rem; color: var(--text); }
.hero p { color: var(--muted); margin: 0 auto; font-size: 0.95rem; max-width: 520px; }
.welcome-title { color: var(--faint); font-size: 0.8rem; margin: 1.4rem 0 0.5rem; text-align: center; }
[class*="st-key-example"] .stButton button { height: 100%; min-height: 64px; white-space: normal;
  border-radius: 12px; border: 1px solid var(--line); background: transparent; color: #CFCFCF; padding: 0.7rem 0.9rem;
  justify-content: flex-start !important; }
[class*="st-key-example"] .stButton button div, [class*="st-key-example"] .stButton button p {
  text-align: left !important; width: 100%; font-size: 0.88rem; }
[class*="st-key-example"] .stButton button:hover { background: var(--panel); border-color: var(--line-2); }

/* chat: user on the right in a grey bubble, assistant as plain text, no avatars */
[data-testid="stChatMessage"] { background: transparent; border: none; padding: 0.2rem 0; margin-bottom: 0.6rem; gap: 0; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessage"] > img, [data-testid="stChatMessage"] [data-testid*="Avatar"] { display: none !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { justify-content: flex-end !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  flex: 0 1 auto !important; width: auto !important; max-width: 78%; margin-left: auto !important; margin-right: 0 !important;
  background: var(--panel-2); border-radius: 18px; padding: 0.55rem 1rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] { margin: 0 !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] > div {
  flex: none !important; }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg); }
[data-testid="stBottomBlockContainer"] { max-width: 820px !important; margin: 0 auto !important; }
[data-testid="stChatInput"] { border-radius: 22px; background: var(--panel); border: 1px solid var(--line); }
[data-testid="stChatInput"]:focus-within, [data-testid="stChatInput"] > div { border-color: var(--line-2) !important; }
[data-testid="stChatInput"] textarea { font-size: 0.95rem; }

/* sources: small numbered rows */
.src-grid { display: flex; flex-wrap: wrap; gap: 6px; margin: 0.7rem 0 0.1rem; }
.src { border: 1px solid var(--line); border-radius: 8px; padding: 4px 9px; font-size: 0.78rem; color: #BDBDBD;
  max-width: 100%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.src .n { color: var(--muted); margin-right: 5px; font-variant-numeric: tabular-nums; }
.src .doc { color: #D6D6D6; }
.src .sec, .src .chip { color: var(--muted); }
.meta { color: var(--faint); font-size: 0.75rem; margin-top: 0.45rem; }
.nf { border-left: 2px solid var(--warn); padding: 2px 0 2px 12px; color: #CFCFCF; }
.nf b { color: var(--text); font-weight: 600; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 10px; background: transparent; }
[data-testid="stExpander"] summary { font-size: 0.82rem; color: var(--muted); }

.attach { border: 1px solid var(--line); border-radius: 10px; padding: 7px 12px; font-size: 0.83rem; color: var(--muted); }
.attach b { color: var(--text); font-weight: 500; }

/* login */
.login-wrap { text-align: center; margin-top: 10vh; }
.login-wrap h1 { font-size: 1.7rem; margin: 0; color: var(--text); }
.login-wrap p { color: var(--muted); margin: 0.5rem 0 1.6rem; font-size: 0.92rem; }
div[data-testid="stForm"] { background: transparent; border: 1px solid var(--line); border-radius: 14px; padding: 1.2rem 1.2rem 0.6rem; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--text); }
.stTextInput input { background: var(--panel); border-color: var(--line); }
.login-foot { text-align: center; color: var(--faint); font-size: 0.78rem; margin-top: 1rem; }
[class*="st-key-example"] .stButton button * { justify-content: flex-start !important; text-align: left !important; }
section[data-testid="stSidebar"] .stButton button * { justify-content: flex-start !important; min-width: 0; overflow: hidden; }
section[data-testid="stSidebar"] [class*="st-key-chat"] .stButton button p, section[data-testid="stSidebar"] [class*="st-key-current"] .stButton button p {
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
</style>
"""

HIDE_SIDEBAR = """
<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none; }
.block-container { max-width: 420px; }
</style>
"""


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def brand() -> str:
    return ('<div class="brand"><div class="name">Study Assistant</div>'
            '<div class="sub">AIL-301 Machine Learning Lab</div></div>')


def user_chip(email: str) -> str:
    return (f'<div class="user-chip"><div class="em">{esc(email)}</div>'
            '<div class="st">Your chats are saved to this account</div></div>')


def hero(n_chunks: int, model: str) -> str:
    return ('<div class="hero"><h1>What would you like to revise?</h1>'
            f'<p>Answers come from {n_chunks:,} passages of the course textbooks, with the book, section and page '
            'of every source. If the material does not cover a question, the assistant says so.</p></div>')


def source_cards(sources: list[dict], cite_label, show_scores: bool) -> str:
    rows = []
    for i, s in enumerate(sources, 1):
        extra = f' · score {float(s["score"]):.2f}' if show_scores and s.get("score") is not None else ""
        sec = f' · {esc(s.get("section"))}' if s.get("section") else ""
        rows.append(f'<div class="src" title="{esc(s.get("document"))}{sec}"><span class="n">{i}</span>'
                    f'<span class="doc">{esc(s.get("document"))}</span><span class="sec">{sec}</span>'
                    f'<span class="chip"> · p. {esc(s.get("page"))}{extra}</span></div>')
    return '<div class="src-grid">' + "".join(rows) + "</div>"


def not_found() -> str:
    return ('<div class="nf"><b>Not found in the material.</b> The course documents do not seem to cover this '
            'question. Try rephrasing it, or attach the notes that cover it.</div>')


def meta(text: str) -> str:
    return f'<div class="meta">{esc(text)}</div>'


def attach_bar(names: list[str]) -> str:
    files = ", ".join(esc(n) for n in names)
    return f'<div class="attach">Searching your attached files: <b>{files}</b></div>'

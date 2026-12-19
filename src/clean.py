"""Text cleaning helpers shared by both projects."""
import html
import re
import unicodedata

_WS = re.compile(r"[ \t\u00a0]+")
_MULTI_NL = re.compile(r"\n\s*\n+")
_TAG = re.compile(r"<[^>]+>")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_BULLET = re.compile(r"^\s*([-\u2022\u25aa\u25cf*\u2013]|\d+[.)])\s+", re.MULTILINE)


def clean_text(text: str) -> str:
    """Normalise one block of raw text.

    Steps: decode HTML entities, drop leftover tags, normalise unicode,
    join words split by a hyphen at a line end, turn bullets into "- ",
    squeeze spaces and blank lines.
    """
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = _TAG.sub(" ", t)
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _HYPHEN_BREAK.sub(r"\1\2", t)
    t = _BULLET.sub("- ", t)
    t = _WS.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    t = _MULTI_NL.sub("\n\n", t)
    return t.strip()


def normalise_for_dedup(text: str) -> str:
    """Lower-case, alphanumeric-only form used to find exact duplicates."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

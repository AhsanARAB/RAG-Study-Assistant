"""Turn course documents into (document, section, page, text) records.

Supported: PDF (PyMuPDF), DOCX (python-docx), PPTX (python-pptx), plain text,
Markdown (.md), reStructuredText (.rst) and Jupyter notebooks (.ipynb).
PDF/PPTX keep their real page/slide numbers. For the text formats a "page"
is a running page of about 350 words, like a printed book page, and the
section heading is kept as well.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .clean import clean_text

WORDS_PER_PAGE = 350


# --------------------------------------------------------------------------
# Format-specific readers -> list of (section_title, text)
# --------------------------------------------------------------------------
def read_pdf(path) -> list[dict]:
    import pymupdf
    out = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            out.append({"section": "", "page": i, "text": page.get_text("text")})
    return out


def read_pptx(path) -> list[dict]:
    from pptx import Presentation
    out = []
    for i, slide in enumerate(Presentation(path).slides, start=1):
        parts, title = [], ""
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                if shape == getattr(slide.shapes, "title", None):
                    title = shape.text_frame.text.strip()
                parts.append(shape.text_frame.text)
        if slide.has_notes_slide:
            parts.append(slide.notes_slide.notes_text_frame.text)
        out.append({"section": title, "page": i, "text": "\n".join(parts)})
    return out


def read_docx(path) -> list[dict]:
    import docx
    d = docx.Document(path)
    sections, title, buf = [], "", []
    for p in d.paragraphs:
        if p.style.name.lower().startswith("heading") and p.text.strip():
            if buf:
                sections.append((title, "\n".join(buf)))
            title, buf = p.text.strip(), []
        else:
            buf.append(p.text)
    for t in d.tables:
        buf.append("\n".join(" | ".join(c.text for c in row.cells) for row in t.rows))
    if buf:
        sections.append((title, "\n".join(buf)))
    return paginate(sections)


_RST_ROLE = re.compile(r":[a-z:]+:`~?([^`<]*?)(?:\s*<[^>]+>)?`")
_RST_HEADING_LINE = re.compile(r"^([=\-~^\"'`#*+])\1{3,}\s*$")


def read_rst(path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    sections, title, buf = [], "", []
    skip_indent = None
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # heading = text line followed by an underline of the same length or longer
        if line.strip() and _RST_HEADING_LINE.match(nxt) and len(nxt.strip()) >= len(line.strip()) - 1 \
                and not line.startswith(" "):
            if buf:
                sections.append((title, "\n".join(buf)))
            title, buf = line.strip(), []
            i += 2
            continue
        if _RST_HEADING_LINE.match(line):
            i += 1
            continue
        if skip_indent is not None:
            if line.strip() and not line.startswith(" " * (skip_indent + 1)):
                skip_indent = None
            else:
                i += 1
                continue
        s = line.strip()
        if s.startswith(".. "):
            # drop directives whose body is not prose (figures, code, includes, comments)
            if re.match(r"\.\. (figure|image|plot|code-block|literalinclude|include|raw|"
                        r"currentmodule|autosummary|toctree|topic|_|\|)", s) or s.startswith(".. _"):
                skip_indent = len(line) - len(line.lstrip())
            i += 1
            continue
        if re.match(r"^\s*:(target|scale|align|alt|width|class|caption|toctree|maxdepth)", line):
            i += 1
            continue
        if "|details-" in s or s.startswith(">>>") or s.startswith("..."):
            i += 1
            continue
        buf.append(line)
        i += 1
    if buf:
        sections.append((title, "\n".join(buf)))
    return paginate([(t, _clean_rst_inline(x)) for t, x in sections])


def _clean_rst_inline(text: str) -> str:
    text = re.sub(r":[a-z:]+:`~?([^`<]*?)\s*(?:<[^>]*>)?`", r"\1", text, flags=re.DOTALL)  # roles
    text = re.sub(r"`([^`<]+?)\s*<[^>]*>`__?", r"\1", text, flags=re.DOTALL)              # links
    text = re.sub(r"`([^`]+)`_+", r"\1", text)
    text = re.sub(r"\[[A-Za-z0-9]+\]_", "", text)                                          # citations
    text = text.replace("``", "").replace("**", "").replace("::", ":")
    return text


def _strip_md(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)           # code blocks
    text = re.sub(r":begin_tab:.*?:end_tab:", " ", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)                 # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)               # links -> text
    text = re.sub(r":(label|eqlabel|numref|eqref|cite|width)?:`[^`]*`", " ", text)
    text = re.sub(r"^:(label|width|eqlabel)?:.*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def read_markdown(path) -> list[dict]:
    text = _strip_md(Path(path).read_text(encoding="utf-8"))
    return paginate(_split_md_sections(text))


def _split_md_sections(text: str) -> list[tuple[str, str]]:
    sections, title, buf = [], "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s+(.*)", line)
        if m:
            if buf:
                sections.append((title, "\n".join(buf)))
            title, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if buf:
        sections.append((title, "\n".join(buf)))
    return sections


def read_ipynb(path) -> list[dict]:
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    md = []
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and "BOOK_INFORMATION" not in src and "NAVIGATION" not in src:
            md.append(src)
    return paginate(_split_md_sections(_strip_md("\n\n".join(md))))


def read_txt(path) -> list[dict]:
    return paginate([("", Path(path).read_text(encoding="utf-8", errors="ignore"))])


READERS = {".pdf": read_pdf, ".pptx": read_pptx, ".docx": read_docx, ".rst": read_rst,
           ".md": read_markdown, ".ipynb": read_ipynb, ".txt": read_txt}


# --------------------------------------------------------------------------
# Common post-processing
# --------------------------------------------------------------------------
def paginate(sections, start_page: int = 1) -> list[dict]:
    """Give text sections running page numbers of WORDS_PER_PAGE words."""
    out, words_so_far = [], 0
    for title, text in sections:
        out.append({"section": title, "page": start_page + words_so_far // WORDS_PER_PAGE, "text": text})
        words_so_far += len(text.split())
    return out


def strip_repeated_lines(pages: list[dict], min_fraction: float = 0.5) -> list[dict]:
    """Remove headers/footers: short lines that repeat on at least half the pages."""
    if len(pages) < 4:
        return pages
    from collections import Counter
    counts = Counter()
    for p in pages:
        counts.update({l.strip() for l in p["text"].splitlines() if 0 < len(l.strip()) < 80})
    repeated = {l for l, n in counts.items() if n >= min_fraction * len(pages)}
    for p in pages:
        p["text"] = "\n".join(l for l in p["text"].splitlines() if l.strip() not in repeated)
    return pages


def load_document(path, title: str | None = None) -> list[dict]:
    """Read one file -> list of records {document, section, page, text} with cleaned text."""
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    pages = reader(path)
    if path.suffix.lower() in {".pdf", ".pptx"}:
        pages = strip_repeated_lines(pages)
    doc = title or path.stem
    out = []
    for p in pages:
        t = clean_text(re.sub(r"(?m)^\s*\d+\s*$", "", p["text"]))  # lone page numbers
        if len(t.split()) >= 5:
            out.append({"document": doc, "section": p["section"], "page": int(p["page"]), "text": t})
    return out


def load_many(paths_with_titles) -> list[dict]:
    """paths_with_titles: list of (title, [paths...]); several files can form one document."""
    out = []
    for title, paths in paths_with_titles:
        page_offset = 0
        for p in paths:
            recs = load_document(p, title)
            for r in recs:
                r["page"] += page_offset
            if recs:
                page_offset = max(r["page"] for r in recs)
            out.extend(recs)
    return out

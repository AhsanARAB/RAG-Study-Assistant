"""Project-specific settings for the RAG Study Assistant. The notebooks and the
app only talk to the data through this module (HealthRAG has its own)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .chunk import chunk_frame

NAME = "RAG Study Assistant"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

KEY_COL = "section_key"         # a chunk is "correct" if it comes from the gold section
STYLE_COL = "style"             # direct / paraphrase / unanswerable
UNANSWERABLE = "unanswerable"
CHUNK_SIZES = [200, 300, 500]
OVERLAP = 50

DOMAIN_RULES = ("5. You are a study assistant for a machine learning course. Explain clearly for a "
                "student, and do not write solutions to graded assignments.")


def eval_path() -> Path:
    reviewed = ROOT / "eval" / "eval_set.csv"
    return reviewed if reviewed.exists() else ROOT / "eval" / "eval_set_draft.csv"


def load_eval() -> pd.DataFrame:
    df = pd.read_csv(eval_path()).fillna({"section_key": "", "also_correct_section_keys": ""})
    df["is_unanswerable"] = df[STYLE_COL] == UNANSWERABLE
    df["gold"] = [
        {k for k in [g, *str(extra).split(";")] if k}
        for g, extra in zip(df[KEY_COL], df["also_correct_section_keys"])
    ]
    return df


def load_kb() -> pd.DataFrame:
    return pd.read_parquet(DATA / "pages.parquet")


def make_chunks(size: int = 300, overlap: int = OVERLAP, pages: pd.DataFrame | None = None) -> pd.DataFrame:
    pages = load_kb() if pages is None else pages
    return chunk_frame(pages, "text", size=size, overlap=overlap,
                       keep_cols=["document", "section", "page", "section_key"])


def cite_label(chunk) -> str:
    sec = f", {chunk['section']}" if chunk.get("section") else ""
    return f"{chunk['document']}{sec}, p. {chunk['page']}"


def cite_link(chunk) -> str:
    return ""

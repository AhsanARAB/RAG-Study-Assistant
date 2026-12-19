"""Split text into overlapping chunks.

Length is counted in words (whitespace tokens). For English, 300 words is
roughly 400 sub-word tokens, which fits easily in the embedding model's
512-token window.
"""
from typing import Iterable

import pandas as pd


def split_words(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """Split one text into chunks of at most `size` words, `overlap` shared."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        # Skip a tiny tail that is already fully covered by the overlap.
        if start > 0 and len(piece) <= overlap:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def chunk_frame(df: pd.DataFrame, text_col: str, size: int = 300, overlap: int = 50,
                keep_cols: Iterable[str] = (), prefix_col: str | None = None) -> pd.DataFrame:
    """Chunk every row of `df[text_col]` and copy metadata columns to each chunk.

    If `prefix_col` is given, its value (for example the topic or document
    title) is put in front of every chunk so that retrieval can see it.
    """
    rows = []
    for _, r in df.iterrows():
        pieces = split_words(r[text_col], size, overlap)
        for i, piece in enumerate(pieces):
            text = f"{r[prefix_col]}: {piece}" if prefix_col else piece
            row = {c: r[c] for c in keep_cols}
            row.update({"chunk_no": i, "n_chunks": len(pieces), "chunk_text": text,
                        "chunk_length": len(text.split())})
            rows.append(row)
    out = pd.DataFrame(rows)
    out.insert(0, "chunk_id", range(len(out)))
    return out

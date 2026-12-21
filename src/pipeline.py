"""The full question-answering pipeline used by the Streamlit app and notebook 03.

question -> retriever (TF-IDF / dense K-NN / K-means filtered) -> top-k chunks
         -> "not found" threshold -> LLM answer with citations
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .generate import NOT_FOUND, build_rag_prompt, format_context, is_not_found
from .retrieve import DenseRetriever, Encoder, KMeansRetriever

METHODS = {"tfidf": "TF-IDF (keyword baseline)", "dense": "Dense K-NN (BGE + FAISS)",
           "kmeans": "K-means topic-filtered"}


# Lower similarity floor used by the app. The tuned thresholds in config.json were chosen on
# full-sentence evaluation questions; short or misspelled questions ("what is k mean") score
# below them although the material covers the topic. Above this floor the language model
# decides, and it replies "not found" when the passages do not contain the answer.
APP_FLOOR = {"dense": 0.5, "kmeans": 0.5, "tfidf": 0.02}
# Embeddings can miss a rare term ("elbow method"); if the question shares such words with a
# passage (TF-IDF cosine at or above this), the app passes the keyword matches to the model.
APP_KEYWORD_FLOOR = 0.1


class _Tfidf:
    """TF-IDF retriever rebuilt from the saved vectorizer (no refitting)."""

    def __init__(self, vectorizer, texts):
        self.vectorizer = vectorizer
        self.matrix = vectorizer.transform(texts)

    def search(self, question, k):
        scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class RAGPipeline:
    def __init__(self, models_dir: str | Path, cite_label, domain_rules: str = "", encoder: Encoder | None = None):
        models_dir = Path(models_dir)
        self.config = json.loads((models_dir / "config.json").read_text())
        self.chunks = pd.read_parquet(models_dir / "chunks.parquet")
        emb = np.load(models_dir / "embeddings.npy").astype("float32")
        self.encoder = encoder or Encoder(self.config["embedding_model"], device="cpu")
        self.retrievers = {
            "tfidf": _Tfidf(joblib.load(models_dir / "tfidf_vectorizer.joblib"), self.chunks.chunk_text),
            "dense": DenseRetriever(emb, self.encoder),
            "kmeans": KMeansRetriever(emb, kmeans=joblib.load(models_dir / "kmeans.joblib"),
                                      n_probe=self.config.get("n_probe", 2), encoder=self.encoder),
        }
        self.cite_label = cite_label
        self.domain_rules = domain_rules

    @classmethod
    def from_chunks(cls, chunks: pd.DataFrame, base: "RAGPipeline") -> "RAGPipeline":
        """Index user-uploaded documents in memory, reusing the base pipeline's encoder,
        settings and thresholds (used by the app's upload feature)."""
        from .retrieve import TfidfRetriever
        self = cls.__new__(cls)
        self.config = dict(base.config)
        self.chunks = chunks.reset_index(drop=True)
        self.encoder = base.encoder
        self.cite_label, self.domain_rules = base.cite_label, base.domain_rules
        emb = self.encoder.encode_passages(self.chunks.chunk_text.tolist(), show_progress=False)
        n_clusters = max(2, min(self.config.get("n_clusters", 8), len(self.chunks) // 15))
        self.retrievers = {
            "tfidf": TfidfRetriever(self.chunks.chunk_text, min_df=1, max_df=1.0),
            "dense": DenseRetriever(emb, self.encoder),
        }
        if len(self.chunks) >= 30:
            self.retrievers["kmeans"] = KMeansRetriever(emb, n_clusters=n_clusters,
                                                        n_probe=min(self.config.get("n_probe", 2), n_clusters),
                                                        encoder=self.encoder)
        return self

    def retrieve(self, question: str, method: str = None, k: int = None) -> list[dict]:
        method = method if method in self.retrievers else self.config["default_method"]
        if method not in self.retrievers:
            method = "dense"
        k = min(k or self.config["top_k"], len(self.chunks))
        hits = self.retrievers[method].search(question, k)
        out = []
        for idx, score in hits:
            row = self.chunks.iloc[idx].to_dict()
            row["score"] = score
            out.append(row)
        return out

    def answer(self, question: str, llm=None, method: str = None, k: int = None,
               threshold: float | None = None, keyword_fallback: bool = False) -> dict:
        method = method if method in self.retrievers else self.config["default_method"]
        if method not in self.retrievers:
            method = "dense"
        t0 = time.perf_counter()
        hits = self.retrieve(question, method, k)
        t_ret = time.perf_counter() - t0
        if threshold is None:
            threshold = self.config["thresholds"].get(method, 0.0)
        top = hits[0]["score"] if hits else 0.0
        result = {"question": question, "method": method, "sources": hits, "top_score": top,
                  "threshold": threshold, "retrieval_s": t_ret, "generation_s": 0.0, "llm_error": None}
        if top < threshold and keyword_fallback and method != "tfidf" and "tfidf" in self.retrievers:
            kw = self.retrieve(question, "tfidf", k)
            if kw and kw[0]["score"] >= APP_KEYWORD_FLOOR:
                hits = kw
                result.update(sources=hits, top_score=top, reason="keyword match")
                top = threshold  # let the language model decide
        if top < threshold:
            result.update(answer=NOT_FOUND, not_found=True, reason="low retrieval score")
            return result
        if llm is None:
            result.update(answer=None, not_found=False, reason="retrieval only")
            return result
        system, user = build_rag_prompt(question, format_context(hits, self.cite_label), self.domain_rules)
        t1 = time.perf_counter()
        try:
            text = llm.generate(system, user)
        except Exception as e:  # graceful fallback: show passages only
            result.update(answer=None, not_found=False, reason="llm unavailable", llm_error=str(e))
            return result
        result["generation_s"] = time.perf_counter() - t1
        nf = is_not_found(text)
        result.update(answer=NOT_FOUND if nf else text, not_found=nf, reason="model said not found" if nf else "")
        return result

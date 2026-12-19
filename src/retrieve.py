"""The three retrieval methods compared in both projects.

1. TfidfRetriever    - keyword baseline: TF-IDF vectors + cosine similarity
2. DenseRetriever    - K-nearest neighbours over sentence embeddings (FAISS)
3. KMeansRetriever   - K-means topic clusters; search only the closest clusters

All three expose `search(question, k) -> list[(chunk_index, score)]`, where
`chunk_index` is the row position in the chunk table and higher score = more
similar (cosine similarity in every case).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# --------------------------------------------------------------------------
# Sentence encoder
# --------------------------------------------------------------------------
class Encoder:
    """Wraps a sentence-transformers model. Vectors are L2-normalised, so
    the inner product equals cosine similarity."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def encode_passages(self, texts, batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=show_progress, convert_to_numpy=True).astype("float32")

    def encode_queries(self, texts, batch_size: int = 64) -> np.ndarray:
        texts = [self.query_prefix + t for t in texts]
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True).astype("float32")


# --------------------------------------------------------------------------
# 1. TF-IDF baseline
# --------------------------------------------------------------------------
class TfidfRetriever:
    name = "TF-IDF"

    def __init__(self, texts, **vectorizer_kwargs):
        params = dict(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1,
                      max_df=0.9)
        params.update(vectorizer_kwargs)
        self.vectorizer = TfidfVectorizer(**params)
        self.matrix = self.vectorizer.fit_transform(list(texts))  # rows are L2-normalised

    def search(self, question: str, k: int = 5):
        q = self.vectorizer.transform([question])
        scores = (self.matrix @ q.T).toarray().ravel()
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search_many(self, questions, k: int = 5):
        q = self.vectorizer.transform(list(questions))
        scores = (q @ self.matrix.T).toarray()
        out = []
        for row in scores:
            top = np.argsort(-row)[:k]
            out.append([(int(i), float(row[i])) for i in top])
        return out


# --------------------------------------------------------------------------
# 2. Dense K-NN with FAISS
# --------------------------------------------------------------------------
class DenseRetriever:
    name = "Dense K-NN"

    def __init__(self, embeddings: np.ndarray, encoder: Encoder | None = None):
        import faiss
        self.embeddings = np.ascontiguousarray(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])  # exact cosine K-NN
        self.index.add(self.embeddings)
        self.encoder = encoder

    def search_vectors(self, qvecs: np.ndarray, k: int = 5):
        scores, idx = self.index.search(np.ascontiguousarray(qvecs, dtype="float32"), k)
        return [[(int(i), float(s)) for i, s in zip(ri, rs) if i >= 0] for ri, rs in zip(idx, scores)]

    def search(self, question: str, k: int = 5):
        return self.search_vectors(self.encoder.encode_queries([question]), k)[0]

    def search_many(self, questions, k: int = 5, qvecs: np.ndarray | None = None):
        if qvecs is None:
            qvecs = self.encoder.encode_queries(list(questions))
        return self.search_vectors(qvecs, k)


# --------------------------------------------------------------------------
# 3. K-means topic-filtered search
# --------------------------------------------------------------------------
class KMeansRetriever:
    name = "K-means filtered"

    def __init__(self, embeddings: np.ndarray, n_clusters: int = 20, n_probe: int = 2,
                 encoder: Encoder | None = None, kmeans: KMeans | None = None, random_state: int = 42):
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.kmeans = kmeans or KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        if kmeans is None:
            self.kmeans.fit(self.embeddings)
        self.labels = self.kmeans.labels_
        c = self.kmeans.cluster_centers_
        self.centroids = (c / np.linalg.norm(c, axis=1, keepdims=True)).astype("float32")
        self.members = {j: np.where(self.labels == j)[0] for j in range(len(self.centroids))}
        self.n_probe = n_probe
        self.encoder = encoder

    def search_vectors(self, qvecs: np.ndarray, k: int = 5, n_probe: int | None = None):
        n_probe = n_probe or self.n_probe
        out = []
        for q in np.atleast_2d(qvecs):
            near = np.argsort(-(self.centroids @ q))[:n_probe]
            cand = np.concatenate([self.members[j] for j in near])
            scores = self.embeddings[cand] @ q
            top = np.argsort(-scores)[:k]
            out.append([(int(cand[i]), float(scores[i])) for i in top])
        return out

    def search(self, question: str, k: int = 5):
        return self.search_vectors(self.encoder.encode_queries([question]), k)[0]

    def search_many(self, questions, k: int = 5, qvecs: np.ndarray | None = None):
        if qvecs is None:
            qvecs = self.encoder.encode_queries(list(questions))
        return self.search_vectors(qvecs, k)


def choose_k_for_kmeans(embeddings: np.ndarray, k_values=range(5, 41, 5), random_state: int = 42,
                        sample: int = 5000):
    """Inertia (elbow) and silhouette score for each candidate cluster count."""
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(embeddings), size=min(sample, len(embeddings)), replace=False)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(embeddings)
        sil = silhouette_score(embeddings[idx], km.labels_[idx], metric="cosine")
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
    return rows


def top_terms_per_cluster(texts, labels, n_terms: int = 8):
    """Name each K-means cluster by its highest mean TF-IDF terms."""
    vec = TfidfVectorizer(stop_words="english", max_features=20000, min_df=2)
    X = vec.fit_transform(list(texts))
    terms = np.array(vec.get_feature_names_out())
    labels = np.asarray(labels)
    out = {}
    for j in sorted(set(labels)):
        mean = np.asarray(X[labels == j].mean(axis=0)).ravel()
        out[int(j)] = list(terms[np.argsort(-mean)[:n_terms]])
    return out

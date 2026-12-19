"""Build the Study Assistant corpus from open-licensed machine-learning textbooks.

Usage:
  bash dataset/download_books.sh dataset/books          # clones the three sources
  python -m src.build_corpus --books dataset/books --out data

Outputs: data/pages.parquet (one row per section/page), data/chunks_300.parquet
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from .chunk import chunk_frame
from .clean import normalise_for_dedup
from .loaders import load_many

SK = "scikit-learn/doc/modules"
PD = "PythonDataScienceHandbook/notebooks"
D2 = "d2l-en"

# 16 documents, grouped as a course reader would be.
CORPUS = [
    ("scikit-learn Guide: Supervised Classifiers (KNN, Naive Bayes, SVM, Trees, MLP)",
     [f"{SK}/neighbors.rst", f"{SK}/naive_bayes.rst", f"{SK}/svm.rst", f"{SK}/tree.rst",
      f"{SK}/neural_networks_supervised.rst"]),
    ("scikit-learn Guide: Linear Models", [f"{SK}/linear_model.rst"]),
    ("scikit-learn Guide: Ensemble Methods", [f"{SK}/ensemble.rst"]),
    ("scikit-learn Guide: Clustering", [f"{SK}/clustering.rst"]),
    ("scikit-learn Guide: Cross-Validation and Hyperparameter Tuning",
     [f"{SK}/cross_validation.rst", f"{SK}/grid_search.rst"]),
    ("scikit-learn Guide: Model Evaluation Metrics", [f"{SK}/model_evaluation.rst"]),
    ("scikit-learn Guide: Preprocessing and Dimensionality Reduction",
     [f"{SK}/preprocessing.rst", f"{SK}/decomposition.rst"]),
    ("scikit-learn Guide: Feature Selection, Mixture Models and Manifold Learning",
     [f"{SK}/feature_selection.rst", f"{SK}/mixture.rst", f"{SK}/manifold.rst"]),
    ("Python Data Science Handbook, Ch. 5: Machine Learning",
     [f"{PD}/05.{i:02d}-{n}.ipynb" for i, n in [
         (1, "What-Is-Machine-Learning"), (2, "Introducing-Scikit-Learn"),
         (3, "Hyperparameters-and-Model-Validation"), (4, "Feature-Engineering"), (5, "Naive-Bayes"),
         (6, "Linear-Regression"), (7, "Support-Vector-Machines"), (8, "Random-Forests"),
         (9, "Principal-Component-Analysis"), (10, "Manifold-Learning"), (11, "K-Means"),
         (12, "Gaussian-Mixtures"), (13, "Kernel-Density-Estimation")]]),
    ("Dive into Deep Learning, Ch. 1: Introduction", [f"{D2}/chapter_introduction/index.md"]),
    ("Dive into Deep Learning, Ch. 3: Linear Regression", f"{D2}/chapter_linear-regression"),
    ("Dive into Deep Learning, Ch. 4: Linear Classification", f"{D2}/chapter_linear-classification"),
    ("Dive into Deep Learning, Ch. 5: Multilayer Perceptrons", f"{D2}/chapter_multilayer-perceptrons"),
    ("Dive into Deep Learning, Ch. 9: Recurrent Neural Networks", f"{D2}/chapter_recurrent-neural-networks"),
    ("Dive into Deep Learning, Ch. 11: Attention Mechanisms and Transformers",
     f"{D2}/chapter_attention-mechanisms-and-transformers"),
    ("Dive into Deep Learning, Ch. 12: Optimization Algorithms", f"{D2}/chapter_optimization"),
]

LICENCES = {
    "scikit-learn": "BSD 3-Clause (scikit-learn documentation)",
    "Python Data Science Handbook": "Text CC BY-NC-ND 3.0, Jake VanderPlas",
    "Dive into Deep Learning": "CC BY-SA 4.0, Zhang, Lipton, Li and Smola",
}


def _d2l_files(books: Path, folder: str) -> list[Path]:
    """index.md first (it lists the sections in book order), then its toc entries."""
    d = books / folder
    index = (d / "index.md").read_text(encoding="utf-8")
    order = [l.strip() for l in index.split("```toc", 1)[-1].split("```", 1)[0].splitlines()
             if l.strip() and not l.strip().startswith(":")]
    files = [d / "index.md"] + [d / f"{n}.md" for n in order if (d / f"{n}.md").exists()]
    return files


def resolve(books: Path):
    out = []
    for title, spec in CORPUS:
        files = _d2l_files(books, spec) if isinstance(spec, str) else [books / p for p in spec]
        out.append((title, files))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", default="dataset/books")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = load_many(resolve(Path(args.books)))
    pages = pd.DataFrame(recs)
    pages["licence"] = pages.document.map(lambda d: next(v for k, v in LICENCES.items() if d.startswith(k)))
    n0 = len(pages)
    key = pages.text.map(normalise_for_dedup)
    pages = pages[~key.duplicated()].reset_index(drop=True)
    pages["words"] = pages.text.str.split().str.len()
    pages["section_key"] = (pages.document + "|" + pages.section + "|" + pages.page.astype(str)).map(
        lambda s: hashlib.md5(s.encode()).hexdigest()[:12])
    pages.to_parquet(out / "pages.parquet", index=False)

    chunks = chunk_frame(pages, "text", size=300, overlap=50,
                         keep_cols=["document", "section", "page", "section_key"])
    chunks.to_parquet(out / "chunks_300.parquet", index=False)

    summary = pages.groupby("document").agg(sections=("section", "count"), words=("words", "sum"),
                                            pages=("page", "max"))
    print(summary.to_string())
    print(f"\nSections: {n0} read, {len(pages)} after removing duplicates")
    print(f"Total words: {pages.words.sum():,}  (~{pages.words.sum() / 350:.0f} book pages)")
    print(f"Chunks: {len(chunks)}")


if __name__ == "__main__":
    main()

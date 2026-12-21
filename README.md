# RAG Study Assistant

**Question answering over machine-learning course material using sentence embeddings, semantic search and a large language model.**
AIL-301 Machine Learning Lab · BS(CS)-6A · Fall 2026 · Group: Muhammad Husnain Bin Saeed (leader), Abdul Wasay Rais, Muhammad Ahsan

Deployed app: https://rag-study-assistant-ail301.streamlit.app

## Problem

Students revise from hundreds of pages of notes and books, and keyword search (Ctrl+F) fails when a question is worded differently from the text ("why does my model do well on training data but badly on new data?" never matches a page titled "Overfitting"). General chatbots do not know the course material and can give confident, unsupported answers. The assistant answers **only from the course documents**, cites **document, section and page** for every answer, and says **"not found in the material"** when the documents do not cover the question.

## Objectives

1. Turn at least 10 course documents (500+ pages) into at least 1,000 cleaned chunks with metadata.
2. Build an evaluation set of 150 questions (about 20 unanswerable) and use a 2,000-question SQuAD 2.0 subset as an external check.
3. Compare three retrieval methods (TF-IDF baseline, dense K-nearest-neighbour search, K-means topic-filtered search) with cross-validation; targets Recall@5 ≥ 0.85, MRR ≥ 0.70 on held-out questions.
4. Generate cited answers with faithfulness ≥ 85% on 50 reviewed answers, with a "not found" response.
5. A Streamlit demo that answers in under 10 seconds on average.

## Data

| Dataset | Source | Size | Licence |
|---|---|---|---|
| Course corpus | 16 chapters of three open textbooks on the course topics: [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html), [Python Data Science Handbook](https://github.com/jakevdp/PythonDataScienceHandbook) ch. 5, [Dive into Deep Learning](https://d2l.ai) ch. 1, 3, 4, 5, 9, 11, 12 | 893 sections, 203,869 words (~580 book pages), 1,192 chunks of ≤300 words | BSD-3; CC BY-NC-ND 3.0; CC BY-SA 4.0 |
| Evaluation set | Drafted from the corpus with AI assistance (`eval/`) | 150 questions: 74 using the book's terms, 56 paraphrased, 20 unanswerable; 120 dev / 30 test | Project-made |
| SQuAD 2.0 dev | [rajpurkar.github.io/SQuAD-explorer](https://rajpurkar.github.io/SQuAD-explorer/) | 2,000 of 11,873 questions | CC BY-SA 4.0 |

Features per chunk: text, document, section, page, length. The corpus has no target label; for evaluation the label is the gold section of each question. Known data-quality issues (LaTeX math, code output, very short sections, topic imbalance) are analysed in `notebooks/01_data_and_eda.ipynb`.

## Method

```
documents ─► text extraction ─► cleaning ─► 300-word chunks (50 overlap) + metadata
question ─► retriever ─► top-k chunks ─► similarity threshold ("not found") ─► LLM answer with citations
             ├─ TF-IDF + cosine similarity          (baseline)
             ├─ BGE-small embeddings + FAISS K-NN   (dense)
             └─ K-means topic clusters, search the nearest clusters only
```

* **Features:** TF-IDF vectors; 384-dimensional sentence embeddings from BGE-small-en-v1.5 (all-MiniLM-L6-v2 compared as a lighter option).
* **Models:** K-nearest-neighbour search (FAISS, cosine), K-means (k chosen with elbow and silhouette).
* **Tuning:** chunk size (200/300/500), embedding model, clusters and probes, top-k (3/5/8), "not found" threshold; grid search with 5-fold cross-validation on 120 development questions; 30 test questions used once.
* **Generation:** Qwen3-8B in 4-bit, non-thinking mode, answers only from the retrieved passages with numbered citations; closed-book baseline (same model, no passages). The live app uses a hosted model through Groq's free API.
* **Metrics:** Recall@1/3/5, MRR; ROUGE-L, BERTScore; "not found" precision/recall/F1 and confusion matrix; faithfulness and correctness of 50 answers scored by an LLM judge (RAGAs-style); response time.

## Results

Measured on Google Colab (T4 GPU). Full tables and charts: `results/`, `images/` and the report (`report/`).

**Retrieval, 26 answerable held-out test questions** (chosen settings: 500-word chunks, BGE-small, top-k 5)

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| TF-IDF + cosine (baseline) | 0.462 | 0.577 | 0.654 | 0.549 |
| Dense K-NN (BGE + FAISS) | 0.462 | 0.654 | **0.769** | **0.572** |
| K-means filtered (8 clusters, 3 probed) | 0.423 | 0.615 | 0.731 | 0.541 |

Cross-validation on the 120 development questions chose dense retrieval in all 5 folds (held-out Recall@5 0.84 on average). Dense retrieval reaches 0.867 on questions in the book's wording but 0.636 on paraphrased ones, the same as TF-IDF.

**Answers (Qwen3-8B, 4-bit), 30 test questions**

| Measure | Result | Target |
|---|---|---|
| Faithfulness, 50 answers (LLM judge) | 94% | ≥ 85% |
| Correctness, 50 answers (LLM judge, 1–5) | 4.80 | |
| ROUGE-L / BERTScore F1, RAG | 0.257 / 0.840 | |
| ROUGE-L / BERTScore F1, closed-book | 0.160 / 0.861 | |
| "Not found" F1 (threshold + model) | 0.889 | |
| Average response time | 8.3 s | < 10 s |

The judge was the same model that wrote the answers, so the faithfulness score may be optimistic.

**SQuAD 2.0 external check (2,000 questions, never used for tuning):** Recall@5 0.922 (TF-IDF), 0.892 (dense), 0.865 (K-means); "not found" F1 0.52 to 0.64, because SQuAD's unanswerable questions are written to resemble their paragraph.

Targets not met: Recall@5 0.769 (target 0.85) and MRR 0.572 (target 0.70) on the course test set, and dense retrieval did not beat TF-IDF by 10 points on paraphrased questions.

## Repository

```
app.py                    Streamlit app
src/                      loaders, clean, chunk, retrieve, evaluate, generate, pipeline, project
notebooks/01_data_and_eda.ipynb            data understanding, cleaning, EDA (CPU)
notebooks/02_retrieval_experiments.ipynb   embeddings, K-means, CV tuning, test evaluation (Colab GPU)
notebooks/03_answer_generation_eval.ipynb  Qwen3 answers, baselines, answer metrics (Colab GPU)
notebooks/04_squad_external_check.ipynb    SQuAD 2.0 external check (Colab GPU)
data/  eval/  models/  results/  images/  dataset/download_books.sh
```

## How to run

**1. Rebuild the corpus (optional, the data is already in `data/`):**
```
bash dataset/download_books.sh dataset/books
python -m src.build_corpus --books dataset/books --out data
```

**2. Experiments on Google Colab (Runtime > T4 GPU).** Add two secrets in Colab's key icon: `GH_TOKEN` (a GitHub fine-grained token with Contents read/write on this repository) and, for notebook 03 with the hosted model, `GROQ_API_KEY`. Open each notebook from GitHub in Colab and run all cells in order: 02 (≈20 min), 03 (≈40 min), 04 (≈10 min). Each notebook pushes its models, results and charts back to this repository.

**3. App locally:** `pip install -r requirements.txt` then `streamlit run app.py`. Put `GROQ_API_KEY = "..."` in `.streamlit/secrets.toml` (never commit it). Without a key the app runs in retrieval-only mode. Optional saved chats: create a Supabase project, run `report/supabase_schema.sql` in its SQL Editor, and add `SUPABASE_URL = "..."` and `SUPABASE_KEY = "..."` (the publishable key) to the secrets.

**4. Deploy:** [share.streamlit.io](https://share.streamlit.io) > Create app > this repository, branch `main`, file `app.py`, Advanced settings: Python 3.11 and the secret `GROQ_API_KEY`.

## Ethics and limitations

Only open-licensed textbooks and public benchmark data are used; no personal data is collected unless a student creates an account, in which case only their email and their own chats are stored (row-level security: each user sees only their own rows). Passages are shown with attribution. English only. The language model can still make mistakes, so every answer shows its sources. The tool is a revision aid, not for completing graded assessments.

## References

1. Y. Gao et al., "Retrieval-augmented generation for large language models: A survey," arXiv:2312.10997, 2023.
2. S. Xiao et al., "C-Pack: Packed resources for general Chinese embeddings," SIGIR 2024 (BGE).
3. A. Yang et al., "Qwen3 technical report," arXiv:2505.09388, 2025.
4. M. Douze et al., "The Faiss library," arXiv:2401.08281, 2024.
5. S. Es et al., "RAGAs: Automated evaluation of retrieval augmented generation," EACL 2024.
6. P. Rajpurkar, R. Jia, P. Liang, "Know what you don't know: Unanswerable questions for SQuAD," ACL 2018.
7. scikit-learn developers, scikit-learn User Guide; J. VanderPlas, Python Data Science Handbook; A. Zhang, Z. C. Lipton, M. Li, A. J. Smola, Dive into Deep Learning.

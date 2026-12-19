# RAG Study Assistant

Question answering over machine-learning course material with Retrieval-Augmented Generation.
AIL-301 Machine Learning Lab, BS(CS)-6A, Fall 2026.

Full README (setup, results, deployed URL) follows with the final results.

## Quick structure
- `src/` pipeline code: loaders, cleaning, chunking, three retrievers (TF-IDF, dense K-NN with FAISS, K-means filtered), evaluation, answer generation
- `notebooks/` 01 data and EDA, 02 retrieval experiments (Colab), 03 answer evaluation (Colab)
- `data/` cleaned sections and chunks; `eval/` evaluation questions
- `app.py` Streamlit app

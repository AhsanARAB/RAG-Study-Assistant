---
title: "RAG-Based Study Assistant"
subtitle: "Question Answering over Course Material using Sentence Embeddings, Semantic Search and a Large Language Model"
author:
  - "Muhammad Husnain Bin Saeed (02-134241-012, Group Leader)"
  - "Abdul Wasay Rais (02-134241-067)"
  - "Muhammad Ahsan (02-134241-101)"
date: "AIL-301 Machine Learning Lab · BS(CS)-6A · Fall 2026"
---

# Abstract

Students revise from hundreds of pages of notes and textbooks, and general-purpose chatbots can give answers that are not grounded in that material. We built a Retrieval-Augmented Generation (RAG) study assistant that answers questions only from course documents, cites the document, section and page of every answer, and replies "not found in the material" when the documents do not cover a question. The knowledge base is 16 chapters of three open machine-learning textbooks ({{n_words}} words, about {{n_pages}} book pages, {{n_chunks}} chunks). We compared three retrieval methods: TF-IDF with cosine similarity (baseline), dense K-nearest-neighbour search over BGE sentence embeddings with FAISS, and K-means topic-filtered search. Settings were chosen with grid search and 5-fold cross-validation on 120 development questions and tested once on 30 held-out questions; a 2,000-question subset of SQuAD 2.0 served as an external check. {{abstract_results}} The system is delivered as a Streamlit web application.

# 1. Introduction and Background

Students of a machine learning course study material spread across slides, books and notes. When revising they usually rely on keyword search (Ctrl+F), which fails when the question is worded differently from the text: a student who asks "why does my model do well on training data but badly on new data?" will not find the page titled "Overfitting". General chatbots can explain such concepts, but they do not know the course's own material and can produce confident answers that are unsupported (hallucination).

Retrieval-Augmented Generation addresses both problems [1]. A retriever first finds the passages of the course material most similar to the question, and a large language model (LLM) then writes an answer using only those passages, so the answer can be checked against its sources. Because no model is trained, the material can be updated by adding documents.

# 2. Problem Statement and Objectives

**Problem statement.** Given a natural-language question from a student and a collection of course documents, return a correct, concise answer grounded in the documents, show the source (document, section and page) for every answer, and say "not found in the material" when the documents do not contain the answer.

**Why machine learning.** Matching a question to the right passage depends on meaning, not exact words. Sentence embeddings place paraphrases close together in a vector space, so the nearest chunks to a question are the most relevant passages. Keyword rules or a fixed FAQ cannot handle synonyms, paraphrases and the variety of student questions.

**Objectives (from the proposal).**

1. Turn at least 10 course documents (500+ pages) into at least 1,000 cleaned chunks with metadata.
2. Build an evaluation set of 150 questions (about 20 unanswerable) and use a 2,000-question SQuAD 2.0 subset as an external benchmark.
3. Compare TF-IDF, dense K-NN and K-means filtered retrieval with cross-validation, targeting Recall@5 ≥ 0.85 and MRR ≥ 0.70 on held-out questions.
4. Generate cited answers with faithfulness ≥ 85% on 50 reviewed answers, with a "not found" response.
5. Deliver a Streamlit demo that answers in under 10 seconds on average.

# 3. Literature Review and Existing Solutions

Gao et al. [1] survey RAG systems and describe the retrieve-then-generate design used here, including chunking, dense retrieval and the "lost context" and hallucination problems it is meant to reduce. Dinh et al. [2] apply LLMs to university course materials (slides and lecture transcripts) and show that adding retrieved course content improves answers over the model alone, which motivates our closed-book baseline. Dense retrievers rely on sentence-embedding models; we use BGE-small-en-v1.5 from the C-Pack family [4], a strong small English model, and compare it with all-MiniLM-L6-v2 from Sentence Transformers [10]. FAISS [5] provides exact and approximate nearest-neighbour search over such embeddings. For generation we use Qwen3 [3], an open model family with a non-thinking mode suited to short answers. RAGAs [6] defines faithfulness as the share of answer claims supported by the retrieved context, which we follow. SQuAD 2.0 [7] adds unanswerable questions to reading comprehension, which suits testing a "not found" decision. Existing tools such as general chatbots or "chat with your PDF" apps either do not cite pages, or do not report how often they retrieve the right passage; our contribution is a measured comparison of three retrievers on course material with an explicit "not found" decision.

# 4. Dataset Description and Source

| Dataset | Source | Size | Licence |
|---|---|---|---|
| Course corpus | 16 chapters of three open textbooks: scikit-learn User Guide [11], Python Data Science Handbook ch. 5 [12], Dive into Deep Learning ch. 1, 3, 4, 5, 9, 11, 12 [13] | {{n_docs}} documents, {{n_sections}} sections, {{n_words}} words (~{{n_pages}} pages), {{n_chunks}} chunks | BSD-3; CC BY-NC-ND 3.0; CC BY-SA 4.0 |
| Course QA evaluation set | Drafted from the corpus with AI assistance (`eval/`) | 150 questions: {{n_direct}} in the book's wording, {{n_para}} paraphrased, {{n_unans}} unanswerable; 120 dev / 30 test | Project-made |
| SQuAD 2.0 dev set [7] | rajpurkar.github.io/SQuAD-explorer | 2,000 of 11,873 questions | CC BY-SA 4.0 |

The chapters were chosen to match the course topics: data preprocessing and dimensionality reduction, linear and logistic models, KNN, Naive Bayes, SVM and trees, ensembles, clustering, model evaluation and cross-validation, neural networks, optimisation, RNNs and attention. The teacher's slides were not used, so that the corpus can be shared publicly under open licences; the same pipeline accepts uploaded PDF, PPTX, DOCX and TXT files in the app.

**Features.** Each section has document, section heading, page (numeric, 350 words per page for sources without printed pages), text and word count. Each chunk adds a chunk number and length. The corpus has no target label; for evaluation, the label of a question is its gold section (a retrieved chunk counts as correct when it comes from that section).

**Evaluation set.** Each question has the question text, a reference answer, its source document, section and page, a style (direct, paraphrase or unanswerable) and a type (definition {{qt_definition}}, how/why {{qt_how-why}}, comparison {{qt_comparison}}, procedure {{qt_procedure}}, unanswerable {{qt_unanswerable}}). Paraphrased questions avoid the book's key terms, so they test meaning rather than word overlap. Unanswerable questions are on related topics that the corpus does not cover. The split is stratified by style.

# 5. Methodology and Workflow

```
documents ─► text extraction ─► cleaning ─► 300-word chunks (50 overlap) + metadata
question ─► retriever ─► top-k chunks ─► similarity threshold ("not found") ─► LLM answer with citations
             ├─ TF-IDF + cosine similarity          (baseline)
             ├─ BGE-small embeddings + FAISS K-NN   (dense)
             └─ K-means topic clusters, search the nearest clusters only
```

1. **Collection.** Download the textbook sources at pinned versions (`dataset/download_books.sh`) and read them with format-specific loaders (reStructuredText, Markdown, Jupyter notebooks, PDF, PPTX, DOCX).
2. **Cleaning and chunking** (Section 6).
3. **EDA** (Section 7).
4. **Features:** TF-IDF vectors and 384-dimensional sentence embeddings (Section 8).
5. **Models:** three retrievers, tuned with 5-fold cross-validation (Section 9).
6. **Answer generation** with Qwen3-8B (4-bit, non-thinking mode) using only the retrieved passages.
7. **Evaluation** on the 30 held-out questions and the SQuAD subset (Section 10).
8. **Application:** Streamlit app (Section 12).

Heavy steps (embeddings and the LLM) ran on Google Colab with a T4 GPU, because the development laptop has no GPU and 12 GB of RAM. The results, models and charts are saved to the repository by the notebooks.

# 6. Data Preprocessing and Cleaning

* **Text extraction.** reStructuredText roles and directives (for example `:class:` links and code-block markers) were converted to plain text; notebook cells were read without their outputs; Markdown formatting was stripped.
* **Normalisation.** HTML entities decoded, tags removed, Unicode normalised (NFKC), words split by a hyphen at a line end re-joined, bullets standardised, and repeated spaces and blank lines squeezed.
* **Headers and footers.** Lines repeated on more than half the pages of a document were removed.
* **Duplicates and empties.** Sections with no text were dropped and exact duplicates were checked with a normalised form of the text ({{n_dupes}} duplicate sections remained).
* **Chunking.** Sections were split into chunks of at most 300 words with a 50-word overlap, keeping the document, section, page and section key with every chunk. Sizes of 200 and 500 words were also built for tuning.

{{fig:01_words_per_document|Words per document}}

# 7. Exploratory Data Analysis

**Corpus size and balance.** The corpus has {{n_docs}} documents and {{n_sections}} sections. The documents are unbalanced: the largest, Python Data Science Handbook ch. 5 (27,824 words), is four times the smallest (6,846 words), so topics such as optimisation and the general ML workflow are covered in more depth than feature selection or ensembles.

**Lengths.** Sections average {{sec_mean}} words (median {{sec_median}}, max {{sec_max}}); chunks average {{chunk_mean}} words. Most sections fit in one 300-word chunk, which is why 300 words was the starting chunk size, and long sections are split with overlap so a sentence near a boundary is in both chunks.

**Extraction noise.** 38.5% of sections contain LaTeX math, 6.2% contain code output and 5.7% are very short (under 40 words). Math was kept as text because it carries terms (for example loss names) that help retrieval; the scope excludes reasoning over equations.

{{fig:02_lengths|Section and chunk length distributions}}

{{fig:03_length_by_document|Section length by document}}

{{fig:04_top_terms|Most frequent terms in the corpus}}

{{fig:05_topic_coverage|Coverage of course topics}}

{{fig:06_eval_set|Evaluation set by style and split}}

# 8. Feature Engineering

* **TF-IDF.** Unigrams and bigrams with English stop words removed and sublinear term frequency; queries and chunks are compared by cosine similarity.
* **Sentence embeddings.** BGE-small-en-v1.5 (384 dimensions) with its recommended query instruction prefix, and all-MiniLM-L6-v2 as a lighter alternative. Embeddings are L2-normalised so the inner product equals cosine similarity.
* **Chunk size** (200, 300, 500 words) and the **embedding model** are treated as feature-engineering choices and selected by cross-validation.

# 9. Model Development and Tuning

* **Method 1, TF-IDF + cosine (baseline):** rank all chunks by cosine similarity to the TF-IDF vector of the question.
* **Method 2, dense K-NN:** exact inner-product search in a FAISS `IndexFlatIP` over the normalised embeddings, returning the k nearest chunks.
* **Method 3, K-means filtered:** K-means groups the chunk embeddings into topic clusters; a question is compared with the cluster centroids and only the chunks in the `n_probe` nearest clusters are searched. The number of clusters was scanned using inertia (elbow) and silhouette score.
* **"Not found" decision:** if the best retrieved chunk's similarity is below a threshold, the system answers "not found in the material" without calling the LLM; the LLM can also return "not found" if the passages do not contain the answer.

**Tuning protocol.** Grid search over chunk size, embedding model, number of clusters and probes, then top-k (3, 5, 8) and the threshold. Model selection used stratified 5-fold cross-validation on the 120 development questions: in each fold the best setting on four folds was scored on the fifth, which estimates how well the selection itself generalises. The 30 test questions were used once, after all choices were fixed.

{{selected_config}}

{{fig:10_kmeans_elbow_silhouette|Choosing the number of K-means clusters: inertia and silhouette}}

{{table:kmeans_k_scan}}

{{table:grid_search_dev}}

{{table:cv_folds}}

{{fig:11_recall_at_k|Recall at different top-k on the development questions}}

# 10. Evaluation, Results and Discussion

**Metrics.** Retrieval: Recall@1, @3 and @5 (share of answerable questions whose gold section is in the top k) and Mean Reciprocal Rank (MRR). "Not found": precision, recall and F1 for detecting unanswerable questions, and a confusion matrix; F1 is used instead of accuracy because only 13% of questions are unanswerable. Answers: ROUGE-L and BERTScore against the reference answers, and faithfulness (share of answers whose claims are all supported by the retrieved passages) and correctness (1 to 5) scored for 50 answers by an LLM judge following the RAGAs definition [6]. Speed: response time in seconds.

## 10.1 Retrieval on the held-out test questions

{{table:test_retrieval}}

{{fig:13_test_retrieval|Test retrieval by method and question style}}

{{summary_retrieval}}

## 10.2 "Not found" decisions

{{table:test_not_found}}

{{fig:12_not_found_threshold|Top similarity scores of answerable and unanswerable questions, with the chosen threshold}}

{{fig:14_not_found_confusion|Confusion matrix of the threshold decision on the test set}}

{{table:test_not_found_final}}

{{fig:15_not_found_final|Final "not found" decisions (threshold and model together)}}

## 10.3 Answer quality and the closed-book baseline

{{table:test_answer_quality}}

{{table:faithfulness_summary}}

{{table:response_time}}

{{summary_answers}}

## 10.4 External check on SQuAD 2.0

{{table:squad_external_check}}

{{summary_squad}}

## 10.5 Results against the proposal targets

{{targets}}

## 10.6 Error analysis

{{error_analysis}}

**Why retrieval misses happen.** Dense K-NN missed the labelled section in its top 5 for 6 of the 26 answerable test questions: 4 of the 11 paraphrased ones and 2 of the 15 in the book's wording. Three likely causes stand out.

* **Everyday wording.** Paraphrased questions avoid the book's key terms, so the embedding matches the general topic (clustering, boosting) rather than the exact section.
* **One labelled section per question.** The three textbooks overlap. For "What is gradient descent?" (Q095) the label is an introductory section of Dive into Deep Learning ch. 1, but the system returned the full Gradient Descent section of ch. 12; for multinomial naive Bayes (Q045) it returned the section of that name from the other book. Both count as misses although the judge scored both answers 5 out of 5, so Recall@5 understates how often the passages were useful.
* **Long chunks.** A 500-word chunk covers several ideas, so one specific sentence probably has only a small effect on the chunk's embedding.

Four of the six misses still gave answers the judge scored as faithful, with correctness 4 or 5. The other two are the worked examples below.

**Worked example 1: a wrong refusal (Q053).** The question was "How can I force a boosting model to always predict a higher loan approval chance for a higher credit score?" The answer is in the section Monotonic Constraints (scikit-learn guide, Ensemble Methods, p. 5), which uses the same credit score example. Dense search instead returned passages such as learning curves, model selection and the general usage of ensembles. The best similarity, 0.678, was just under the 0.686 threshold, so the system replied "not found". Lowering the threshold alone would not fix this, because the right passage was not in the top 5. TF-IDF ranks the correct section first for this question, because rare words such as "credit" and "loan" appear in both. This supports combining both methods in a hybrid search.

**Worked example 2: a wrong answer (Q052).** The question was "Which clustering method can find clusters of any shape by looking at dense regions, unlike k-means?" The correct answer is DBSCAN (scikit-learn guide, Clustering, p. 12). Because the question names k-means, all five retrieved passages came from the Python Data Science Handbook's clustering chapters, mostly on k-means. The similarity was high (0.784), so the threshold passed, and the model answered "Gaussian mixture models", citing a passage that does not say this. The threshold measures whether a passage is on the same topic, not whether it contains the answer, and here the model did not use its own "not found" option. TF-IDF ranks the correct section only 20th, so hybrid search alone may not fix this case; a re-ranker over a longer candidate list is the better option.

**Unsupported claims.** Q052 is one of the three answers the judge marked as unfaithful. In Q030 (why deep learning progressed quickly) the model added a general statement, that deep networks "outperformed traditional statistical methods", which the passages do not state in that form. The third, Q116 (comparing CNNs, RNNs and self-attention), looks like a judge error: the complexity and path-length figures in the answer match the cited passages. The 94% faithfulness score therefore contains some judge noise, which is another reason to add a human check.

# 11. Application Development

The Streamlit app (`app.py`) loads the saved chunks, embeddings, TF-IDF vectorizer and K-means model once and caches them. A student types a question in a chat box and receives a short answer with numbered citations; each answer lists its sources (document, section and page) and has an expandable view of the retrieved passages with their similarity scores. A Settings menu at the top switches the retrieval method (TF-IDF, dense K-NN or K-means filtered) and top-k, which is used to demonstrate the comparison. Students can also attach their own PDF, PPTX, DOCX or TXT files with the ＋ button in the chat box; the files are cleaned, chunked and indexed in memory for that chat, and a bar above the chat box shows which files are being searched. Live answers come from a hosted open model through Groq's free API, because the free hosting has no GPU; if no API key is set, the app shows the retrieved passages only.

In the app the "not found" decision has two stages. Testing showed that short or misspelled questions such as "what is k mean" scored below the tuned threshold even though the material covers the topic, because the threshold was tuned on full-sentence questions. The app therefore uses a lower similarity floor (0.5 for dense and K-means search, 0.02 for TF-IDF): below it, unless the question shares rarer words with a passage (TF-IDF similarity of at least 0.1, which catches terms such as "elbow method" that the embeddings miss), the app replies "not found" at once; otherwise the language model answers or replies "not found" when the passages do not contain the answer. The evaluation in Section 10 uses the tuned thresholds. The chat also accepts follow-up questions: when a message refers back to the conversation (for example "explain that more simply"), the language model first rewrites it into a standalone question using the last two turns, and that question is used for search and shown under the answer.

**Accounts and saved chats.** Students first sign in, or create an account with an email and password, before they can ask questions or upload files. Their questions and answers are saved in a cloud PostgreSQL database (Supabase) and listed in the sidebar, so a past conversation can be opened again on any computer. Each saved row holds the question, the answer, its sources, a conversation id and a timestamp (`report/supabase_schema.sql`). Row-level security in the database means a signed-in user can only read, add and delete their own rows. When the app runs without the database settings (for example on a laptop without the secrets), the sign-in step is skipped and nothing is stored. The interface uses a plain near-black theme with neutral greys: the student's questions appear on the right, answers as plain text with a one-line source tag for each cited passage, and a welcome screen offers example questions. The sidebar holds only a New chat button and the saved chats; the Chat, Topics and Library pages are switched from a bar at the top, and only the open page is drawn. To keep the app quick, the models and the topic map are loaded once and cached, each answer is added to the page in place instead of redrawing the whole page, and the list of saved chats is fetched again only when a new chat starts.

{{fig:app_login|Sign-in screen}}

{{fig:app_home|Welcome screen with example questions and saved chats}}

{{fig:app_ask|A cited answer with its source cards}}

{{fig:app_upload|An answer from notes attached with the ＋ button}}

{{fig:app_settings|The Settings menu: retrieval method and top-k}}

Deployed application: {{app_url}}

Source code: https://github.com/AhsanARAB/RAG-Study-Assistant

# 12. Ethical Considerations

Only open-licensed textbooks and public benchmark data are used, and passages are shown with attribution to their source. The only personal data stored is each student's email address and their own chats, and the database lets each user see only their own rows. The model can still make mistakes, so every answer shows its sources so the student can check them, and the "not found" reply avoids guessing when the material does not cover a question. The tool is a revision aid and its instructions tell the model not to write solutions to graded assignments.

# 13. Conclusion, Limitations and Future Work

{{conclusion}}

**Limitations.** English only; equations, figures and tables are handled as plain text; the evaluation set is small (30 test questions), so test scores have wide uncertainty; answers were judged by an LLM rather than by people; the live app depends on a free hosted API with rate limits.

**Future work.** Combine TF-IDF and dense scores (hybrid search) and add a cross-encoder re-ranker; support Urdu and Roman Urdu questions; OCR for scanned slides; a larger evaluation set written by students; and a human check of a sample of the judged answers.

# 14. Group Contributions

| Member | Contribution |
|---|---|
| Muhammad Husnain Bin Saeed (leader) | Coordination and repository; document collection, extraction, cleaning, chunking and EDA; Streamlit integration and demonstration; report sections 4, 6, 7 and final editing |
| Abdul Wasay Rais | TF-IDF baseline, sentence embeddings and FAISS index; K-means filtered retrieval; tuning and retrieval evaluation; report sections 8, 9, 10 and charts |
| Muhammad Ahsan | Evaluation set, prompt design and answer generation; faithfulness and "not found" evaluation; user interface testing and slides; report sections 3, 12, 13 |

# References

[1] Y. Gao et al., "Retrieval-augmented generation for large language models: A survey," arXiv:2312.10997, 2023.

[2] T. A. Dinh, P. N. Schumacher, and J. Niehues, "From slides to chatbots: Enhancing large language models with university course materials," arXiv:2510.22272, 2025.

[3] A. Yang et al., "Qwen3 technical report," arXiv:2505.09388, 2025.

[4] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie, "C-Pack: Packed resources for general Chinese embeddings," in Proc. 47th Int. ACM SIGIR Conf., 2024, doi: 10.1145/3626772.3657878.

[5] M. Douze et al., "The Faiss library," arXiv:2401.08281, 2024.

[6] S. Es, J. James, L. Espinosa-Anke, and S. Schockaert, "RAGAs: Automated evaluation of retrieval augmented generation," in Proc. EACL System Demonstrations, 2024.

[7] P. Rajpurkar, R. Jia, and P. Liang, "Know what you don't know: Unanswerable questions for SQuAD," in Proc. ACL, 2018, pp. 784–789.

[8] A. Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly Media, 2025.

[9] Streamlit Documentation. https://docs.streamlit.io

[10] SBERT.net: Sentence Transformers Documentation. https://www.sbert.net

[11] scikit-learn developers, *scikit-learn User Guide*. https://scikit-learn.org/stable/user_guide.html

[12] J. VanderPlas, *Python Data Science Handbook*. O'Reilly Media, 2016. https://github.com/jakevdp/PythonDataScienceHandbook

[13] A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into Deep Learning*. Cambridge University Press, 2023. https://d2l.ai

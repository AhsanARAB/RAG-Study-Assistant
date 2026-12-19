"""Evaluation helpers shared by both projects.

Retrieval : Recall@k and Mean Reciprocal Rank (MRR)
"Not found": precision / recall / F1, where the positive class is
             "this question cannot be answered from the material"
Answers   : ROUGE-L and BERTScore against the reference answer
Tuning    : grid search with stratified K-fold cross-validation
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
def _hit_ranks(results, gold, chunk_keys):
    """Rank (1-based) of the first retrieved chunk whose key is in the gold set, else None."""
    ranks = []
    for res, g in zip(results, gold):
        g = g if isinstance(g, (set, frozenset, list, tuple)) else {g}
        g = set(g)
        rank = None
        for pos, (idx, _score) in enumerate(res, start=1):
            if chunk_keys[idx] in g:
                rank = pos
                break
        ranks.append(rank)
    return ranks


def retrieval_metrics(results, gold, chunk_keys, ks=(1, 3, 5)) -> dict:
    """results: list (one per question) of [(chunk_index, score), ...] ranked lists.
    gold: the correct key (or set of keys) per question.
    chunk_keys: array mapping chunk_index -> key (e.g. answer id or "doc|page")."""
    ranks = _hit_ranks(results, gold, chunk_keys)
    out = {f"recall@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in ks}
    out["mrr"] = float(np.mean([1.0 / r if r else 0.0 for r in ranks]))
    out["n"] = len(ranks)
    return out


def per_question_ranks(results, gold, chunk_keys):
    return _hit_ranks(results, gold, chunk_keys)


# --------------------------------------------------------------------------
# "Not found" decisions
# --------------------------------------------------------------------------
def not_found_metrics(top_scores, is_unanswerable, threshold: float) -> dict:
    """Predict "not found" when the best retrieval score is below `threshold`."""
    y_true = np.asarray(is_unanswerable, dtype=bool)
    y_pred = np.asarray(top_scores) < threshold
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[False, True])
    return {"threshold": float(threshold), "precision": float(p), "recall": float(r), "f1": float(f),
            "accuracy": float((y_true == y_pred).mean()), "confusion_matrix": cm.tolist()}


def best_threshold(top_scores, is_unanswerable, grid=None) -> dict:
    """Threshold with the highest "not found" F1 (ties -> lower threshold)."""
    scores = np.asarray(top_scores)
    if grid is None:
        grid = np.unique(np.round(np.quantile(scores, np.linspace(0.01, 0.99, 99)), 4))
    best = None
    for t in grid:
        m = not_found_metrics(scores, is_unanswerable, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


# --------------------------------------------------------------------------
# Answer quality
# --------------------------------------------------------------------------
def rouge_l(predictions, references) -> list[float]:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return [sc.score(ref or "", pred or "")["rougeL"].fmeasure for pred, ref in zip(predictions, references)]


def bert_score_f1(predictions, references, model_name: str = "roberta-large", layer: int = 17,
                  batch_size: int = 16) -> list[float]:
    """BERTScore F1 (Zhang et al., 2020): greedy cosine matching of contextual token
    embeddings from layer 17 of roberta-large (the library's default for English),
    without idf weighting or baseline rescaling. Implemented directly with
    transformers because the bert-score package breaks on transformers 5."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    def embed(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tok([t or "" for t in texts[i:i + batch_size]], padding=True, truncation=True,
                      max_length=510, return_tensors="pt", return_special_tokens_mask=True)
            special = enc.pop("special_tokens_mask").bool()
            enc = enc.to(device)
            with torch.no_grad():
                h = model(**enc, output_hidden_states=True).hidden_states[layer]
            h = torch.nn.functional.normalize(h, dim=-1).cpu()
            keep = enc["attention_mask"].cpu().bool() & ~special
            out += [h[j][keep[j]] for j in range(h.shape[0])]
        return out

    P_, R_ = embed(list(predictions)), embed(list(references))
    scores = []
    for p, r in zip(P_, R_):
        if len(p) == 0 or len(r) == 0:
            scores.append(0.0)
            continue
        sim = p @ r.T
        prec, rec = sim.max(dim=1).values.mean().item(), sim.max(dim=0).values.mean().item()
        scores.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return scores


# --------------------------------------------------------------------------
# Grid search with cross-validation
# --------------------------------------------------------------------------
def expand_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def cv_grid_search(questions: pd.DataFrame, settings: list[dict],
                   score_fn: Callable[[dict, pd.DataFrame], dict], objective: str,
                   stratify_col: str, n_splits: int = 5, random_state: int = 42):
    """Cross-validated choice of settings.

    Nothing is trained on the questions, so each fold works like this: every
    setting is scored on the 4 training folds, the best one (by `objective`)
    is chosen, and that choice is scored on the held-out fold. This shows how
    well the *selection procedure* generalises, and the test set stays unused.

    Returns (grid_table, fold_table): the mean score of every setting over the
    whole development set, and the per-fold choice and held-out score.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cache = {}

    def run(i, part_idx, part):
        key = (i, tuple(part_idx))
        if key not in cache:
            cache[key] = score_fn(settings[i], part)
        return cache[key]

    folds = []
    y = questions[stratify_col].values
    for f, (tr, te) in enumerate(skf.split(questions, y), start=1):
        train, held = questions.iloc[tr], questions.iloc[te]
        scored = [(run(i, tr, train)[objective], i) for i in range(len(settings))]
        best_score, best_i = max(scored)
        held_score = run(best_i, te, held)
        folds.append({"fold": f, **{f"chosen_{k}": v for k, v in settings[best_i].items()},
                      f"train_{objective}": best_score,
                      **{f"heldout_{k}": v for k, v in held_score.items() if isinstance(v, (int, float))}})
    grid_rows = [{**s, **{k: v for k, v in score_fn(s, questions).items() if isinstance(v, (int, float))}}
                 for s in settings]
    return pd.DataFrame(grid_rows).sort_values(objective, ascending=False), pd.DataFrame(folds)


# --------------------------------------------------------------------------
# Automatic faithfulness / correctness judge (LLM-as-a-judge, RAGAs-style)
# --------------------------------------------------------------------------
JUDGE_SYSTEM = (
    "You are a strict grader of answers produced by a question-answering system. "
    "Return only JSON with two keys: \"faithful\" (1 if EVERY claim in the answer is supported by the "
    "passages, else 0) and \"correctness\" (integer 1-5: how well the answer matches the reference answer; "
    "5 = fully correct, 1 = wrong or unrelated)."
)


def judge_answer(llm, question: str, passages: str, answer: str, reference: str) -> dict:
    import json as _json
    import re as _re
    user = (f"Question:\n{question}\n\nPassages:\n{passages[:6000]}\n\nAnswer to grade:\n{answer}\n\n"
            f"Reference answer:\n{reference}\n\nJSON:")
    raw = llm.generate(JUDGE_SYSTEM, user, max_tokens=60, temperature=0.0)
    m = _re.search(r"\{.*?\}", raw or "", _re.DOTALL)
    try:
        d = _json.loads(m.group(0))
        return {"faithful": int(d["faithful"]), "correctness": int(d["correctness"]), "judge_raw": raw}
    except Exception:
        return {"faithful": None, "correctness": None, "judge_raw": raw}

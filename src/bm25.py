# -*- coding: utf-8 -*-
"""
Sparse retrieval (BM25) over folded canonical text.

What this provides
------------------
- Consistent tokenization for items & queries (expects text already folded).
- BM25Okapi index built on items' folded text:
    preferred: 'canonical_weighted_folded' (from Step 4)
    fallback : 'canonical_sparse_folded'    (from Step 3)
- Top-K retrieval for each query's folded text:
    preferred: 'query_folded_expanded' (from Step 3)
    fallback : 'query_folded'
- Compact persistence (pickle) for reuse.

Outputs
-------
A DataFrame with (per query) top-K candidates:
    ['q_idx','query','rank','bm25_score','item_index',
     'itemId','name','category_name','taxonomy_path', 'merchantId'(optional)]
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


# ============================================================================
# Config
# ============================================================================

@dataclass
class BM25Config:
    """Configuration for BM25 tokenization and scoring.

    Attributes:
        pt_stopwords (set): Minimal set of Portuguese stopwords to drop at tokenization.
        k1 (float): BM25 `k1` hyperparameter (term frequency scaling).
        b (float): BM25 `b` hyperparameter (document length normalization).
        min_token_len (int): Minimum token length to keep (post-folding).
    """
    pt_stopwords: set = field(default_factory=lambda: {
        "a","as","o","os","um","uma","uns","umas",
        "de","do","da","dos","das","para","pra","por","com","sem","em",
        "no","na","nos","nas","ao","à","aos","às",
        "e","ou","mas","que","se","sua","seu","suas","seus",
        "meu","minha","meus","minhas",
        "este","esta","estes","estas","isso","isto","aquele","aquela","aqueles","aquelas",
        "há","tem","têm","já","ser","estar"
    })
    k1: float = 1.5
    b: float = 0.75
    min_token_len: int = 1


CONFIG = BM25Config()


# ============================================================================
# Utilities
# ============================================================================

def choose_text_col(df: pd.DataFrame, col_type: str = "item") -> str:
    """Select the best available folded text column.

    For items, prefers ``'canonical_weighted_folded'`` (Step 4), otherwise
    ``'canonical_sparse_folded'`` (Step 3). For queries, prefers
    ``'query_folded_expanded'`` (Step 3), otherwise ``'query_folded'``.

    Args:
        df (pd.DataFrame): DataFrame containing the candidate columns.
        col_type (str): Either ``"item"`` or ``"query"`` to indicate which set
            of columns to look for. Defaults to ``"item"``.

    Returns:
        str: The name of the selected column.

    Raises:
        ValueError: If no appropriate folded text column is found for the given
            ``col_type``.
    """
    if col_type == "item":
        for col in ("canonical_weighted_folded", "canonical_sparse_folded"):
            if col in df.columns:
                return col
        raise ValueError(
            "No folded item text column found (need 'canonical_weighted_folded' or 'canonical_sparse_folded')."
        )
    # query
    for col in ("query_folded_expanded", "query_folded"):
        if col in df.columns:
            return col
    raise ValueError("No folded query column found (need 'query_folded_expanded' or 'query_folded').")


def tokenize(text: str, stopwords: Optional[set] = None, min_token_len: int = 1) -> List[str]:
    """Tokenize a folded string into whitespace-separated tokens.

    This function assumes the input string is already *folded* (lowercased,
    accents removed, punctuation normalized). It applies a simple whitespace
    split, optional stopword filtering, and minimum-length filtering.

    Args:
        text (str): Folded input text to tokenize.
        stopwords (Optional[set]): Set of tokens to remove (e.g., stopwords).
            If ``None``, no stopword filtering is applied. Defaults to ``None``.
        min_token_len (int): Minimum token length to keep. Defaults to ``1``.

    Returns:
        List[str]: List of tokens after filtering.
    """
    x = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    toks = x.split()
    if stopwords:
        toks = [t for t in toks if t not in stopwords]
    if min_token_len > 1:
        toks = [t for t in toks if len(t) >= min_token_len]
    return toks


def get_top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the top-``k`` scores in descending order.

    Uses ``argpartition`` for efficiency when ``k < n`` and falls back to a
    full sort when ``k >= n``.

    Args:
        scores (np.ndarray): Array of scores (higher is better).
        k (int): Number of top indices to return.

    Returns:
        np.ndarray: Array of indices for the top-``k`` elements sorted by
        descending score.
    """
    n = scores.size
    if k >= n:
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])]


# ============================================================================
# Build / Persist BM25
# ============================================================================

def build_bm25_index(
    items: pd.DataFrame,
    text_col: Optional[str] = None,
    stopwords: Optional[set] = None,
    min_token_len: Optional[int] = None,
    k1: Optional[float] = None,
    b: Optional[float] = None,
) -> Tuple[BM25Okapi, List[List[str]], str]:
    """Build a BM25 index for items' folded text.

    Args:
        items (pd.DataFrame): Items DataFrame containing a folded text column
            (see :func:`choose_text_col` for expected names).
        text_col (Optional[str]): Explicit items text column to use. If ``None``,
            the function will auto-select via :func:`choose_text_col`. Defaults to ``None``.
        stopwords (Optional[set]): Stopwords set to use during tokenization.
            Defaults to ``CONFIG.pt_stopwords`` if ``None``.
        min_token_len (Optional[int]): Minimum token length to keep.
            Defaults to ``CONFIG.min_token_len`` if ``None``.
        k1 (Optional[float]): BM25 ``k1`` hyperparameter.
            Defaults to ``CONFIG.k1`` if ``None``.
        b (Optional[float]): BM25 ``b`` hyperparameter.
            Defaults to ``CONFIG.b`` if ``None``.

    Returns:
        Tuple[BM25Okapi, List[List[str]], str]:
            - The fitted :class:`BM25Okapi` index.
            - The tokenized corpus (list of token lists).
            - The name of the text column used.

    Raises:
        ValueError: If an appropriate text column cannot be determined.
    """
    text_col = text_col or choose_text_col(items, "item")
    stopwords = CONFIG.pt_stopwords if stopwords is None else stopwords
    min_token_len = CONFIG.min_token_len if min_token_len is None else min_token_len
    k1 = CONFIG.k1 if k1 is None else k1
    b = CONFIG.b if b is None else b

    corpus_tokens = [
        tokenize(txt, stopwords=stopwords, min_token_len=min_token_len) for txt in items[text_col]
    ]
    bm25 = BM25Okapi(corpus_tokens, k1=k1, b=b)
    return bm25, corpus_tokens, text_col


def save_bm25(path: str, bm25: BM25Okapi, corpus_tokens: List[List[str]], meta: Optional[Dict] = None) -> None:
    """Persist a BM25 index to disk using pickle.

    Args:
        path (str): Output path for the pickle file.
        bm25 (BM25Okapi): The fitted BM25 index.
        corpus_tokens (List[List[str]]): Tokenized corpus used to build the index.
        meta (Optional[Dict]): Optional metadata to store alongside the index
            (e.g., text column name, parameters). Defaults to ``None``.

    Returns:
        None
    """
    pickle.dump({"bm25": bm25, "corpus_tokens": corpus_tokens, "meta": meta or {}}, open(path, "wb"))


def load_bm25(path: str) -> Tuple[BM25Okapi, List[List[str]], Dict]:
    """Load a persisted BM25 index from disk.

    Args:
        path (str): Path to a pickle file created by :func:`save_bm25`.

    Returns:
        Tuple[BM25Okapi, List[List[str]], Dict]:
            - The loaded :class:`BM25Okapi` index.
            - The tokenized corpus used during index construction.
            - Stored metadata dictionary (may be empty).
    """
    obj = pickle.load(open(path, "rb"))
    return obj["bm25"], obj["corpus_tokens"], obj.get("meta", {})


# ============================================================================
# Search
# ============================================================================

def search_bm25(
    bm25: BM25Okapi,
    items: pd.DataFrame,
    queries: pd.DataFrame,
    corpus_tokens: List[List[str]],
    top_k: int = 200,
    query_col: Optional[str] = None,
    stopwords: Optional[set] = None,
    min_token_len: Optional[int] = None,
    extra_item_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Score each query against items with BM25 and return Top-K rows per query.

    This function tokenizes each (folded) query, obtains BM25 scores against the
    item corpus, and returns the Top-K candidates with basic metadata attached.

    Args:
        bm25 (BM25Okapi): Fitted BM25 index from :func:`build_bm25_index`.
        items (pd.DataFrame): Items DataFrame used to build the index. Should
            include basic metadata columns such as ``itemId``, ``name``,
            ``category_name``, and ``taxonomy_path``.
        queries (pd.DataFrame): Queries DataFrame containing folded query text
            columns from Step 3 (e.g., ``query_folded_expanded`` or ``query_folded``).
        corpus_tokens (List[List[str]]): Tokenized item corpus returned by
            :func:`build_bm25_index`. Only its length is used here.
        top_k (int): Number of candidates per query to return. Defaults to ``200``.
        query_col (Optional[str]): Explicit query text column to use. If ``None``,
            it is auto-selected via :func:`choose_text_col`. Defaults to ``None``.
        stopwords (Optional[set]): Stopwords set for query tokenization. Defaults
            to ``CONFIG.pt_stopwords`` if ``None``.
        min_token_len (Optional[int]): Minimum query token length to keep.
            Defaults to ``CONFIG.min_token_len`` if ``None``.
        extra_item_cols (Optional[List[str]]): Additional item columns to include
            in the output (if present in ``items``). Defaults to ``None``.

    Returns:
        pd.DataFrame: Results sorted by ``['q_idx', 'rank']`` with columns:
            ``q_idx``, ``query``, ``rank``, ``bm25_score``, ``item_index``,
            and selected item metadata (e.g., ``itemId``, ``name``,
            ``category_name``, ``taxonomy_path``, optionally ``merchantId``).

    Raises:
        ValueError: If a suitable query text column cannot be determined.
        KeyError: If expected columns are missing from ``items`` or ``queries``.
    """
    stopwords = CONFIG.pt_stopwords if stopwords is None else stopwords
    min_token_len = CONFIG.min_token_len if min_token_len is None else min_token_len
    query_col = query_col or choose_text_col(queries, "query")

    # default item fields to carry through
    base_cols = ["itemId", "name", "category_name", "taxonomy_path"]
    if "merchantId" in items.columns:
        base_cols.append("merchantId")
    if extra_item_cols:
        for c in extra_item_cols:
            if c not in base_cols and c in items.columns:
                base_cols.append(c)

    results: List[dict] = []
    n_docs = len(corpus_tokens)

    for q_idx, qtext in enumerate(queries[query_col]):
        q_tokens = tokenize(qtext, stopwords=stopwords, min_token_len=min_token_len)
        scores = np.asarray(
            bm25.get_scores(q_tokens) if q_tokens else np.zeros(n_docs, dtype=float),
            dtype=float,
        )

        for rank, doc_pos in enumerate(get_top_indices(scores, top_k), start=1):
            row = items.iloc[doc_pos]
            payload = {c: row.get(c) for c in base_cols}
            results.append(
                {
                    "q_idx": q_idx,
                    "query": queries.iloc[q_idx].get("search_term_pt", qtext),
                    "rank": rank,
                    "bm25_score": float(scores[doc_pos]),
                    "item_index": int(items.index[doc_pos]),
                    **payload,
                }
            )

    return pd.DataFrame(results).sort_values(["q_idx", "rank"]).reset_index(drop=True)


# ============================================================================
# __all__
# ============================================================================

__all__ = [
    "CONFIG",
    "tokenize",
    "choose_text_col",
    "build_bm25_index",
    "save_bm25",
    "load_bm25",
    "search_bm25",
]
# -*- coding: utf-8 -*-
"""=
Dense embeddings (OpenAI) + cosine Top-K retrieval.

Overview:
    - Embed items with ``canonical_dense_pt`` (PT text from Step 3).
    - Embed queries with ``query_pt`` (PT text from Step 3).
    - L2-normalize all vectors.
    - Compute cosine similarity (dot of normalized vectors) and return Top-K
      candidates per query.

Inputs (recommended):
    - ``output/items_step4.parquet``  (from Step 4; Step 3 is sufficient for ``canonical_dense_pt``)
    - ``output/queries_norm.parquet`` (from Step 3)

Outputs (examples):
    - ``output/item_embeddings.parquet``
    - ``output/query_embeddings.parquet``
    - ``output/dense_candidates_top200.parquet``

Notes:
    - Supported models: ``text-embedding-3-large`` (best quality) or
      ``text-embedding-3-small`` (cheaper).
    - Uses the modern OpenAI Python SDK (``openai>=1.0``).
    - Credentials via environment variables:
        * ``OPENAI_API_KEY`` (required)
        * ``OPENAI_BASE_URL`` (required)
    - Batching with exponential backoff to respect rate limits.
    - Parquet stores vectors as Python lists for portability (``object`` dtype).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from openai import OpenAI
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# Config
# ============================================================================

@dataclass
class DenseConfig:
    """Configuration for dense embeddings and retrieval.

    Attributes:
        model: OpenAI embedding model name. Examples:
            ``"text-embedding-3-large"`` (best) or ``"text-embedding-3-small"``.
        batch_size: Number of texts per embedding request.
        top_k: Number of candidates to return per query.
        max_retries: Maximum number of retry attempts on transient errors.
        retry_base_delay: Base delay (in seconds) for exponential backoff.
        use_argpartition: If True, use ``np.argpartition`` for faster Top-K;
            if False, always sort fully (simpler, slower).
    """
    model: str = "text-embedding-3-large"
    batch_size: int = 128
    top_k: int = 200
    max_retries: int = 5
    retry_base_delay: float = 1.0
    use_argpartition: bool = True


CONFIG = DenseConfig()


# ============================================================================
# Math helpers
# ============================================================================

def l2_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 2D array row-wise.

    Args:
        mat: Array of shape ``(n, d)``.
        eps: Small constant to avoid division by zero.

    Returns:
        A normalized array of the same shape where each row has L2 norm ≈ 1.
    """
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return mat / norms


def cosine_topk(
    query_vecs: np.ndarray,
    item_vecs: np.ndarray,
    k: int,
    use_argpartition: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return Top-K cosine similarities and indices for each query.

    Both inputs must be L2-normalized. Cosine similarity reduces to the dot
    product between normalized vectors.

    Args:
        query_vecs: Array of shape ``(n_queries, d)`` (L2-normalized).
        item_vecs: Array of shape ``(n_items, d)`` (L2-normalized).
        k: Number of neighbors per query to return.
        use_argpartition: If True, use partial selection via ``np.argpartition``
            then sort the selected slice. If False, use a full sort.

    Returns:
        Tuple ``(idxs, sims)``:
            - ``idxs``: ``(n_queries, k)`` int indices pointing into ``item_vecs``.
            - ``sims``: ``(n_queries, k)`` float cosine similarity scores.
    """
    sims_full = query_vecs @ item_vecs.T
    n_docs = sims_full.shape[1]
    k = min(k, n_docs)

    if not use_argpartition or k == n_docs:
        idxs = np.argsort(-sims_full, axis=1)[:, :k]
    else:
        part = np.argpartition(-sims_full, kth=k - 1, axis=1)[:, :k]
        ordered = np.take_along_axis(sims_full, part, axis=1).argsort(axis=1)[:, ::-1]
        idxs = np.take_along_axis(part, ordered, axis=1)

    sims = np.take_along_axis(sims_full, idxs, axis=1)
    return idxs, sims


# ============================================================================
# OpenAI embedding (modern SDK; env-driven credentials)
# ============================================================================

def embed_texts_openai(
    texts: List[str],
    model: str = CONFIG.model,
    batch_size: int = CONFIG.batch_size,
    max_retries: int = CONFIG.max_retries,
    retry_base_delay: float = CONFIG.retry_base_delay,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> np.ndarray:
    """Embed a list of strings using the modern OpenAI SDK.

    This function reads credentials from the environment if not explicitly
    provided. It batches requests and retries on transient failures with
    exponential backoff.

    Args:
        texts: List of raw strings to embed.
        model: Embedding model name. Defaults to ``CONFIG.model``.
        batch_size: Batch size for embedding requests. Defaults to ``CONFIG.batch_size``.
        max_retries: Max number of retry attempts per batch. Defaults to ``CONFIG.max_retries``.
        retry_base_delay: Base delay (seconds) for exponential backoff.
            Effective delay per attempt is ``retry_base_delay * 2**(attempt-1)``.
        api_key: Optional explicit API key. If ``None``, uses ``OPENAI_API_KEY`` env var.
        base_url: Optional alternate base URL. If ``None``, uses ``OPENAI_BASE_URL`` env var.

    Returns:
        ``np.ndarray`` of shape ``(len(texts), dim)`` with dtype ``float32``.

    Raises:
        RuntimeError: If no API key is available.
        Exception: Any unrecoverable error from the OpenAI client after retries.
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Set it in your environment.")
    base_url = base_url or os.getenv("OPENAI_BASE_URL")

    client_kwargs: Dict[str, str] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    texts = [("" if t is None else str(t)) for t in texts]
    vecs: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        attempt = 0
        while True:
            try:
                resp = client.embeddings.create(model=model, input=batch)
                vecs.extend([d.embedding for d in resp.data])
                break
            except Exception:
                attempt += 1
                if attempt > max_retries:
                    raise
                time.sleep(retry_base_delay * (2 ** (attempt - 1)))

    return np.asarray(vecs, dtype=np.float32)


# ============================================================================
# Unified embedding builder (items or queries)
# ============================================================================

def build_embeddings(
    df: pd.DataFrame,
    embedding_type: str = "item",
    text_col: Optional[str] = None,
    model: str = CONFIG.model,
    batch_size: int = CONFIG.batch_size,
    max_retries: int = CONFIG.max_retries,
) -> pd.DataFrame:
    """Build embeddings for items or queries.

    Behavior differs by ``embedding_type``:

    * ``"item"``:
        - Uses ``text_col`` or defaults to ``"canonical_dense_pt"``.
        - Returns a DataFrame with columns:
          ``["item_index", "embedding", "itemId?", "name?", "category_name?",
             "taxonomy_path?", "merchantId?"]`` (meta columns included if present).

    * ``"query"``:
        - Uses ``text_col`` or defaults to ``"query_pt"``.
        - Preserves existing ``q_idx`` if present, otherwise creates ``0..n-1``.
        - Returns a DataFrame with columns: ``["q_idx", "query", "embedding"]``.

    Args:
        df: Items or queries DataFrame.
        embedding_type: Either ``"item"`` or ``"query"``.
        text_col: Column containing raw PT text to embed. If ``None``, a sensible
            default is chosen based on ``embedding_type``.
        model: Embedding model name. Defaults to ``CONFIG.model``.
        batch_size: Batch size for embedding requests. Defaults to ``CONFIG.batch_size``.
        max_retries: Max number of retry attempts per batch. Defaults to ``CONFIG.max_retries``.

    Returns:
        pd.DataFrame: Embeddings and identifying metadata per row (items or queries).

    Raises:
        ValueError: If ``embedding_type`` is invalid or the required text column
            is missing in ``df``.
        RuntimeError: If the OpenAI API key is missing.
    """
    if embedding_type not in {"item", "query"}:
        raise ValueError("embedding_type must be 'item' or 'query'.")

    if embedding_type == "item":
        text_col = text_col or "canonical_dense_pt"
        if text_col not in df.columns:
            raise ValueError(f"Missing '{text_col}' in items DataFrame.")

        texts = df[text_col].fillna("").astype(str).tolist()
        emb = l2_normalize(
            embed_texts_openai(texts, model=model, batch_size=batch_size, max_retries=max_retries)
        )

        out = pd.DataFrame({
            "item_index": df.index.to_numpy(),
            "embedding": [v.tolist() for v in emb],
        })
        for col in ("itemId", "name", "category_name", "taxonomy_path", "merchantId"):
            if col in df.columns:
                out[col] = df[col].values
        return out

    # embedding_type == "query"
    text_col = text_col or "query_pt"
    if text_col not in df.columns:
        raise ValueError(f"Missing '{text_col}' in queries DataFrame.")

    texts = df[text_col].fillna("").astype(str).tolist()
    emb = l2_normalize(
        embed_texts_openai(texts, model=model, batch_size=batch_size, max_retries=max_retries)
    )

    out = pd.DataFrame({"embedding": [v.tolist() for v in emb]})
    out["q_idx"] = df["q_idx"].values if "q_idx" in df.columns else np.arange(len(df))
    out["query"] = df.get("search_term_pt", df[text_col])
    return out[["q_idx", "query", "embedding"]]


# ============================================================================
# Dense retrieval
# ============================================================================

def dense_topk_search(
    item_emb_df: pd.DataFrame,
    query_emb_df: pd.DataFrame,
    items_df_for_meta: Optional[pd.DataFrame] = None,
    top_k: int = CONFIG.top_k,
    use_argpartition: bool = CONFIG.use_argpartition,
) -> pd.DataFrame:
    """Compute Top-K dense neighbors per query with cosine similarity.

    The function converts list embeddings to arrays, ensures L2 normalization,
    computes cosine similarities, and returns a candidate list per query.
    If ``items_df_for_meta`` is provided, it enriches results with authoritative
    fields from the original items DataFrame (preferred over cached metadata).

    Args:
        item_emb_df: Items embedding DataFrame as returned by :func:`build_embeddings`
            (``embedding_type="item"``). Must contain columns:
            ``["item_index", "embedding"]`` and may include cached meta columns.
        query_emb_df: Queries embedding DataFrame as returned by :func:`build_embeddings`
            (``embedding_type="query"``). Must contain columns:
            ``["q_idx", "query", "embedding"]``.
        items_df_for_meta: Optional items DataFrame to pull authoritative
            metadata (e.g., ``name``, ``category_name``, ``taxonomy_path``,
            ``merchantId``). If ``None``, cached meta from ``item_emb_df`` is used.
        top_k: Number of candidates per query to return. Defaults to ``CONFIG.top_k``.
        use_argpartition: If True, use partial selection for speed; otherwise
            perform a full sort. Defaults to ``CONFIG.use_argpartition``.

    Returns:
        pd.DataFrame: Candidate rows with columns including:
            ``["q_idx", "query", "rank", "dense_score", "item_index", "itemId",
               "name", "category_name", "taxonomy_path", "merchantId?"]``.
    """
    item_mat = np.vstack([np.asarray(v, dtype=np.float32) for v in item_emb_df["embedding"].tolist()])
    query_mat = np.vstack([np.asarray(v, dtype=np.float32) for v in query_emb_df["embedding"].tolist()])
    item_mat = l2_normalize(item_mat)
    query_mat = l2_normalize(query_mat)

    idxs, sims = cosine_topk(query_mat, item_mat, k=top_k, use_argpartition=use_argpartition)

    results: List[dict] = []
    for qi in range(len(query_emb_df)):
        q_info = query_emb_df.iloc[qi]
        for rank, doc_pos in enumerate(idxs[qi], start=1):
            row_item = item_emb_df.iloc[doc_pos]
            item_index = int(row_item["item_index"])

            if items_df_for_meta is not None:
                meta_src = items_df_for_meta.iloc[item_index]
                meta = {
                    "name": meta_src.get("name"),
                    "category_name": meta_src.get("category_name"),
                    "taxonomy_path": meta_src.get("taxonomy_path"),
                    "merchantId": meta_src.get("merchantId") if "merchantId" in items_df_for_meta.columns else None,
                }
            else:
                meta = {
                    "name": row_item.get("name"),
                    "category_name": row_item.get("category_name"),
                    "taxonomy_path": row_item.get("taxonomy_path"),
                }

            results.append({
                "q_idx": int(q_info["q_idx"]),
                "query": q_info["query"],
                "rank": rank,
                "dense_score": float(sims[qi, rank - 1]),
                "item_index": item_index,
                "itemId": row_item.get("itemId"),
                **meta,
            })

    return pd.DataFrame(results).sort_values(["q_idx", "rank"]).reset_index(drop=True)


# ============================================================================
# __all__
# ============================================================================

__all__ = [
    "CONFIG",
    "l2_normalize",
    "cosine_topk",
    "embed_texts_openai",
    "build_embeddings",
    "dense_topk_search",
]
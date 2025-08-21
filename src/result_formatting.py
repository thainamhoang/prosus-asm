# -*- coding: utf-8 -*-
"""
Result formatting (final Top-5)

This module formats the final Top-5 results per query for presentation or export.
It selects the best available score per item (preferring LLM-reranked or hybrid
scores, otherwise combining normalized fallbacks), attaches an image URL,
and generates a short rationale ("why") when the LLM justification is missing.

Typical inputs:
    - candidates_df: Top-20 rows from Step 7 (hybrid) or Step 8 (LLM rerank).
    - items_df: Items metadata (images/tags) to enrich output.
    - queries_df (optional): Source of original query text (`search_term_pt`).

Outputs:
    - A DataFrame with columns:
      ['query','rank','itemId','item_name','category_name','image_url','final_score','why'].
"""

from __future__ import annotations

import os
from typing import Any, Optional, List

import pandas as pd

from src.utils import to_text, minmax_norm

IFOOD_IMG_PREFIX = "https://static.ifood-static.com.br/image/upload/t_low/pratos/"

# ---------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------
def get_image_url(images: Any) -> str:
    """Return the first usable image URL from various image representations.

    Accepts:
        * list[str] of image_str or full URLs
        * list[dict] with keys like 'image_str' or 'url'
        * single str (image_str or full URL)
        * dict with 'image_str'/'url'/'src'/'href'
        * None

    If the extracted value is not an absolute URL, the iFood prefix is
    prepended to build one.

    Args:
        images: Heterogeneous image field from items metadata.

    Returns:
        str: A single absolute image URL or an empty string if unavailable.
    """
    if images is None:
        return ""
    candidate = ""
    if isinstance(images, list) and images:
        v0 = images[0]
        if isinstance(v0, dict):
            candidate = to_text(v0.get("image_str") or v0.get("url") or v0.get("src") or v0.get("href"))
        else:
            candidate = to_text(v0)
    elif isinstance(images, dict):
        candidate = to_text(images.get("image_str") or images.get("url") or images.get("src") or images.get("href"))
    else:
        candidate = to_text(images)

    if not candidate:
        return ""
    if candidate.startswith(("http://", "https://")):
        return candidate
    return IFOOD_IMG_PREFIX + candidate


# ---------------------------------------------------------------------
# Fallback rationale ("why") when LLM 'why' is missing
# ---------------------------------------------------------------------
_DISH_TERMS = [
    "pizza","sanduíche","sanduiche","hambúrguer","hamburguer","açaí","acai","sushi",
    "yakisoba","salada","massa","macarrão","macarrao","pastel","coxinha","batata",
    "frango","temaki","poke","esfiha","esfirra","lasanha","parmegiana",
]
_STYLE_TERMS = ["forno a lenha","forno de lenha","massa fina","carregado","artesanal","assado","grelhado","empanado"]
_DIET_TERMS  = ["vegano","vegetariano","sem lactose","lac free","lactose free","sem glúten","sem gluten","gluten free"]


def generate_why(row: pd.Series, query_text: str, llm_why: str = "") -> str:
    """Generate a short rationale for an item given the query.

    If an LLM explanation (`llm_why`) is provided and non-empty, it is returned
    verbatim. Otherwise, a rule-based rationale is produced by matching dish,
    style/method, and diet terms against item text and tags.

    Args:
        row: Candidate item row containing at least 'name', 'category_name',
            'taxonomy_path', and optionally 'tags_pt_controlled', 'bool_pt_text',
            'tags_raw_tokens'.
        query_text: Original Portuguese query text for context.
        llm_why: Optional explanation produced by the reranker.

    Returns:
        str: A short Portuguese rationale sentence.
    """
    if llm_why and llm_why.strip():
        return llm_why.strip()

    q = to_text(query_text).lower()
    surface = " ".join([
        to_text(row.get("name")),
        to_text(row.get("category_name")),
        to_text(row.get("taxonomy_path")),
    ]).lower()
    tags = " ".join([
        to_text(row.get("tags_pt_controlled")),
        to_text(row.get("bool_pt_text")),
        to_text(row.get("tags_raw_tokens")),
    ]).lower()

    for t in _DISH_TERMS:
        if t in q and t in surface:
            return f"Corresponde ao prato '{t}'."
    for t in _STYLE_TERMS:
        if t in q and (t in surface or t in tags):
            return f"Contém estilo '{t}'."
    for t in _DIET_TERMS:
        if t in q and (t in tags or t in surface):
            return f"Atende dieta '{t}'."
    return "Nome e categoria sugerem boa correspondência."


# ---------------------------------------------------------------------
# Score selection helpers
# ---------------------------------------------------------------------
_FALLBACK_SCORE_CANDIDATES = ["hybrid_norm", "blend_norm", "rrf_norm", "dense_score", "bm25_score", "rrf"]


def _select_score_column(df: pd.DataFrame) -> pd.Series:
    """Select the best available score series for ranking output items.

    Preference order:
        1) 'final_score_reranked'
        2) 'final_score'
        3) Average of per-query normalized fallbacks among:
           ['hybrid_norm','blend_norm','rrf_norm','dense_score','bm25_score','rrf'].

    Args:
        df: Candidates DataFrame.

    Returns:
        pd.Series: Per-row numeric score aligned to `df.index`.
    """
    if "final_score_reranked" in df.columns:
        return df["final_score_reranked"]
    if "final_score" in df.columns:
        return df["final_score"]

    present = [c for c in _FALLBACK_SCORE_CANDIDATES if c in df.columns]
    if not present:
        return pd.Series(0.0, index=df.index, dtype=float)

    def _per_query_mix(g: pd.DataFrame) -> pd.Series:
        parts: List[pd.Series] = []
        for c in present:
            parts.append(minmax_norm(g[c].fillna(0.0)))
        return sum(parts) / max(len(parts), 1)

    return df.groupby("q_idx", group_keys=False).apply(_per_query_mix)


# ---------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------
def build_final_top5(
    candidates_df: pd.DataFrame,
    items_df: pd.DataFrame,
    queries_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Build the final Top-5 per query with image URL and rationale.

    This function:
        1) Chooses the best available score per row.
        2) Resolves human-readable query text.
        3) Merges minimal item metadata for image/tag enrichment.
        4) Generates a fallback rationale when `llm_why` is absent.
        5) Produces the Top-5 rows per query and assigns ranks (1..5).

    Args:
        candidates_df: Candidate rows from Step 7 (hybrid) or Step 8 (rerank).
            Expected columns include a subset of:
            ['q_idx','query','search_term_pt','rank','final_score','final_score_reranked',
             'bm25_score','dense_score','rrf','blend_norm','rrf_norm','hybrid_norm',
             'itemId','name','category_name','taxonomy_path','llm_why'].
        items_df: Items metadata DataFrame. Ideally includes:
            ['itemId','images','description','tags_pt_controlled','bool_pt_text',
             'tags_raw_tokens','taxonomy_path'].
        queries_df: Optional queries table to map q_idx -> 'search_term_pt'.

    Returns:
        pd.DataFrame: Final Top-5 per query with columns:
            ['query','rank','itemId','item_name','category_name','image_url','final_score','why'].
    """
    df = candidates_df.copy()

    # 1) Final score
    df["score"] = _select_score_column(df)

    # 2) Query text
    if queries_df is not None and "q_idx" in df.columns and "search_term_pt" in queries_df.columns:
        qmap = (
            queries_df.drop_duplicates("q_idx")
            .set_index("q_idx")["search_term_pt"]
            .astype(str)
            .to_dict()
        )
        df["query_text"] = df["q_idx"].map(qmap)
    else:
        if "search_term_pt" in df.columns:
            df["query_text"] = df["search_term_pt"].astype(str)
        elif "query" in df.columns:
            df["query_text"] = df["query"].astype(str)
        else:
            df["query_text"] = ""

    # 3) Enrich minimal item metadata (images/tags)
    join_cols = [c for c in ["itemId", "images", "tags_pt_controlled", "bool_pt_text", "tags_raw_tokens", "taxonomy_path"] if c in items_df.columns]
    if join_cols:
        df = df.merge(items_df[join_cols].drop_duplicates("itemId"), on="itemId", how="left")

    # 4) Image URL
    if "images" in df.columns:
        df["image_url"] = df["images"].apply(get_image_url)
    else:
        df["image_url"] = ""

    # 5) Rationale ("why"): prefer LLM; fallback to rule-based
    df["why"] = df.get("llm_why", "").fillna("").astype(str)
    missing = df["why"].str.strip() == ""
    if missing.any():
        df.loc[missing, "why"] = df[missing].apply(lambda r: generate_why(r, r.get("query_text", "")), axis=1)

    # 6) Top-5 per query by chosen score
    top5 = (
        df.sort_values(["q_idx", "score"], ascending=[True, False])
          .groupby("q_idx", as_index=False)
          .head(5)
          .copy()
    )
    top5["rank"] = top5.groupby("q_idx")["score"].rank(method="first", ascending=False).astype(int)

    # 7) Final formatting
    final = pd.DataFrame({
        "query":         top5["query_text"].astype(str),
        "rank":          top5["rank"].astype(int),
        "itemId":        top5["itemId"].astype(str),
        "item_name":     top5["name"].astype(str) if "name" in top5.columns else "",
        "category_name": top5["category_name"].astype(str) if "category_name" in top5.columns else "",
        "image_url":     top5["image_url"].astype(str),
        "final_score":   top5["score"].astype(float),
        "why":           top5["why"].astype(str),
    }).sort_values(["query", "rank"]).reset_index(drop=True)

    return final


__all__ = [
    "build_final_top5",
    "get_image_url",
    "generate_why",
]
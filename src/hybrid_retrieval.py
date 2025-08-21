# -*- coding: utf-8 -*-
"""
Hybrid retrieval & fusion (BM25 + Dense + soft taxonomy/diet boosts)

Inputs
------
- bm25_df: Top-K BM25 candidates with columns:
  ['q_idx','query','rank','bm25_score','item_index','itemId', ...]
- dense_df: Top-K Dense candidates with columns:
  ['q_idx','query','rank','dense_score','item_index','itemId', ...]
- items_df: Items metadata (join on itemId). Useful columns if available:
  ['itemId','name','category_name','taxonomy_path','merchantId',
   'vegan','lacFree','organic','tags_raw_tokens',
   'tag_DIETARY_RESTRICTIONS_GLUTEN_FREE', 'glutenFree', ...]
- queries_df: Queries metadata for intent detection:
  ['q_idx','search_term_pt','query_folded','query_folded_expanded']

Fusion
------
- RRF: score_rrf = Σ 1 / (k + rank_i) for i ∈ {bm25, dense}, k≈60
- Blend (normalized per query): 0.6*dense + 0.3*bm25 + 0.1*bonus
  where bonus includes taxonomy keyword soft match (+0.1) and diet matches
- Final: mix * rrf_norm + (1 - mix) * blend_norm

Diet handling
-------------
- Detects "vegano", "sem lactose", "sem gluten" (folded query).
- If hard_filter_diet=True → drop items that don't satisfy diet.
- Else → keep and add diet bonus for matching constraints.

Output
------
Per-query Top-K DataFrame sorted by final score with useful columns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from src.utils import fold_text, minmax_norm


def nz(x, default: str = "") -> str:
    """Return a safe string.

    Args:
        x: Any value that may be None/NaN.
        default: Fallback string if ``x`` is None/NaN.

    Returns:
        str: ``x`` as string, or ``default`` when ``x`` is None/NaN.
    """
    if x is None:
        return default
    if isinstance(x, float) and math.isnan(x):
        return default
    return str(x)


# ============================================================================
# Config
# ============================================================================

@dataclass
class HybridConfig:
    """Configuration for hybrid fusion.

    Attributes:
        taxo_hints: Folded keywords used to detect taxonomy matches.
        rrf_k: Constant k for Reciprocal Rank Fusion (RRF).
        weights: Tuple of weights (dense, bm25, bonus) for the blend.
        mix_ratio: Final mix ratio: ``mix*rrf_norm + (1-mix)*blend_norm``.
        base_kw_bonus: Bonus applied when a taxonomy hint matches.
        diet_bonus_each: Bonus added for each satisfied diet intent.
    """
    taxo_hints: set = frozenset({
        "pizza", "sanduiche", "hamburguer", "acai", "sushi", "japones", "yakisoba",
        "salada", "massa", "macarrao", "pastel", "coxinha", "frango", "batata",
        "frita", "porcao", "esfiha", "esfirra", "hot dog", "cachorro quente",
        "parmegiana", "lasanha", "escondidinho", "poke", "temaki", "churrasco",
    })
    rrf_k: float = 60.0
    weights: Tuple[float, float, float] = (0.6, 0.3, 0.1)  # (dense, bm25, bonus)
    mix_ratio: float = 0.5                                 # mix*rrf_norm + (1-mix)*blend_norm
    base_kw_bonus: float = 0.10
    diet_bonus_each: float = 0.10


CONFIG = HybridConfig()


# ============================================================================
# Diet + taxonomy bonus
# ============================================================================

def process_diet_requirements(query_folded: str, item_row: pd.Series) -> Tuple[Dict[str, bool], bool, float]:
    """Detect diet intents in the query and evaluate item compliance.

    Args:
        query_folded: Folded (lowercased/diacritics-removed) query string.
        item_row: Item row with potential fields:
            ``vegan, lacFree, meta_vegan, meta_lacFree, tags_raw_tokens,
            tag_DIETARY_RESTRICTIONS_GLUTEN_FREE, glutenFree``.

    Returns:
        Tuple[Dict[str, bool], bool, float]:
            - intents: Dict with boolean flags
              ``{"want_vegan", "want_lacfree", "want_glutenfree"}``.
            - satisfied: True if item satisfies all requested diet intents.
            - diet_bonus: Sum of bonuses (0.1 each) for satisfied requested intents.
    """
    intents = {
        "want_vegan": ("vegano" in query_folded) or ("vegan" in query_folded),
        "want_lacfree": ("sem lactose" in query_folded) or ("lac free" in query_folded) or ("lactose free" in query_folded),
        "want_glutenfree": ("sem gluten" in query_folded) or ("gluten free" in query_folded),
    }

    item_flags = {
        "is_vegan": bool(item_row.get("vegan")) or bool(item_row.get("meta_vegan")),
        "is_lacfree": bool(item_row.get("lacFree")) or bool(item_row.get("meta_lacFree")),
        "is_glutenfree": any([
            bool(item_row.get("tag_DIETARY_RESTRICTIONS_GLUTEN_FREE")),
            bool(item_row.get("tag_dietary_restrictions_gluten_free")),
            "gluten free" in nz(item_row.get("tags_raw_tokens")).lower(),
            bool(item_row.get("glutenFree")) if "glutenFree" in item_row else False,
        ]),
    }

    satisfied = True
    if intents["want_vegan"]:
        satisfied = satisfied and item_flags["is_vegan"]
    if intents["want_lacfree"]:
        satisfied = satisfied and item_flags["is_lacfree"]
    if intents["want_glutenfree"]:
        satisfied = satisfied and item_flags["is_glutenfree"]

    diet_bonus = 0.0
    if intents["want_vegan"] and item_flags["is_vegan"]:
        diet_bonus += CONFIG.diet_bonus_each
    if intents["want_lacfree"] and item_flags["is_lacfree"]:
        diet_bonus += CONFIG.diet_bonus_each
    if intents["want_glutenfree"] and item_flags["is_glutenfree"]:
        diet_bonus += CONFIG.diet_bonus_each

    return intents, satisfied, diet_bonus


def compute_bonus(
    query_folded: str,
    item_row: pd.Series,
    hard_filter: bool = False,
) -> Tuple[float, bool]:
    """Compute taxonomy and diet bonuses for a single item.

    Args:
        query_folded: Folded query string.
        item_row: Item row containing ``taxonomy_path`` and diet indicator fields.
        hard_filter: If True, return ``(0.0, False)`` when the item does not
            satisfy requested diet constraints (caller should drop the item).

    Returns:
        Tuple[float, bool]:
            - bonus: Float bonus in ``[0, 0.3]`` (taxonomy + diet).
            - diet_ok: Whether the item passes diet constraints (True unless
              hard filtering is enabled and constraints are not satisfied).
    """
    item_taxo = fold_text(nz(item_row.get("taxonomy_path")))
    kw_bonus = CONFIG.base_kw_bonus if any(kw in query_folded and kw in item_taxo for kw in CONFIG.taxo_hints) else 0.0

    _, diet_ok, diet_bonus = process_diet_requirements(query_folded, item_row)
    if hard_filter and not diet_ok:
        return 0.0, False

    return min(kw_bonus + diet_bonus, 0.3), True


# ============================================================================
# Hybrid fusion
# ============================================================================

def hybrid_fuse(
    bm25_df: pd.DataFrame,
    dense_df: pd.DataFrame,
    items_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    top_k: int = 20,
    rrf_k: float = CONFIG.rrf_k,
    hard_filter_diet: bool = False,
    weights: Tuple[float, float, float] = CONFIG.weights,
    mix_ratio: float = CONFIG.mix_ratio,
) -> pd.DataFrame:
    """Fuse BM25 and Dense candidates with RRF + normalized blend and soft bonuses.

    The function:
      1) Outer-joins BM25 and Dense candidate sets by (q_idx, query, itemId).
      2) Adds item metadata and query fields for intent detection.
      3) Computes Reciprocal Rank Fusion (RRF).
      4) Normalizes per-query scores, applies taxonomy/diet bonuses.
      5) Blends normalized scores and mixes with RRF.
      6) Returns per-query Top-K ranked results.

    Args:
        bm25_df: BM25 candidates with columns including
            ``["q_idx", "query", "rank", "bm25_score", "itemId"]``.
        dense_df: Dense candidates with columns including
            ``["q_idx", "query", "rank", "dense_score", "itemId"]``.
        items_df: Items DataFrame to enrich candidates. Useful columns:
            ``["itemId","name","category_name","taxonomy_path","merchantId",
               "vegan","lacFree","organic","tags_raw_tokens",
               "tag_DIETARY_RESTRICTIONS_GLUTEN_FREE","glutenFree"]``.
        queries_df: Queries DataFrame with intent fields:
            ``["q_idx","search_term_pt","query_folded","query_folded_expanded"]``.
        top_k: Number of results to keep per query (default 20).
        rrf_k: RRF constant k (default from ``CONFIG``).
        hard_filter_diet: If True, drop items that fail requested diet intents.
        weights: Tuple ``(w_dense, w_bm25, w_bonus)`` for the blend.
        mix_ratio: Final mixing ratio: ``mix*rrf_norm + (1-mix)*blend_norm``.

    Returns:
        pd.DataFrame: Per-query Top-K results sorted by ``final_score`` with
        columns such as:
        ``["q_idx","search_term_pt","query","rank","final_score","itemId",
           "name","category_name","taxonomy_path","merchantId",
           "bm25_rank","bm25_score","dense_rank","dense_score",
           "rrf","rrf_norm","dense_norm","bm25_norm","blend","blend_norm",
           "taxo_bonus","diet_ok"]`` (subset depends on inputs).
    """
    # 1) Merge candidates (outer) on (q_idx, query, itemId)
    b = bm25_df.rename(columns={"rank": "bm25_rank"})
    d = dense_df.rename(columns={"rank": "dense_rank"})
    merged = (
        pd.merge(
            b[["q_idx", "query", "itemId", "bm25_rank", "bm25_score"]],
            d[["q_idx", "query", "itemId", "dense_rank", "dense_score"]],
            on=["q_idx", "query", "itemId"],
            how="outer",
        )
        .merge(
            items_df[
                [c for c in [
                    "itemId", "name", "category_name", "taxonomy_path", "merchantId",
                    "vegan", "lacFree", "organic", "tags_raw_tokens",
                    "tag_DIETARY_RESTRICTIONS_GLUTEN_FREE", "glutenFree",
                ] if c in items_df.columns]
            ].drop_duplicates("itemId"),
            on="itemId",
            how="left",
        )
        .merge(
            queries_df[
                [c for c in ["q_idx", "search_term_pt", "query_folded", "query_folded_expanded"] if c in queries_df.columns]
            ].drop_duplicates("q_idx"),
            on="q_idx",
            how="left",
        )
    )

    # 2) Reciprocal Rank Fusion (vectorized; NaNs contribute ~0 via big rank)
    big = 1e9
    merged["rrf"] = 1.0 / (rrf_k + merged["bm25_rank"].fillna(big)) + 1.0 / (rrf_k + merged["dense_rank"].fillna(big))

    # 3) Per-query normalization + bonuses
    def _process_query(dfq: pd.DataFrame) -> pd.DataFrame:
        dfq = dfq.copy()

        # Normalize scores per query
        dfq["dense_norm"] = minmax_norm(dfq["dense_score"].fillna(np.nan))
        dfq["bm25_norm"]  = minmax_norm(dfq["bm25_score"].fillna(np.nan))
        dfq["rrf_norm"]   = minmax_norm(dfq["rrf"].fillna(np.nan))

        # Folded query once per block
        q_folded = fold_text(
            nz(dfq.iloc[0].get("query_folded_expanded") or dfq.iloc[0].get("query_folded") or dfq.iloc[0].get("search_term_pt"))
        )

        # Row-wise bonuses
        bonuses: List[float] = []
        ok_flags: List[bool] = []
        for _, row in dfq.iterrows():
            bonus, ok = compute_bonus(q_folded, row, hard_filter=hard_filter_diet)
            bonuses.append(bonus)
            ok_flags.append(ok)
        dfq["taxo_bonus"] = bonuses
        dfq["diet_ok"] = ok_flags

        if hard_filter_diet:
            dfq = dfq[dfq["diet_ok"]].copy()

        # Blend and final
        w_dense, w_bm25, w_bonus = weights
        dfq["blend"] = (
            w_dense * dfq["dense_norm"].fillna(0.0)
            + w_bm25 * dfq["bm25_norm"].fillna(0.0)
            + w_bonus * dfq["taxo_bonus"].fillna(0.0)
        )
        dfq["blend_norm"] = minmax_norm(dfq["blend"])
        dfq["final_score"] = mix_ratio * dfq["rrf_norm"] + (1.0 - mix_ratio) * dfq["blend_norm"]

        # Top-K
        dfq = dfq.nlargest(top_k, "final_score").copy()
        dfq["rank"] = np.arange(1, len(dfq) + 1, dtype=int)
        return dfq

    result = merged.groupby("q_idx", group_keys=False).apply(_process_query)

    # 4) Column order (keep what exists)
    cols = [
        "q_idx", "search_term_pt", "query", "rank", "final_score",
        "itemId", "name", "category_name", "taxonomy_path", "merchantId",
        "bm25_rank", "bm25_score", "dense_rank", "dense_score",
        "rrf", "rrf_norm", "dense_norm", "bm25_norm", "blend", "blend_norm",
        "taxo_bonus", "diet_ok",
    ]
    cols = [c for c in cols if c in result.columns]
    return result[cols].reset_index(drop=True)


# ============================================================================
# __all__
# ============================================================================

__all__ = [
    "CONFIG",
    "hybrid_fuse",
    "fold_text", "nz", "minmax_norm",
    "compute_bonus", "process_diet_requirements",
]
# -*- coding: utf-8 -*-
"""
LLM re-ranking (Portuguese) for Top-20 per query.

This module performs one chat-completion call per query to score ~20 candidate
menu items (0–5) and produce a re-ranked list. It prefers curated tags, respects
dietary intents ("vegano", "sem lactose", "sem glúten"), and blends the LLM score
with the normalized hybrid score for stability.

Environment:
    OPENAI_API_KEY (required)
    OPENAI_BASE_URL (required)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass

from openai import OpenAI
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.utils import minmax_norm, to_text

load_dotenv()


# ============================================================================
# Config
# ============================================================================

@dataclass
class RerankConfig:
    """Configuration for LLM re-ranking.

    Attributes:
        model: OpenAI chat model ID (e.g., "gpt-4.1-mini" or "gpt-4.1").
        max_retries: Maximum retry attempts for transient failures.
        retry_base_delay: Base delay (seconds) for exponential backoff.
        sleep_between_queries: Sleep (seconds) between query calls to rate-limit.
        desc_max_chars: Maximum characters from description sent to the model.
    """
    model: str = "gpt-4.1"
    max_retries: int = 5
    retry_base_delay: float = 0.75
    sleep_between_queries: float = 0.05
    desc_max_chars: int = 300


CONFIG = RerankConfig()


# ============================================================================
# OpenAI (modern SDK; env-driven)
# ============================================================================

def get_llm_response(model: str, system: str, user: str) -> str:
    """Call OpenAI chat completion with retries.

    Args:
        model: Chat model name.
        system: System message content.
        user: User message content.

    Returns:
        str: Assistant message content.

    Raises:
        RuntimeError: If OPENAI_API_KEY is missing.
        Exception: If all retry attempts fail.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment.")
    base_url = os.getenv("OPENAI_BASE_URL")  # optional

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    attempt = 0
    while True:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0,
            )
            return resp.choices[0].message.content
        except Exception:
            attempt += 1
            if attempt > CONFIG.max_retries:
                raise
            time.sleep(CONFIG.retry_base_delay * (2 ** (attempt - 1)))


# ============================================================================
# Utilities
# ============================================================================

def first_n(s: str, n: int = CONFIG.desc_max_chars) -> str:
    """Truncate a string to n characters, adding ellipsis when needed.

    Args:
        s: Input string.
        n: Maximum number of characters to keep.

    Returns:
        str: Truncated string (or original if shorter).
    """
    s = to_text(s)
    return s if len(s) <= n else s[:n] + "…"


def tags_text(row: pd.Series) -> str:
    """Build a compact tag string prioritizing curated fields.

    Args:
        row: Item row potentially containing 'tags_pt_controlled', 'bool_pt_text', 'tags_raw_tokens'.

    Returns:
        str: Space-joined tag text, empty if none are present.
    """
    parts = []
    for col in ("tags_pt_controlled", "bool_pt_text", "tags_raw_tokens"):
        if col in row and to_text(row.get(col)).strip():
            parts.append(to_text(row.get(col)))
    return " ".join(parts).strip()


def extract_scores(text: str) -> list[dict]:
    """Extract an array of {'itemId','score','why'} from model output.

    The function accepts raw text, strips ```json fences, tries direct JSON,
    falls back to the first bracketed JSON array if present.

    Args:
        text: Raw model output.

    Returns:
        list[dict]: Parsed list of score dicts; empty list on failure.
    """
    txt = text.strip()
    # Strip ```json fences
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()

    # Try direct JSON
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for k in ("resultados", "results", "items", "scores"):
                if k in obj and isinstance(obj[k], list):
                    return obj[k]
    except Exception:
        pass

    # Fallback: the first [...] block (lenient)
    m = re.search(r"\[[\s\S]*\]", txt)
    if m:
        try:
            arr = json.loads(m.group(0))
            return arr if isinstance(arr, list) else []
        except Exception:
            return []
    return []


# ============================================================================
# Prompt
# ============================================================================

SYSTEM_PROMPT = (
    "Você é um reclassificador de busca gastronômica. "
    "Avalie a relevância de itens de cardápio para a consulta dada (0 a 5). "
    "Regras: Recompense método/estilo ('forno a lenha', 'massa fina', 'carregado'), "
    "penalize tipo de prato incorreto, respeite 'vegano', 'sem lactose', 'sem glúten'. "
    "Considere categoria e taxonomia como pistas. "
    "Responda SOMENTE em JSON: "
    "[{'itemId':'<id>', 'score':<0..5>, 'why':'<frase curta em PT>'}, ...]"
)


def build_user_payload(query_pt: str, items_for_query: list[dict]) -> str:
    """Build the JSON payload sent as the user message.

    Args:
        query_pt: Original query text in Portuguese.
        items_for_query: List of item dicts (kept in current order) with keys:
            'itemId', 'name', 'category_name', 'taxonomy_path',
            'description', 'tags_*' (optional).

    Returns:
        str: Pretty-printed JSON string payload.
    """
    payload = {
        "consulta": query_pt,
        "itens": [
            {
                "itemId": to_text(i.get("itemId")),
                "nome": to_text(i.get("name")),
                "categoria": to_text(i.get("category_name")),
                "taxonomia": to_text(i.get("taxonomy_path")),
                "descricao": first_n(i.get("description")),
                "tags": " ".join(filter(None, [
                    to_text(i.get("tags_pt_controlled")),
                    to_text(i.get("bool_pt_text")),
                    to_text(i.get("tags_raw_tokens")),
                ])).strip(),
            }
            for i in items_for_query
        ],
        "saida": "Retorne um ARRAY JSON (mesma ordem) com objetos: {'itemId','score','why'}."
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ============================================================================
# Core: per-query rerank
# ============================================================================

def rerank_topk_with_llm(
    results_top20: pd.DataFrame,
    items_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    model: str = CONFIG.model,
    sleep_between_queries: float = CONFIG.sleep_between_queries,
    top_k_return: int = 20,
) -> pd.DataFrame:
    """Re-rank candidates with a single LLM call per query.

    The LLM assigns a relevance score (0–5) to each of ~20 items per query.
    Final score is a blend of the normalized LLM score and the normalized
    hybrid score: ``final = 0.8*llm_norm + 0.2*hybrid_norm``.

    Args:
        results_top20: Candidate rows from Step 7 with at least:
            ['q_idx','query','rank','final_score','itemId', ...].
        items_df: Items table for enrichment (description/tags preferred).
        queries_df: Queries table; should include ['q_idx','search_term_pt'] if available.
        model: Chat model to use (default from CONFIG).
        sleep_between_queries: Delay between per-query calls (seconds).
        top_k_return: Number of rows to return per query (default 20).

    Returns:
        pd.DataFrame: Re-ranked results with columns such as:
            ['q_idx','search_term_pt','query','rank','final_score_reranked',
             'llm_score','llm_why','itemId','name','category_name','taxonomy_path',
             'bm25_rank','bm25_score','dense_rank','dense_score','final_score','hybrid_norm'].
    """
    # Ensure q_idx exists in queries_df
    if "q_idx" not in queries_df.columns:
        queries_df = queries_df.reset_index(drop=True).copy()
        queries_df["q_idx"] = np.arange(len(queries_df), dtype=int)

    # Build query map: prefer queries_df.search_term_pt; else fallback to candidates
    if "search_term_pt" in queries_df.columns:
        qmap = dict(zip(queries_df["q_idx"], queries_df["search_term_pt"].astype(str)))
    else:
        qmap = results_top20.groupby("q_idx")["query"].first().astype(str).to_dict()

    # Enrich candidates with description/tags
    enrich_cols = ["itemId", "description", "tags_pt_controlled", "bool_pt_text", "tags_raw_tokens"]
    enrich_cols = [c for c in enrich_cols if c in items_df.columns]
    enriched = results_top20.merge(items_df[enrich_cols], on="itemId", how="left")

    # Per-query normalized hybrid baseline
    def _add_hybrid_norm(dfq: pd.DataFrame) -> pd.DataFrame:
        dfq = dfq.copy()
        base = None
        for col in ("final_score", "blend_norm", "rrf_norm"):
            if col in dfq.columns:
                base = dfq[col]
                break
        if base is None:
            base = pd.Series(0.0, index=dfq.index)
        dfq["hybrid_norm"] = minmax_norm(base.fillna(0.0))
        return dfq

    enriched = enriched.groupby("q_idx", group_keys=False).apply(_add_hybrid_norm)

    out_blocks: list[pd.DataFrame] = []

    for q_idx, block in enriched.groupby("q_idx", sort=True):
        query_text = to_text(qmap.get(int(q_idx), "")) or to_text(block.iloc[0].get("query"))
        block_sorted = block.sort_values("rank") if "rank" in block.columns else block.copy()

        # Pack items for the LLM (keep order)
        items_payload = block_sorted.to_dict("records")
        prompt = build_user_payload(query_text, items_payload)
        resp = get_llm_response(model=model, system=SYSTEM_PROMPT, user=prompt)
        arr = extract_scores(resp)

        # Map LLM scores back to items
        score_map: dict[str, tuple[float, str]] = {}
        for obj in arr:
            try:
                iid = to_text(obj.get("itemId"))
                sc = float(obj.get("score"))
                sc = max(0.0, min(5.0, sc))
                wy = to_text(obj.get("why"))
                score_map[iid] = (sc, wy)
            except Exception:
                continue

        tmp = block_sorted.copy()
        tmp["llm_score"] = tmp["itemId"].map(lambda x: score_map.get(to_text(x), (0.0, ""))[0])
        tmp["llm_why"]   = tmp["itemId"].map(lambda x: score_map.get(to_text(x), (0.0, ""))[1])

        # Blend with hybrid norm
        tmp["llm_norm"] = (tmp["llm_score"] / 5.0).clip(0.0, 1.0)
        tmp["final_score_reranked"] = 0.8 * tmp["llm_norm"] + 0.2 * tmp["hybrid_norm"]

        # Rank & trim
        tmp = tmp.sort_values("final_score_reranked", ascending=False).reset_index(drop=True)
        tmp["rank"] = np.arange(1, len(tmp) + 1, dtype=int)
        if top_k_return is not None:
            tmp = tmp.head(top_k_return)

        # Keep original query text for clarity
        tmp["search_term_pt"] = query_text

        out_blocks.append(tmp)
        time.sleep(sleep_between_queries)

    out_df = pd.concat(out_blocks, axis=0, ignore_index=True)

    cols = [
        "q_idx", "search_term_pt", "query",
        "rank", "final_score_reranked", "llm_score", "llm_why",
        "itemId", "name", "category_name", "taxonomy_path",
        "bm25_rank", "bm25_score", "dense_rank", "dense_score",
        "final_score", "hybrid_norm",
    ]
    cols = [c for c in cols if c in out_df.columns]
    return out_df[cols].reset_index(drop=True)


__all__ = [
    "CONFIG",
    "rerank_topk_with_llm",
]
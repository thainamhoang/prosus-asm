# -*- coding: utf-8 -*-
"""
Basic evaluation & ablations (concise, no fallbacks).

This module helps you quickly create and score a lightweight manual evaluation for
your semantic search system. It assumes the upstream pipeline produced standard
candidate DataFrames (BM25, Dense, Hybrid, optional Rerank) with the expected
columns.

Functions provided:
    1) build_ablation_judgment_template:
       Produce a compact CSV-like DataFrame you can fill with Top-1 / Top-3
       judgments per method (BM25, Dense, Hybrid, Hybrid+Rerank).

    2) compute_ablation_from_judgments:
       Read a filled CSV and aggregate Top-1 / Top-3 hit rates per method.

    3) make_before_after:
       Build a side-by-side table for a chosen query across methods—handy for
       README screenshots or qualitative comparisons.

Outputs:
    All suggested output files should live under: ``output/eval/``.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from src.utils import to_text


def _topk_preview(df: pd.DataFrame, k: int = 3) -> Tuple[str, List[str]]:
    """Build a compact preview for the top-k rows.

    Sorts by ascending ``rank`` (1 is best), returns a tuple:
    - First element is a one-line string with the Top-1 name and category.
    - Second element is a list of up to ``k`` item names.

    Args:
        df (pd.DataFrame): Candidates for a single query. Must include
            ``rank``, ``name``, and ``category_name`` columns.
        k (int, optional): Number of items to preview. Defaults to 3.

    Returns:
        Tuple[str, List[str]]:
            - Top-1 preview (e.g., "Margherita (Pizzas)"), or "" if empty.
            - List of names for the first ``k`` items.

    Raises:
        KeyError: If required columns are missing from ``df``.
    """
    head = df.sort_values("rank").head(k)
    names = [to_text(r.get("name")) for _, r in head.iterrows()]
    cat = to_text(head.iloc[0].get("category_name")) if not head.empty else ""
    top1 = f"{names[0]} ({cat})" if names else ""
    return top1, names


def build_ablation_judgment_template(
    queries_df: pd.DataFrame,
    bm25_df: pd.DataFrame,
    dense_df: pd.DataFrame,
    hybrid_df: pd.DataFrame,
    rerank_df: Optional[pd.DataFrame] = None,
    n_queries: int = 10,
    seed: int = 123,
    out_csv: str = "output/eval/ablation_judgments.csv",
) -> pd.DataFrame:
    """Create a sheet for manual Top-1/Top-3 judgments across methods.

    For a random sample of queries, this function collects the Top-3 candidates
    from each method, builds short previews, and outputs a DataFrame ready to be
    saved as CSV. You (or a reviewer) can then fill the ``top1_hit`` and
    ``top3_hit`` columns with ``Y/N`` (or accepted variants) for later scoring.

    Args:
        queries_df (pd.DataFrame):
            Query table with columns:
            - ``q_idx`` (int): Query index.
            - ``search_term_pt`` (str): Query text in Portuguese.
        bm25_df (pd.DataFrame):
            BM25 candidates with at least:
            - ``q_idx`` (int), ``rank`` (int), ``name`` (str), ``category_name`` (str).
        dense_df (pd.DataFrame):
            Dense (embedding) candidates with the same core columns as BM25.
        hybrid_df (pd.DataFrame):
            Hybrid fused results with the same core columns (ranked).
        rerank_df (Optional[pd.DataFrame], optional):
            Optional LLM re-ranked results with the same core columns. Defaults to None.
        n_queries (int, optional):
            Number of queries to sample. Defaults to 10.
        seed (int, optional):
            Random seed for sampling. Defaults to 123.
        out_csv (str, optional):
            Path where you will typically save the CSV. This function returns
            the DataFrame but does not write to disk. Defaults to
            ``"output/eval/ablation_judgments.csv"``.

    Returns:
        pd.DataFrame: One row per (query, method) with columns:
            ``q_idx``, ``query``, ``method``, ``top1_preview``, ``top3_preview``,
            ``top1_hit``, ``top3_hit``, ``notes``.

    Notes:
        - The caller is responsible for writing the returned DataFrame to
          ``out_csv`` if desired:
          ``df.to_csv(out_csv, index=False)``.
        - Required candidate columns: ``q_idx``, ``rank``, ``name``, ``category_name``.
    """
    # Ensure output dir exists (safe if you later save the returned DF)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    chosen = (
        queries_df.sample(n=min(n_queries, len(queries_df)), random_state=seed)[
            ["q_idx", "search_term_pt"]
        ]
        .sort_values("q_idx")
        .reset_index(drop=True)
    )

    def _group_top3(df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
        return {qid: df[df.q_idx == qid].sort_values("rank").head(3) for qid in chosen["q_idx"]}

    m_bm25 = _group_top3(bm25_df)
    m_dense = _group_top3(dense_df)
    m_hybrid = _group_top3(hybrid_df)
    m_rerank = _group_top3(rerank_df) if rerank_df is not None else {}

    records = []
    for _, row in chosen.iterrows():
        qid = int(row["q_idx"])
        qtext = to_text(row["search_term_pt"])
        for method, mapping in [
            ("BM25", m_bm25),
            ("Dense", m_dense),
            ("Hybrid", m_hybrid),
            ("Hybrid+Rerank", m_rerank),
        ]:
            if method == "Hybrid+Rerank" and not mapping:
                continue
            top1, top3 = _topk_preview(mapping[qid], k=3)
            records.append(
                {
                    "q_idx": qid,
                    "query": qtext,
                    "method": method,
                    "top1_preview": top1,
                    "top3_preview": " | ".join(top3),
                    "top1_hit": "",  # fill Y/N manually
                    "top3_hit": "",  # fill Y/N manually
                    "notes": "",
                }
            )

    out = pd.DataFrame(records)
    return out


def compute_ablation_from_judgments(
    judgments_csv: str = "output/eval/ablation_judgments.csv",
) -> pd.DataFrame:
    """Compute Top-1 / Top-3 hit rates per method from a filled CSV.

    The CSV must contain a row per (query, method) with manual judgments in
    ``top1_hit`` and ``top3_hit``. Accepted “yes” tokens are:
    ``Y, YES, SIM, S, 1`` and “no” tokens are: ``N, NO, NAO, NÃO, 0``.
    Everything else is treated as a miss (0).

    Args:
        judgments_csv (str, optional): Path to the filled judgments CSV that
            includes columns: ``method``, ``q_idx``, ``top1_hit``, ``top3_hit``.
            Defaults to ``"output/eval/ablation_judgments.csv"``.

    Returns:
        pd.DataFrame: Aggregated metrics per method with columns:
            ``method``, ``queries``, ``top1_hits``, ``top3_hits``,
            ``top1_rate``, ``top3_rate``.

    Raises:
        FileNotFoundError: If the provided ``judgments_csv`` does not exist.
        KeyError: If required columns are missing.
    """
    df = pd.read_csv(judgments_csv)
    mapping = {"Y": 1, "YES": 1, "SIM": 1, "S": 1, "1": 1, "N": 0, "NO": 0, "NAO": 0, "NÃO": 0, "0": 0}

    df["top1_hit"] = df["top1_hit"].astype(str).str.strip().str.upper().map(mapping).fillna(0).astype(int)
    df["top3_hit"] = df["top3_hit"].astype(str).str.strip().str.upper().map(mapping).fillna(0).astype(int)

    agg = (
        df.groupby("method")
        .agg(queries=("q_idx", "nunique"), top1_hits=("top1_hit", "sum"), top3_hits=("top3_hit", "sum"))
        .reset_index()
    )
    agg["top1_rate"] = (agg["top1_hits"] / agg["queries"]).round(3)
    agg["top3_rate"] = (agg["top3_hits"] / agg["queries"]).round(3)
    return agg.sort_values("method").reset_index(drop=True)


_KEYWORDS = [
    "forno a lenha",
    "forno de lenha",
    "massa fina",
    "carregado",
    "artesanal",
    "street",
    "rua",
]


def _has_keywords(text: str, keywords: Iterable[str]) -> str:
    """Flag whether any of the provided keywords appear in a text.

    Lowercases the text and checks for substring matches.

    Args:
        text (str): Source text (e.g., ``name + category + taxonomy``).
        keywords (Iterable[str]): Collection of keywords to look for.

    Returns:
        str: ``'✓'`` if any keyword is present, otherwise ``''`` (empty string).
    """
    t = to_text(text).lower()
    return "✓" if any(kw in t for kw in keywords) else ""


def make_before_after(
    queries_df: pd.DataFrame,
    bm25_df: pd.DataFrame,
    dense_df: pd.DataFrame,
    hybrid_df: pd.DataFrame,
    rerank_df: Optional[pd.DataFrame],
    query_match: str,
    top_n: int = 10,
    out_csv: Optional[str] = None,
) -> pd.DataFrame:
    """Create a side-by-side table for one query across methods.

    Finds the **first** query whose ``search_term_pt`` contains ``query_match`` (case-insensitive),
    then pulls the top ``top_n`` rows (by ascending ``rank``) from each method and
    flags whether method results contain certain modifiers/keywords.

    Args:
        queries_df (pd.DataFrame):
            Query table with columns:
            - ``q_idx`` (int): Query index.
            - ``search_term_pt`` (str): Query text in Portuguese.
        bm25_df (pd.DataFrame):
            BM25 candidates with at least: ``q_idx``, ``rank``, ``name``,
            ``category_name``, ``taxonomy_path``, ``itemId``.
        dense_df (pd.DataFrame):
            Dense candidates with the same core columns as BM25.
        hybrid_df (pd.DataFrame):
            Hybrid fused results with the same core columns.
        rerank_df (Optional[pd.DataFrame]):
            Optional LLM re-ranked results with the same core columns.
        query_match (str):
            Substring to locate the target query in ``search_term_pt``.
        top_n (int, optional):
            Number of rows to keep per method. Defaults to 10.
        out_csv (Optional[str], optional):
            If provided, writes the resulting table to this path. Defaults to None.

    Returns:
        pd.DataFrame: A concatenated table with columns:
            ``method``, ``rank``, ``name``, ``category_name``,
            ``taxonomy_path``, ``kw_match``, ``itemId``.

    Raises:
        ValueError: If no query containing ``query_match`` is found.
        KeyError: If required columns are missing in any input DataFrame.
    """
    mask = queries_df["search_term_pt"].str.contains(query_match, case=False, na=False)
    if not mask.any():
        raise ValueError(f"Could not find a query containing: {query_match!r}")

    qid = int(queries_df.loc[mask, "q_idx"].iloc[0])

    def _slice_top(df: pd.DataFrame) -> pd.DataFrame:
        return df[df.q_idx == qid].sort_values("rank").head(top_n)

    parts = [
        ("BM25", _slice_top(bm25_df)),
        ("Dense", _slice_top(dense_df)),
        ("Hybrid", _slice_top(hybrid_df)),
        (
            "Hybrid+Rerank",
            _slice_top(rerank_df) if rerank_df is not None else pd.DataFrame(),
        ),
    ]

    blocks = []
    for method, dfq in parts:
        if dfq is None or dfq.empty:
            continue
        dfq = dfq.copy()
        dfq["method"] = method
        text_cols = (
            dfq["name"].astype(str)
            + " "
            + dfq["category_name"].astype(str)
            + " "
            + dfq["taxonomy_path"].astype(str)
        )
        dfq["kw_match"] = text_cols.apply(lambda t: _has_keywords(t, _KEYWORDS))
        keep = [
            "method",
            "rank",
            "name",
            "category_name",
            "taxonomy_path",
            "kw_match",
            "itemId",
        ]
        blocks.append(dfq[keep])

    out = pd.concat(blocks, ignore_index=True)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        out.to_csv(out_csv, index=False)
    return out


__all__ = [
    "build_ablation_judgment_template",
    "compute_ablation_from_judgments",
    "make_before_after",
]
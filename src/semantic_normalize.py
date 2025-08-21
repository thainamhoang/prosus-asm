# -*- coding: utf-8 -*-
"""
Portuguese-aware normalization (items + queries) and canonical, field-weighted item text for retrieval.

This module provides end-to-end normalization utilities used by the pipeline:
- Query normalization (fold + synonym expansion).
- Tag processing in one pass (explode → boolean indicators → free-text tokens).
- Optional tag dictionary workflow to map (key, value) pairs to curated PT labels.
- Canonical item text builders for different retrieval styles (dense/sparse/weighted).
- Item normalization wrapper (taxonomy path, tags, booleans, canonical text, folded variants).
- Enrichments (metrics extraction, weighted canonical text, meta copies).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from src.utils import fold_text, sanitize, to_text


# ============================================================================
# Centralized configuration (Step 3/4)
# ============================================================================

@dataclass
class NormalizeConfig:
    """Configuration for Steps 3/4 normalization routines.

    Attributes:
        noise_values (set[str]): Tag values (upper-cased) to ignore when building
            indicators/tokens (e.g., "NONE", "N/A", "UNKNOWN", "").
        noise_keys_for_text (set[str]): Tag keys (upper-cased) to exclude from the
            **free-text token** generation (boolean indicators are still created).
        max_df_ratio (float): Maximum document frequency ratio for a tag column to be
            included in `tags_raw_tokens`. Columns appearing in more than this fraction
            of items are dropped from the text tokens.

        field_weights (Dict[str, float]): Human-readable field weights for the
            canonical text (used for transparency; not directly used in code except
            when logged/exported).

        metric_keys (List[str]): Keys to extract from `itemProfile.metrics` when
            enriching items with `metric_*` columns.

        synonyms_folded (Dict[str, List[str]]): Portuguese query synonyms to expand
            once the query has been folded. Keys and values should be **folded** forms.
    """
    # Tag processing
    noise_values: set = field(
        default_factory=lambda: {"NOT_APPLICABLE", "NONE", "N_A", "N/A", "UNKNOWN", "UNSPECIFIED", ""}
    )
    noise_keys_for_text: set = field(default_factory=set)
    max_df_ratio: float = 0.5

    # Field weights (doc only; description 1.5x approximated as 2x elsewhere)
    field_weights: Dict[str, float] = field(
        default_factory=lambda: {"name": 4.0, "tags_plus_taxonomy": 2.0, "description": 1.5, "category": 1.0}
    )

    # Metrics to extract from itemProfile.metrics
    metric_keys: List[str] = field(
        default_factory=lambda: [
            "total_orders", "reorderRate", "conversionRate", "avgBasketPrice",
            "preparationTime", "deliveryTime", "voucherUsage"
        ]
    )

    # Query synonyms (folded)
    synonyms_folded: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "cachorro quente": ["hot dog", "dogao", "dogao paulista", "dog"],
            "batata frita": ["fritas", "batatas fritas", "french fries"],
            "forno a lenha": ["forno de lenha", "lenha", "wood fired"],
            "massa fina": ["fina", "thin crust"],
            "bento": ["lancheira bento", "bento box"],
            "acai": ["açai"],  # folded 'açaí' -> 'acai'
            "vegano": ["vegan"],
            "sem lactose": ["lactose free", "lac free"],
            "sem gluten": ["gluten free", "sem glúten"],
        }
    )


CONFIG = NormalizeConfig()


# ============================================================================
# Small helpers
# ============================================================================

def _ensure_list(val: Any) -> List[Any]:
    """Return `val` as a list, parsing JSON arrays when possible.

    Args:
        val: A value that may already be a list, a JSON list in string form,
            a scalar, or None.

    Returns:
        List[Any]: A list representation of the input. For strings that look
        like JSON lists (e.g., "[...]"), a `json.loads` attempt is made; on
        failure the original value is wrapped in a single-element list. `None`
        yields an empty list.
    """
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                return json.loads(s)
            except Exception:
                return [val]
        return [val]
    return [val]


# ============================================================================
# Query normalization (compact)
# ============================================================================

def expand_query_with_synonyms(query_folded: str, enabled: bool = True) -> str:
    """Expand a folded query with folded synonyms from configuration.

    Args:
        query_folded (str): Query string already processed by `fold_text`.
        enabled (bool): If False, return the input unchanged.

    Returns:
        str: Folded query optionally suffixed with additional folded synonyms
        present in `CONFIG.synonyms_folded`. Duplicates are removed.
    """
    if not enabled:
        return query_folded
    extras: List[str] = []
    for key, syns in CONFIG.synonyms_folded.items():
        if key in query_folded:
            extras.extend(syns)
    if extras:
        folded = [" ".join(w for w in s.lower().replace("-", " ").split()) for s in extras]
        extra_folded = " ".join(sorted(set(folded)))
        return f"{query_folded} {extra_folded}".strip()
    return query_folded


def normalize_queries(queries: pd.DataFrame, use_synonyms: bool = True) -> pd.DataFrame:
    """Normalize query DataFrame (PT).

    This function creates:
        - `query_pt`: original query text (stringified).
        - `query_folded`: lower-cased, accent-removed, punctuation-light form via `fold_text`.
        - `query_folded_expanded`: `query_folded` possibly extended with synonyms.

    Args:
        queries (pd.DataFrame): Input queries; must contain a `search_term_pt` column.
        use_synonyms (bool): Whether to expand `query_folded` with synonyms.

    Returns:
        pd.DataFrame: A copy of `queries` with the additional columns above.

    Raises:
        AssertionError: If `search_term_pt` is missing.
    """
    qcol = "search_term_pt"
    assert qcol in queries.columns, f"Expected '{qcol}' in queries."
    queries = queries.copy().reset_index(drop=True)
    queries["query_pt"] = queries[qcol].astype(str)
    queries["query_folded"] = queries["query_pt"].apply(fold_text)
    queries["query_folded_expanded"] = queries["query_folded"].apply(
        lambda q: expand_query_with_synonyms(q, enabled=use_synonyms)
    )
    return queries


# ============================================================================
# Tags (vectorized): explode + indicators + tokens in one pass
# ============================================================================

def process_tags_complete(
    items: pd.DataFrame,
    *,
    max_df_ratio: Optional[float] = None,
    noise_values: Optional[Iterable[str]] = None,
    noise_keys_for_text: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Explode `tags`, add boolean indicators, and build free-text tokens.

    The function expects an input column `tags` where each row can be:
      - A list of dicts: [{'key': '...', 'value': '...' or [..]}]
      - A JSON-encoded version of the above, or irregular forms handled by `_ensure_list`.

    Steps:
      1. Flatten tags to a long table (row index, KEY, VALUE).
      2. Build boolean indicator columns (one per (KEY, VALUE)):
         `tag_<KEY>_<VALUE>` using `sanitize(KEY, VALUE)`.
      3. Compute document frequency (DF) and keep only columns with DF ≤ `max_df_ratio`
         when creating `tags_raw_tokens`.
      4. Optionally drop some keys from the **text tokens** via `noise_keys_for_text`.
      5. Join indicators back to `items`, add `tags_raw_tokens`.

    Args:
        items (pd.DataFrame): Items table; must contain `tags` to create indicators/tokens.
        max_df_ratio (Optional[float]): Max DF ratio for inclusion in text tokens.
            Defaults to `CONFIG.max_df_ratio` when None.
        noise_values (Optional[Iterable[str]]): Set of upper-cased values to ignore.
            Defaults to `CONFIG.noise_values` when None.
        noise_keys_for_text (Optional[Iterable[str]]): Keys (upper-cased) to exclude
            only from tokens while still creating the boolean indicators.
            Defaults to `CONFIG.noise_keys_for_text`.

    Returns:
        pd.DataFrame: Copy of `items` with boolean indicator columns added and
        `tags_raw_tokens` (lower-cased, underscores replaced with spaces).
        If `tags` is missing/empty, `tags_raw_tokens` is set to "".
    """
    items = items.copy().reset_index(drop=True)

    if "tags" not in items.columns:
        items["tags_raw_tokens"] = ""
        return items

    max_df_ratio = CONFIG.max_df_ratio if max_df_ratio is None else float(max_df_ratio)
    noise_values = set(CONFIG.noise_values if noise_values is None else noise_values)
    noise_keys_for_text = set(CONFIG.noise_keys_for_text if noise_keys_for_text is None else noise_keys_for_text)

    # Flatten to long DataFrame
    tag_rows: List[Tuple[int, str, str]] = []
    for i, tags in enumerate(items["tags"]):
        for pair in _ensure_list(tags):
            if not isinstance(pair, dict):
                continue
            key = str(pair.get("key", "")).strip().upper()
            for v in _ensure_list(pair.get("value")):
                val_up = str(v).upper().strip()
                if val_up not in noise_values:
                    tag_rows.append((i, key, val_up))

    if not tag_rows:
        items["tags_raw_tokens"] = ""
        return items

    df = pd.DataFrame(tag_rows, columns=["idx", "key", "value"])
    df["col_name"] = df.apply(lambda r: f"tag_{sanitize(r.key, r.value)}", axis=1)

    # Indicators (crosstab → bool)
    indicator = pd.crosstab(df["idx"], df["col_name"]).astype(bool)
    indicator = indicator.reindex(index=items.index, fill_value=False)
    items = items.join(indicator)

    # DF per pair → filter for tokens
    df_ratios = df.groupby("col_name")["idx"].nunique() / len(items)
    allowed_cols = set(df_ratios[df_ratios <= max_df_ratio].index)

    # Exclude some keys from tokens (indicators are kept)
    col_to_key = df.drop_duplicates(["col_name", "key"]).set_index("col_name")["key"]
    if noise_keys_for_text:
        for c in list(allowed_cols):
            if col_to_key.get(c, "") in noise_keys_for_text:
                allowed_cols.discard(c)

    if not allowed_cols:
        items["tags_raw_tokens"] = ""
        return items

    # Build compact token bag per item
    df_allowed = df[df["col_name"].isin(allowed_cols)].copy()
    df_allowed["key_tok"] = df_allowed["key"].str.replace("_", " ", regex=False).str.lower()
    df_allowed["val_tok"] = df_allowed["value"].str.replace("_", " ", regex=False).str.lower()

    def _combine_tokens(g: pd.DataFrame) -> str:
        toks = pd.concat([g["key_tok"], g["val_tok"]], ignore_index=True)
        return " ".join(sorted(set(toks.tolist())))

    tokens = df_allowed.groupby("idx").apply(_combine_tokens).reindex(items.index, fill_value="")
    items["tags_raw_tokens"] = tokens

    return items


# ============================================================================
# Optional tag dictionary workflow (observe -> write template -> load -> map)
# ============================================================================

def setup_tag_dictionary(items: pd.DataFrame, path: str, write_template: bool = False) -> Dict[Tuple[str, str], str]:
    """Create or load a tag dictionary mapping (key, value) → Portuguese label.

    This utility helps you curate controlled PT labels for observed tag pairs:
      * When `write_template=True`: write a CSV with columns ['key','value','pt_label']
        containing unique pairs observed in `items['tags']`. A few common labels are
        pre-filled (e.g., vegan/gluten-free/portion sizes).
      * Always attempts to load an existing CSV at `path` and return a mapping
        {(key, value): pt_label} for non-empty labels.

    Args:
        items (pd.DataFrame): Items with a `tags` column (see `process_tags_complete`).
        path (str): CSV file path to read/write the dictionary.
        write_template (bool): If True, writes a template CSV (overwrites if exists).

    Returns:
        Dict[Tuple[str, str], str]: Mapping from (key, value) to curated PT label.
        Returns an empty dict if the file does not exist or has no labels.
    """
    # Observe pairs in original case
    pairs: List[Tuple[str, str]] = []
    if "tags" in items.columns:
        for tags in items["tags"]:
            for pair in _ensure_list(tags):
                if isinstance(pair, dict):
                    key = str(pair.get("key", "")).strip()
                    for v in _ensure_list(pair.get("value")):
                        val = str(v).strip()
                        if val.upper() not in CONFIG.noise_values:
                            pairs.append((key, val))

    if write_template and pairs:
        df = pd.DataFrame(pairs, columns=["key", "value"]).drop_duplicates().sort_values(["key", "value"])
        df["pt_label"] = ""
        # pre-fill a few safe ones
        prefills = {
            ("DIETARY_RESTRICTIONS", "VEGAN"): "vegano",
            ("DIETARY_RESTRICTIONS", "VEGETARIAN"): "vegetariano",
            ("DIETARY_RESTRICTIONS", "LAC_FREE"): "sem lactose",
            ("DIETARY_RESTRICTIONS", "GLUTEN_FREE"): "sem glúten",
            ("DIETARY_RESTRICTIONS", "SUGAR_FREE"): "sem açúcar",
            ("PORTION_SIZE", "SERVES_1"): "serve 1",
            ("PORTION_SIZE", "SERVES_2"): "serve 2",
            ("PORTION_SIZE", "SERVES_3"): "serve 3",
            ("PORTION_SIZE", "SERVES_4"): "serve 4",
        }
        for (k, v), label in prefills.items():
            mask = df["key"].str.upper().eq(k) & df["value"].str.upper().eq(v)
            df.loc[mask, "pt_label"] = label
        df.to_csv(path, index=False)

    # Load if exists
    try:
        df = pd.read_csv(path)
        return {
            (str(r.key), str(r.value)): str(r.pt_label)
            for _, r in df.iterrows()
            if str(r.get("pt_label", "")).strip()
        }
    except FileNotFoundError:
        return {}


def humanize_tags_from_dict(items: pd.DataFrame, pt_map: Dict[Tuple[str, str], str]) -> pd.Series:
    """Map observed (key, value) pairs in `items['tags']` to curated PT labels.

    Args:
        items (pd.DataFrame): Items containing a `tags` column.
        pt_map (Dict[Tuple[str, str], str]): Mapping returned by `setup_tag_dictionary`.

    Returns:
        pd.Series: Space-separated, deduplicated PT labels per item
        (empty string when no matches).
    """
    if not pt_map or "tags" not in items.columns:
        return pd.Series([""] * len(items), index=items.index)
    texts: List[str] = []
    for row_tags in items["tags"]:
        toks: List[str] = []
        for pair in _ensure_list(row_tags):
            if isinstance(pair, dict):
                key = str(pair.get("key"))
                for v in _ensure_list(pair.get("value")):
                    lab = pt_map.get((key, str(v)), "")
                    if lab:
                        toks.append(lab)
        texts.append(" ".join(sorted(set(toks))))
    return pd.Series(texts, index=items.index)


# ============================================================================
# Canonical text builders (unified)
# ============================================================================

def build_taxonomy_path(row: pd.Series) -> str:
    """Build a `taxonomy_path` string from up to three levels.

    Args:
        row (pd.Series): Row with optional columns 'taxonomy_l0', 'taxonomy_l1', 'taxonomy_l2'.

    Returns:
        str: 'l0 > l1 > l2' (only non-empty parts), or '' if none present.
    """
    parts: List[str] = []
    for col in ("taxonomy_l0", "taxonomy_l1", "taxonomy_l2"):
        val = row.get(col, "")
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " > ".join(parts)


def build_canonical_text(row: pd.Series, style: str = "dense") -> str:
    """Build canonical item text used by retrieval (dense/sparse/weighted).

    Styles:
        - 'dense':
            weights={'name':1,'tags':1,'desc':1,'cat':1}, ' | ' separator, labeled fields,
            tags from curated PT + boolean PT + taxonomy.
        - 'sparse':
            weights={'name':4,'tags':2,'desc':1,'cat':1}, space separator, unlabeled,
            tags from raw tokens + taxonomy + boolean PT + curated PT; description truncated.
        - 'weighted':
            weights={'name':4,'tags':2,'desc':2,'cat':1}, newline separator, unlabeled,
            tags from taxonomy + raw tokens; description truncated.

    Args:
        row (pd.Series): Item row containing typical fields:
            'name', 'category_name', 'description', 'taxonomy_path',
            'tags_raw_tokens', 'tags_pt_controlled', 'bool_pt_text'.
        style (str): One of {'dense','sparse','weighted'}.

    Returns:
        str: Canonical text string constructed per the chosen style.

    Raises:
        ValueError: If an unknown style is provided.
    """
    configs = {
        "dense": {
            "weights": {"name": 1, "tags": 1, "desc": 1, "cat": 1},
            "separator": " | ",
            "labels": True,
            "tag_source": "pt_combined",         # taxonomy + curated PT + bool PT
            "truncate_desc": None,
        },
        "sparse": {
            "weights": {"name": 4, "tags": 2, "desc": 1, "cat": 1},
            "separator": " ",
            "labels": False,
            "tag_source": "raw_combined",        # raw tags + taxonomy + bool PT + curated PT
            "truncate_desc": 600,
        },
        "weighted": {
            "weights": {"name": 4, "tags": 2, "desc": 2, "cat": 1},  # desc ~1.5x≈2
            "separator": " \n",
            "labels": False,
            "tag_source": "taxonomy_combined",   # taxonomy + raw tags
            "truncate_desc": 600,
        },
    }
    if style not in configs:
        raise ValueError(f"Unknown style '{style}'. Choose one of {list(configs.keys())}.")
    cfg = configs[style]

    def _concat_tags_plus_taxonomy(s: pd.Series) -> str:
        return " ".join(filter(None, [to_text(s.get("tags_raw_tokens")), to_text(s.get("taxonomy_path"))])).strip()

    # Base fields
    name = to_text(row.get("name"))
    cat  = to_text(row.get("category_name"))
    desc = to_text(row.get("description"))
    if cfg["truncate_desc"] and desc:
        desc = desc[:cfg["truncate_desc"]] + ("…" if len(desc) > cfg["truncate_desc"] else "")

    # Tags block
    ts = cfg["tag_source"]
    if ts == "pt_combined":
        tags_pt = " ".join([to_text(row.get("tags_pt_controlled")), to_text(row.get("bool_pt_text"))]).strip()
        taxo = to_text(row.get("taxonomy_path"))
        if cfg["labels"]:
            tags_block = " ".join(x for x in [f"Taxonomia: {taxo}" if taxo else "", f"Tags: {tags_pt}" if tags_pt else ""] if x)
        else:
            tags_block = " ".join(x for x in [taxo, tags_pt] if x)
    elif ts == "raw_combined":
        tags_block = " ".join(filter(None, [
            to_text(row.get("tags_raw_tokens")),
            to_text(row.get("taxonomy_path")),
            to_text(row.get("bool_pt_text")),
            to_text(row.get("tags_pt_controlled")),
        ])).strip()
    else:  # taxonomy_combined
        tags_block = _concat_tags_plus_taxonomy(row)

    # Weighted pieces
    w = cfg["weights"]
    with_labels = cfg["labels"]
    pieces: List[str] = []

    def _repeat(text: str, times: int) -> str:
        return " ".join([text.strip()] * int(times))

    if name:
        pieces.append(_repeat(f"Nome: {name}" if with_labels else name, w["name"]))
    if cat:
        pieces.append(_repeat(f"Categoria: {cat}" if with_labels else cat, w["cat"]))
    if tags_block:
        pieces.append(_repeat(tags_block, w["tags"]))
    if desc:
        pieces.append(_repeat(f"Descrição: {desc}" if with_labels else desc, w["desc"]))

    return cfg["separator"].join(pieces)


# ============================================================================
# Step 3: Public normalization API (items)
# ============================================================================

def boolean_pt_tokens(row: pd.Series) -> List[str]:
    """Generate Portuguese tokens from boolean fields on an item row.

    The following fields are checked and, if truthy, yield tokens:
        - 'vegan'   → ['vegano', 'vegan']
        - 'lacFree' → ['sem lactose', 'lac free']
        - 'organic' → ['orgânico', 'organico', 'organic']

    Args:
        row (pd.Series): Item row with optional boolean fields.

    Returns:
        List[str]: List of PT tokens (may be empty).
    """
    mappings = {
        "vegan": ["vegano", "vegan"],
        "lacFree": ["sem lactose", "lac free"],
        "organic": ["orgânico", "organico", "organic"],
    }
    toks: List[str] = []
    for field, words in mappings.items():
        val = row.get(field, "")
        if str(val).lower() in ("true", "1", "yes") or bool(val):
            toks.extend(words)
    return toks


def normalize_items(
    items: pd.DataFrame,
    tag_dict_path: str = "output/tag_dict_template.csv",
    write_tag_template: bool = False,
    max_df_ratio: Optional[float] = None,
) -> pd.DataFrame:
    """Normalize items and create canonical representations for retrieval.

    This function performs:
      1) Build `taxonomy_path` from taxonomy levels.
      2) Process tags into boolean indicators and `tags_raw_tokens`.
      3) Build boolean PT tokens/text from boolean fields (vegan, lacFree, organic).
      4) Optionally load/write a tag dictionary to produce `tags_pt_controlled`.
      5) Construct canonical strings: `canonical_dense_pt`, `canonical_sparse_pt`.
      6) Compute folded variants for both canonical strings.

    Args:
        items (pd.DataFrame): Input items DataFrame.
        tag_dict_path (str): CSV path for tag dictionary (see `setup_tag_dictionary`).
        write_tag_template (bool): If True, writes a template file to `tag_dict_path`.
        max_df_ratio (Optional[float]): Override DF threshold for text tokens.

    Returns:
        pd.DataFrame: Copy of `items` with added columns:
            - taxonomy_path
            - many `tag_*` boolean indicators
            - tags_raw_tokens
            - bool_pt_tokens, bool_pt_text
            - tags_pt_controlled (optional, if dictionary present)
            - canonical_dense_pt, canonical_sparse_pt
            - canonical_dense_folded, canonical_sparse_folded
    """
    items = items.copy().reset_index(drop=True)

    # Taxonomy path
    items["taxonomy_path"] = items.apply(build_taxonomy_path, axis=1)

    # Tags: vectorized indicators + tokens
    items = process_tags_complete(
        items,
        max_df_ratio=CONFIG.max_df_ratio if max_df_ratio is None else max_df_ratio,
        noise_values=CONFIG.noise_values,
        noise_keys_for_text=CONFIG.noise_keys_for_text,
    )

    # Boolean PT tokens/text
    items["bool_pt_tokens"] = items.apply(boolean_pt_tokens, axis=1)
    items["bool_pt_text"] = items["bool_pt_tokens"].apply(lambda xs: " ".join(xs))

    # Optional controlled PT labels via CSV
    pt_map = setup_tag_dictionary(items, tag_dict_path, write_template=write_tag_template)
    items["tags_pt_controlled"] = humanize_tags_from_dict(items, pt_map) if pt_map else ""

    # Canonical strings
    items["canonical_dense_pt"]  = items.apply(build_canonical_text, axis=1, style="dense")
    items["canonical_sparse_pt"] = items.apply(build_canonical_text, axis=1, style="sparse")

    # Folded variants
    items["canonical_dense_folded"]  = items["canonical_dense_pt"].apply(fold_text)
    items["canonical_sparse_folded"] = items["canonical_sparse_pt"].apply(fold_text)
    return items


# ============================================================================
# Step 4: metrics + weighted canonical text
# ============================================================================

def add_metrics_columns(items: pd.DataFrame) -> pd.DataFrame:
    """Extract selected `metric_*` columns from `itemProfile.metrics`.

    For every key in `CONFIG.metric_keys`, a column `metric_<key>` is added if it
    does not yet exist. If `itemProfile` contains a dict with `metrics`, the
    values are pulled into those columns per row.

    Args:
        items (pd.DataFrame): Items DataFrame that may contain `itemProfile` with
            a nested `metrics` dictionary.

    Returns:
        pd.DataFrame: Copy of `items` with populated `metric_*` columns (or None if
        not present in the source).
    """
    items = items.copy()
    for k in CONFIG.metric_keys:
        col = f"metric_{k}"
        if col not in items.columns:
            items[col] = None
    if "itemProfile" in items.columns:
        for i, profile in enumerate(items["itemProfile"]):
            if isinstance(profile, dict) and isinstance(profile.get("metrics"), dict):
                for k in CONFIG.metric_keys:
                    items.loc[i, f"metric_{k}"] = profile["metrics"].get(k)
    return items


def apply_step4(items: pd.DataFrame) -> pd.DataFrame:
    """Apply Step 4 enrichments to items (weighted text, meta copies, metrics).

    Operations:
        - Build `canonical_weighted_text` and its folded variant from item fields.
        - Copy meta signals if present: vegan/lacFree/organic/price.
        - Extract and populate metrics defined in `CONFIG.metric_keys`.
        - Persist `field_weights_json` as a readable JSON string for transparency.

    Args:
        items (pd.DataFrame): Normalized items output from Step 3.

    Returns:
        pd.DataFrame: Copy of `items` with additional Step 4 columns:
            - canonical_weighted_text, canonical_weighted_folded
            - meta_vegan, meta_lacFree, meta_organic, meta_price
            - metric_*
            - field_weights_json
    """
    items = items.copy().reset_index(drop=True)

    # Weighted canonical text
    items["canonical_weighted_text"]   = items.apply(build_canonical_text, axis=1, style="weighted")
    items["canonical_weighted_folded"] = items["canonical_weighted_text"].apply(fold_text)

    # Meta copies
    items["meta_vegan"]   = items["vegan"]   if "vegan"   in items.columns else None
    items["meta_lacFree"] = items["lacFree"] if "lacFree" in items.columns else None
    items["meta_organic"] = items["organic"] if "organic" in items.columns else None
    items["meta_price"]   = items["price"]   if "price"   in items.columns else None

    # Metrics
    items = add_metrics_columns(items)

    # Field weights (for transparency)
    items["field_weights_json"] = json.dumps(CONFIG.field_weights, ensure_ascii=False)
    return items


__all__ = [
    "CONFIG",
    "normalize_items", "normalize_queries",
    "apply_step4", "add_metrics_columns",
    "process_tags_complete",
    "setup_tag_dictionary",
    "build_canonical_text",
]
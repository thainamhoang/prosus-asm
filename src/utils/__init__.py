import re
import unicodedata
import math

from typing import Iterable

import numpy as np
import pandas as pd

_WS = re.compile(r"\s+")
_CLEAN = re.compile(r"[^\w\s]")  # keep letters/digits/underscore/space
_SAN = re.compile(r"[^a-z0-9]+")


def strip_accents(s: str) -> str:
    """Remove accents from a string.

    Args:
        s (str): Input string.

    Returns:
        str: String without accents. If input is not a string, returns an empty string.
    """
    if not isinstance(s, str):
        return ""
    nfkd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def fold_text(s: str) -> str:
    """Normalize and clean text for matching.

    - Converts to lowercase.
    - Removes accents.
    - Replaces '-' and '/' with spaces.
    - Removes punctuation.
    - Normalizes whitespace.

    Args:
        s (str): Input string.

    Returns:
        str: Normalized and cleaned string. If input is not a string, returns an empty string.
    """
    if not isinstance(s, str):
        return ""
    s = strip_accents(s.lower())
    s = s.replace("-", " ").replace("/", " ")
    s = _CLEAN.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def sanitize(*parts: Iterable[str]) -> str:
    """Create a sanitized identifier-like string from multiple parts.

    - Joins parts with underscores.
    - Converts to lowercase.
    - Replaces any non-alphanumeric characters with underscores.
    - Trims leading/trailing underscores.

    Args:
        *parts (Iterable[str]): Parts to combine into a single string.

    Returns:
        str: Sanitized string.
    """
    s = "_".join([str(p).lower() for p in parts if str(p)])
    return _SAN.sub("_", s).strip("_")


def to_text(x) -> str:
    """Convert a value to a clean string.

    - Returns an empty string for None or NaN.
    - Strips surrounding whitespace for strings.
    - Converts other values to string.

    Args:
        x (Any): Value to convert.

    Returns:
        str: Clean string representation of the value.
    """
    if isinstance(x, str):
        return x.strip()
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip()


def save_artifacts(df: pd.DataFrame, name: str) -> None:
    """Universal save function for parquet + CSV preview."""
    df.to_parquet(f"../output/{name}.parquet", index=False)


def minmax_norm(series: pd.Series) -> pd.Series:
    if series is None or len(series) == 0:
        return pd.Series(dtype=float, index=series.index if series is not None else None)
    vals = series.astype(float).to_numpy()
    vmin = np.nanmin(vals) if vals.size else 0.0
    vmax = np.nanmax(vals) if vals.size else 1.0
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin <= 1e-12:
        return pd.Series(np.zeros_like(vals, dtype=float), index=series.index)
    return pd.Series((vals - vmin) / (vmax - vmin + 1e-12), index=series.index)
"""Shared emotion-peak utilities for the tweet-enrichment notebooks (74-76).

`detect_peaks` is a verbatim port of the function in
notebooks/30_organization_emotion_profiles.ipynb (confirmed in TWEET_ENRICHMENT_SPEC.md
section 3 to reproduce exactly 1,774 peaks on the news daily z-score panel -- RULE 1b).
The z-score variants are new code: notebook 30 only implements variant A (parity); variant B
has no existing precedent and is applied identically to news and tweets per the task brief.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

EMOTION_COLS = ["anger", "sadness", "fear", "disgust"]


def detect_peaks(df: pd.DataFrame, z_threshold: float, min_days: int, emotion_cols: List[str] = EMOTION_COLS) -> pd.DataFrame:
    """Verbatim port of notebook 30's detect_peaks. Expects `{emotion}_z` columns already
    computed (e.g. by zscore_variant_a/b below) and a `ticker` + `date` column."""
    peaks = []
    for ticker in df["ticker"].unique():
        cdf = df[df["ticker"] == ticker].sort_values("date").copy()
        cdf["is_elevated"] = False
        for emotion in emotion_cols:
            cdf["is_elevated"] |= cdf[f"{emotion}_z"] > z_threshold
        cdf["period_id"] = (cdf["is_elevated"] != cdf["is_elevated"].shift()).cumsum()
        for period_id, period_df in cdf.groupby("period_id"):
            if period_df["is_elevated"].iloc[0] and len(period_df) >= min_days:
                row = {
                    "ticker": ticker,
                    "start_date": period_df["date"].iloc[0],
                    "end_date": period_df["date"].iloc[-1],
                    "duration_days": len(period_df),
                }
                for emotion in emotion_cols:
                    row[f"max_{emotion}_z"] = period_df[f"{emotion}_z"].max()
                    row[f"mean_{emotion}_z"] = period_df[f"{emotion}_z"].mean()
                max_zs = {e: row[f"max_{e}_z"] for e in emotion_cols}
                row["max_z"] = max(max_zs.values())
                row["dominant_emotion"] = max(max_zs, key=max_zs.get)
                peaks.append(row)
    return pd.DataFrame(peaks)


def zscore_variant_a(df: pd.DataFrame, group_col: str, date_col: str, value_cols: List[str], window: int = 10) -> pd.DataFrame:
    """Variant A (parity): rolling window of `window` observations, min_periods=1, inclusive
    of the current observation. Identical method to notebook 30's existing news z-score."""
    out = df.sort_values([group_col, date_col]).copy()
    for col in value_cols:
        z = pd.Series(index=out.index, dtype=float)
        for g, gdf in out.groupby(group_col, sort=False):
            rm = gdf[col].rolling(window, min_periods=1).mean()
            rs = gdf[col].rolling(window, min_periods=1).std()
            z.loc[gdf.index] = np.where((rs > 0) & (~np.isnan(rs)), (gdf[col] - rm) / rs, 0.0)
        out[f"{col}_z"] = z
    return out


def zscore_variant_b(df: pd.DataFrame, group_col: str, date_col: str, value_cols: List[str], window_days: int = 30, min_obs: int = 5) -> pd.DataFrame:
    """Variant B: trailing `window_days` calendar days, current observation EXCLUDED
    (`closed='left'`), at least `min_obs` observations required (else NaN, via min_periods).
    New logic -- no precedent in the news pipeline, which only has variant A."""
    out = df.sort_values([group_col, date_col]).copy()
    out[date_col] = pd.to_datetime(out[date_col])
    for col in value_cols:
        out[f"{col}_z"] = np.nan
    for g, gdf in out.groupby(group_col, sort=False):
        gdf_idx = gdf.set_index(date_col)
        rolled = gdf_idx.rolling(f"{window_days}D", closed="left", min_periods=min_obs)
        for col in value_cols:
            rm = rolled[col].mean()
            rs = rolled[col].std()
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where((rs > 0) & (~np.isnan(rs)), (gdf_idx[col].values - rm.values) / rs.values, np.where(np.isnan(rm.values), np.nan, 0.0))
            out.loc[gdf.index, f"{col}_z"] = z
    return out

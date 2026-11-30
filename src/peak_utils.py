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


def detect_peaks(df: pd.DataFrame, z_threshold: float, min_days: int, emotion_cols: List[str] = EMOTION_COLS, count_col: str = None) -> pd.DataFrame:
    """Port of notebook 30's detect_peaks (verified to reproduce exactly 1,774 peaks on the
    news daily z-score panel -- RULE 1b), extended with one new field not in the original:
    `max_gap_days`, the largest calendar-day gap between consecutive observations within the
    peak. For news this is normally 1 (daily coverage); for tweets, firm-days below the
    >=10-tweet minimum are missing rows entirely (not just non-elevated), so a "2 consecutive
    observations" peak in the compressed panel can span more real calendar time than
    `duration_days` (a row count) suggests -- `max_gap_days` makes that visible. Expects
    `{emotion}_z` columns already computed (e.g. by zscore_variant_a/b below) and a `ticker` +
    `date` column."""
    peaks = []
    for ticker in df["ticker"].unique():
        cdf = df[df["ticker"] == ticker].sort_values("date").copy()
        cdf["is_elevated"] = False
        for emotion in emotion_cols:
            cdf["is_elevated"] |= cdf[f"{emotion}_z"] > z_threshold
        cdf["period_id"] = (cdf["is_elevated"] != cdf["is_elevated"].shift()).cumsum()
        for period_id, period_df in cdf.groupby("period_id"):
            if period_df["is_elevated"].iloc[0] and len(period_df) >= min_days:
                dates = pd.to_datetime(period_df["date"])
                gaps = dates.diff().dt.days.dropna()
                row = {
                    "ticker": ticker,
                    "start_date": period_df["date"].iloc[0],
                    "end_date": period_df["date"].iloc[-1],
                    "duration_days": len(period_df),
                    "max_gap_days": int(gaps.max()) if len(gaps) else 0,
                }
                for emotion in emotion_cols:
                    row[f"max_{emotion}_z"] = period_df[f"{emotion}_z"].max()
                    row[f"mean_{emotion}_z"] = period_df[f"{emotion}_z"].mean()
                max_zs = {e: row[f"max_{e}_z"] for e in emotion_cols}
                row["max_z"] = max(max_zs.values())
                row["dominant_emotion"] = max(max_zs, key=max_zs.get)
                if count_col is not None:
                    row["total_articles"] = period_df[count_col].sum()
                peaks.append(row)
    return pd.DataFrame(peaks)


def add_category_evolution(peaks_df: pd.DataFrame, source_df: pd.DataFrame, id_col: str, date_col: str, ticker_col: str, category_cols: List[str]) -> pd.DataFrame:
    """Port of notebook 30's get_peak_category_evolution / get_primary_category (cell 13):
    for each peak, the day-by-day normalized category-score-proportion evolution across its
    window, and `primary_category` = the category with the highest MEAN proportion across
    those days (a continuous-score argmax, not a majority vote of discrete predicted labels).
    `source_df` must have `ticker_col`, `date_col` and the raw (0-1) `category_cols` score
    columns at one row per item (article or tweet); `id_col` is unused here but kept for a
    consistent call signature with the rest of this module."""
    src = source_df.copy()
    src["_date_only"] = pd.to_datetime(src[date_col]).dt.date

    def evolution_for_peak(row):
        ticker = row["ticker"]
        start_date = pd.to_datetime(row["start_date"]).date()
        end_date = pd.to_datetime(row["end_date"]).date()
        window_items = src[(src[ticker_col] == ticker) & (src["_date_only"] >= start_date) & (src["_date_only"] <= end_date)]
        evolution = []
        for d in pd.date_range(start_date, end_date):
            d_only = d.date()
            day_items = window_items[window_items["_date_only"] == d_only]
            if len(day_items) > 0:
                cat_scores = {cat: day_items[cat].mean() for cat in category_cols}
                total = sum(cat_scores.values())
                cat_props = {cat: (s / total if total > 0 else 0) for cat, s in cat_scores.items()}
                evolution.append({"date": d, "day_offset": (d_only - start_date).days, "item_count": len(day_items), **cat_props})
        return evolution

    def primary_category(evolution):
        if not evolution:
            return None
        edf = pd.DataFrame(evolution)
        means = {cat: edf[cat].mean() for cat in category_cols if cat in edf.columns}
        return max(means, key=means.get) if means else None

    out = peaks_df.copy()
    out["category_evolution"] = out.apply(evolution_for_peak, axis=1)
    out["primary_category"] = out["category_evolution"].apply(primary_category)
    return out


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

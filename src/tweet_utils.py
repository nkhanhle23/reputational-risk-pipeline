"""Shared utilities for the tweet-enrichment notebooks (70-76).

Mirrors the conventions of the existing news pipeline (src/event_study_utils.py,
src/earnings_dates.py) but is new code -- there is no tweet-side precedent to reuse.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# News/tweet overlap (F, W) -- used by notebooks 70, 71, 75
# ---------------------------------------------------------------------------


def compute_overlap(
    tweet_tickers: Iterable[str],
    tweet_date_min: pd.Timestamp,
    tweet_date_max: pd.Timestamp,
    news_tickers: Iterable[str],
    news_date_min: pd.Timestamp,
    news_date_max: pd.Timestamp,
) -> dict:
    """F = tweet tickers also present in the news corpus; W = overlapping date window."""
    F = sorted(set(tweet_tickers) & set(news_tickers))
    W_start = max(pd.Timestamp(tweet_date_min), pd.Timestamp(news_date_min))
    W_end = min(pd.Timestamp(tweet_date_max), pd.Timestamp(news_date_max))
    return {"F": F, "n_firms": len(F), "W_start": W_start, "W_end": W_end}


def peaks_in_overlap(peaks: pd.DataFrame, F: Iterable[str], W_start, W_end) -> pd.DataFrame:
    return peaks[
        peaks["ticker"].isin(set(F))
        & (peaks["start_date"] >= W_start)
        & (peaks["start_date"] <= W_end)
    ]


# ---------------------------------------------------------------------------
# Text cleaning (notebook 71)
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,6})\b")
CASHTAG_COUNT_RE = re.compile(r"\$[A-Za-z]{1,6}\b")
RT_PREFIX_RE = re.compile(r"^\s*RT\b")

# Dataset's known ticker universe (mjw/stock_market_tweets has exactly these 5). Matched
# literally (no trailing \b) so that tickers glued directly to a following word with no
# separator (e.g. "$AAPLputs", a common stock-twitter typo/shorthand) still get the $ sign
# removed -- CASHTAG_RE's \b requirement cannot match those since no word boundary exists
# between the ticker letters and the glued-on word.
KNOWN_TICKERS = ["TSLA", "AAPL", "AMZN", "GOOG", "MSFT"]
KNOWN_TICKER_RE = re.compile(r"\$(" + "|".join(KNOWN_TICKERS) + r")", re.IGNORECASE)


def strip_urls(text: str) -> str:
    return URL_RE.sub(" ", text)


def mask_mentions(text: str) -> str:
    """Replace @handle with a fixed placeholder (data protection: never keep raw handles)."""
    return MENTION_RE.sub("[MENTION]", text)


def normalize_cashtags(text: str) -> str:
    """$AAPL -> AAPL (keeps the letters, drops the $ sign).

    Two passes: known dataset tickers first (handles tickers glued to a following word with
    no separator, e.g. "$AAPLputs"), then the generic \\b-bounded pattern for any other
    cashtag (e.g. "$CLVS" mentioned inside a TSLA-labelled tweet). A residual share of
    cashtags (measured at ~1.3% on this dataset, mostly non-watchlist tickers glued to a
    following word, or tickers containing an underscore such as futures symbols "$CL_F")
    is not caught by either pass -- known, documented limitation, not silently hidden.
    """
    t = KNOWN_TICKER_RE.sub(lambda m: m.group(1).upper(), text)
    t = CASHTAG_RE.sub(lambda m: m.group(1).upper(), t)
    return t


def count_cashtags(text: str) -> int:
    return len(CASHTAG_COUNT_RE.findall(text))


def is_retweet(text: str) -> bool:
    return bool(RT_PREFIX_RE.match(str(text).strip()))


def token_count_no_url(text: str) -> int:
    return len(strip_urls(text).split())


def is_url_only_or_short(text: str, min_tokens: int = 5) -> bool:
    no_url = strip_urls(text).strip()
    if len(no_url) == 0:
        return True
    return len(no_url.split()) < min_tokens


def safe_langdetect(text: str) -> str:
    """Top-level (picklable) wrapper around langdetect.detect for multiprocessing.Pool."""
    from langdetect import detect

    try:
        return detect(text)
    except Exception:
        return "unk"


_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_WS_RE = re.compile(r"\s+")


def normalize_for_near_dup(text: str) -> str:
    """Lowercase, strip URLs/punctuation, collapse whitespace -- for exact near-dup matching
    on otherwise-identical tweets (e.g. same promo text, different trailing hashtag/emoji)."""
    t = strip_urls(text).lower()
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


# ---------------------------------------------------------------------------
# Spam / price-chatter heuristics (notebook 71)
# ---------------------------------------------------------------------------

# Heuristic keyword lists -- draft, not validated against a labelled spam set (RULE 6: all
# code here is a draft). Matched case-insensitively against the raw tweet body.
GIVEAWAY_PUMP_PATTERNS = [
    r"\bgiveaway\b",
    r"\bairdrop\b",
    r"\bretweet (and|to) (follow|win)\b",
    r"\bfollow (and|&) retweet\b",
    r"\bguaranteed (profit|return|win)\w*\b",
    r"\b100x\b",
    r"\bto the moon\b",
    r"\bpump\b",
    r"\bwhale alert\b",
    r"\blimited time offer\b",
    r"\blink in bio\b",
    r"\bdm me\b",
    r"\bjoin (our|my) (telegram|discord)\b",
    r"\bfree (stock )?pick\w*\b",
    r"\bdouble your money\b",
    r"\bsubscribe (now|for more)\b",
    r"\bclick (the )?link\b",
]
GIVEAWAY_PUMP_RE = re.compile("|".join(GIVEAWAY_PUMP_PATTERNS), re.IGNORECASE)

PRICE_CHATTER_PATTERNS = [
    r"\bcalls?\b",
    r"\bputs?\b",
    r"\bsupport\b",
    r"\bresistance\b",
    r"\bprice target\w*\b",
    r"\bbullish\b",
    r"\bbearish\b",
    r"\bbreakout\b",
    r"\bearnings\b",
    r"\bgap up\b",
    r"\bgap down\b",
]
PRICE_CHATTER_RE = re.compile("|".join(PRICE_CHATTER_PATTERNS), re.IGNORECASE)


def is_giveaway_pump(text: str) -> bool:
    return bool(GIVEAWAY_PUMP_RE.search(text))


def is_price_chatter(text: str) -> bool:
    return bool(PRICE_CHATTER_RE.search(text))

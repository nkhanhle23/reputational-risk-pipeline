# 70: Tweet Dataset Audit Report

## Dataset chosen

**`mjw/stock_market_tweets`** (Hugging Face), license **apache-2.0**.

## Why

Audited in the order specified. Only this candidate clears the gate (at least 3 overlap
firms and at least 40 news peaks inside the overlap window):

| Candidate | License | Overlap firms | Peaks in overlap | Gate pass |
|---|---|---|---|---|
| 1. Kaggle `h4t3h4k3rs/ticker-tweets-2018-2023` | not programmatically retrievable from kagglehub metadata; Kaggle dataset page is JS-rendered (not verified) | 3 | 17 | False |
| 2. HF `mjw/stock_market_tweets` | apache-2.0 | 4 | 98 | True |
| 3. HF `enryu43/twitter100m_tweets` | unstated | 0 (no ticker field) | 0 | False |

Candidate 1 fails on both thresholds (only TSLA has any in-window news peaks: 17, 1 firm).
Candidate 3 has no ticker or cashtag field (0 cashtag matches in a 50,000-tweet
stream sample) and an unstated license -- genuinely ambiguous standing for research use, and
would require a full alias-prefilter plus entity-linking pass just to find candidate mentions.

## Chosen dataset details

- Rows: 1,700,641
- Columns: ['Unnamed: 0', 'tweet_id', 'writer', 'post_date', 'body', 'comment_num', 'retweet_num', 'like_num', 'ticker_symbol']
- Date range: 2015-01-01 to 2019-12-31
- Rows per year: {2015: 237824, 2016: 231213, 2017: 241086, 2018: 475427, 2019: 515091}
- Firms (5): {'TSLA': 699704, 'AAPL': 527033, 'AMZN': 247800, 'GOOG': 157145, 'MSFT': 68959}
- Time-of-day: not present (date-only granularity, all rows at 00:00:00)
- Language mix (3000-tweet sample, langdetect, seed 42): en share = 0.9567 (short/cashtag-heavy tweets are known to be misclassified by langdetect, so this likely understates true English share)
- Duplicates: 0 duplicate `tweet_id` out of 1,700,641 rows
- Retweets: 13,584 rows (0.80%) start with "RT "
- Overlap firms F (tweet tickers present in classified news corpus): ['AMZN', 'GOOG', 'MSFT', 'TSLA']
- Overlap window W: 2015-01-01 to 2019-12-31
- News peaks inside F x W: 98 ({'GOOG': 41, 'AMZN': 25, 'MSFT': 16, 'TSLA': 16})
- Eligible firm-days (ticker in F, >=10 tweets/day): 6,932

## Gate

Required: >=3 overlap firms AND >=40 news peaks in overlap.
Actual: 4 firms, 98 peaks -> **PASS**.

## Data protection note

No raw tweet text or writer handles appear in this report, in the source notebook's cell
outputs, or anywhere else committed to git (`data/` is gitignored at the repo root, which
also covers `notebooks/data/00_raw_tweets/`).

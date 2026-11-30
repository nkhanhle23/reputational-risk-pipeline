# HF Dataset Candidate Audit (candidates 2 and 3)

Candidate 1 (Kaggle `h4t3h4k3rs/ticker-tweets-2018-2023`) not audited here -- blocked on missing Kaggle credentials, handled separately.

## Candidate 2: `mjw/stock_market_tweets`

- Source file: single CSV `stock_market_tweets.csv`, 300,223,397 bytes (~0.30 GB) on HF hub.
- License (HF card_data tag): `apache-2.0`. Clear, unambiguous, research use permitted.
- Schema (9 columns): `Unnamed: 0` (int, row index), `tweet_id` (int64, unique, 0 duplicates across all 1,700,641 rows), `writer` (object, user handle -- must be dropped at load per data-protection rule), `post_date` (object, `YYYY-MM-DD`, daily granularity only, no time-of-day), `body` (object, tweet text), `comment_num`/`retweet_num`/`like_num` (int64, engagement counts on the tweet, not retweet/favorite flags of the tweet itself), `ticker_symbol` (object, native ticker field).
- Row count: 1,700,641 (matches the ~1.7M claimed in the user's prompt). All `tweet_id` unique (no exact duplicate rows).
- Date range: 2015-01-01 to 2019-12-31 inclusive. Rows per year: 2015=237,824; 2016=231,213; 2017=241,086; 2018=475,427; 2019=515,091.
- Firms (exactly 5, matches prompt): TSLA=699,704; AAPL=527,033; AMZN=247,800; GOOG=157,145; MSFT=68,959.
- Retweets: no boolean/flag field; `body.str.startswith('RT ')` matches only 13,558 rows (0.80%), so this corpus looks pre-filtered or naturally low-RT already -- still worth the notebook-71 retweet drop step for completeness.
- Language: no `lang` field. Proxy check (mean ASCII-character ratio on 5,000-row sample) = 0.998, consistent with overwhelmingly English/Latin-script text. Token length (split on whitespace) on same sample: mean 19.5, median 17, min 1, max 59 -- the under-5-token filter in notebook 71 will have real effect at the low end.
- Cashtags: present and is literally the join key already (`ticker_symbol` column), plus `$AAPL`-style cashtags also appear inline in `body` text (see example rows, not reproduced here per data-protection rule).
- No gating/auth needed to download (public, Apache-2.0, no HF login configured and none required).

### Overlap with existing news peaks (`notebooks/results/phase_iii/all_peaks_loose_threshold.parquet`, 1,774 rows total, confirmed)
- News `ticker` values include non-US codes too (e.g. Japanese TSE numeric codes like `2587`, `4901`), confirming this is a global MSCI-style universe, not US-only.
- Of the 5 mjw tickers, **AAPL is entirely absent from the news peaks ticker list** (0 rows, and no `company_name` containing "Apple" either) -- Apple generated no detected peaks in the existing pipeline (or was never in its covered universe; the codebase-audit fork is the authority on why). GOOG appears only as `GOOG` / "ALPHABET INC CLASS C" -- no `GOOGL` rows, so no dual-class collision to resolve for this ticker in the peaks table itself (flagging in case the codebase audit finds GOOG/GOOGL duplication further upstream, e.g. in `full_dataset_labeled.parquet` before entity resolution).
- Overlap firms with at least one peak: **AMZN (74), GOOG (122), MSFT (59), TSLA (34)** = 289 peaks total across all dates (2008-10-28 to 2024-11-07 for these 4 tickers).
- Restricting to the tweet dataset's actual window (2015-01-01 to 2019-12-31): **98 peaks** across these same 4 firms (AMZN=25, GOOG=41, MSFT=16, TSLA=16).
- This clears the notebook-70 gate (>=3 firms, >=40 peaks in overlap) comfortably using only firm/date overlap, before any time-of-day or tweet-volume filtering is applied.

### Feasibility
- Already fully downloaded during this audit (full CSV, 1.7M rows) in under a minute on this network -- a full run on this dataset is cheap, no sampling/streaming needed.

## Candidate 3: `enryu43/twitter100m_tweets`

- Source: 41 parquet shards, 9,614,697,163 bytes (~9.6 GB) total, 88,084,332 rows per the repo's own `dataset_info` card (`num_examples`).
- License: **not stated at all** -- no `license` tag in card_data, no license text in the one-paragraph README (which only links to a Medium blog post and a Zenodo DOI). Per the user's rule ("skip any dataset whose license or terms forbid research use"), this doesn't explicitly forbid research use, but it gives no permission either -- genuinely ambiguous, weaker footing than Apache-2.0.
- Schema (8 columns): `user` (object, handle -- must drop), `id` (int64), `tweet` (object, text), `replies`/`retweets`/`likes`/`quotes` (int64, engagement counts), `date` (object, ISO8601 with timezone, full timestamp incl. time-of-day, unlike candidate 2).
- No ticker, cashtag, or company field of any kind in the schema.
- Audited one shard (shard 0, 2,148,399 rows) in full plus the date range of the last shard (shard 40, 2,148,398 rows): shards are **not** date-partitioned -- shard 0 spans 2022-09 to 2023-03 in its first 3 rows sampled, shard 40 spans 2007-03-26 to 2023-04-20 full range. Shards look to be split by user/account, not chronologically, so reaching a specific historical window (e.g. matching the news corpus's older dates) requires scanning broadly across shards rather than reading a prefix.
- Content: sampled shard 0 looks dominated by generic marketing/B2B tweets, not finance-specific.
- Cashtag presence: **0 of 50,000** sampled tweets (shard 0) matched a cashtag pattern (`\$[A-Z]{1,5}\b`). Company-name mentions (plain-text, case-insensitive) in the same 50k sample: Apple=145, Amazon=112, Google=121, Microsoft=31, Tesla=18 -- thin, and plain-text mentions need the full notebook-15 entity-linking pipeline (alias prefilter first per the user's rule, since there's no ticker field) to even become usable, with no guarantee most are about the company (e.g. "apple" the fruit, common surnames).
- Streaming a 2M-row sample is feasible (one shard download ~230MB, seconds on this network) but a 2M-row sample drawn from one or two shards is not a random sample of the full 88M (shards aren't shuffled by date, and apparently not obviously by anything date-correlated either, so sampling bias risk is real without deliberately sampling across many/all shards).

## Bottom line (factual, no recommendation beyond audit facts)
- Candidate 2 (`mjw/stock_market_tweets`): clean Apache-2.0 license, native ticker key, confirmed 1.7M rows / 5 firms / 2015-2019, and already clears the notebook-70 overlap gate (4 overlapping firms, 98 in-window peaks) using only metadata already on disk.
- Candidate 3 (`enryu43/twitter100m_tweets`): license unstated (ambiguous), no ticker/cashtag field at all, zero cashtags observed in a 50k sample, requires full alias-prefilter + entity-linking pipeline just to find any candidate mentions, and shards are not date-ordered so building a clean windowed sample is more work than a simple `.take(2_000_000)`.

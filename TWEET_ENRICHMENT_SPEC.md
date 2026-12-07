# Tweet Enrichment: Existing Pipeline Spec (read-only audit)

Audited on branch `tweets-enrichment`, read-only. All paths below are relative to
`notebooks/` (that is the cwd every existing notebook assumes -- see "Path
conventions" at the bottom; it is NOT the repo root) unless marked absolute.

## 1. Entity linking (`15_link_entity_to_data_cleaned.ipynb`)

Pipeline: BERT-NER extraction -> commercial-entity filter -> instrument filter ->
fuzzy match (RapidFuzz) -> semantic context validation (BGE-M3) -> alias map.

- NER model: `dbmdz/bert-large-cased-finetuned-conll03-english`, `aggregation_strategy="simple"`, min_score=0.85, entity_group=='ORG'.
- Bi-encoder for context validation: `BAAI/bge-m3` (`SentenceTransformer('BAAI/bge-m3')`) -- **same model family as Stage 1's embedding model**, but this is a separate `bi_encoder` instance used only for entity-context cosine similarity, not for Stage 1 classification scores.
- MSCI source file: `data/00_raw/msci_world.csv` (Bloomberg/iShares export, `skiprows=7, sep=';', decimal=','`). **Tickers are plain exchange tickers** (`NVDA`, `AAPL`, `GOOGL`, `GOOG`, `META`, ...), not Bloomberg composite tickers -- this is the exact `ticker` key used everywhere downstream (peaks, classification merges, event study).
- Dual share classes are **NOT merged** anywhere in this pipeline: `GOOGL` ("ALPHABET INC CLASS A") and `GOOG` ("ALPHABET INC CLASS C") are two separate rows/tickers in `msci_world.csv`, each independently linked and treated as a distinct company-ticker throughout (also independently in `all_peaks_loose_threshold.parquet`: both appear as distinct tickers). **This means notebook 72's requirement to "merge dual share classes such as GOOG and GOOGL" has no existing precedent to follow -- this is new logic the prompt is asking you to add, only for the tweet side.** The existing `FUZZY_ALIAS_MAP` only has rebrand aliases (Google->Alphabet, Facebook->Meta, British Petroleum->BP, etc.), not share-class merges.
- Core functions (signatures, in notebook 15):
  - `is_commercial_entity(entity_text: str) -> bool` -- keyword-blacklist filter (gov/non-profit/sports/local-business).
  - `is_valid_organization_entity(entity_text: str, start_pos: int, text: str) -> bool` -- NER post-processing (single-word blacklist, sentence-starter filter, gov acronyms, 2+ word requirement unless ALLCAPS >=3 chars or TitleCase >=4 chars).
  - `extract_entities_with_context(text, nlp, context_window=50, min_score=0.85, filter_non_commercial=True) -> List[Dict]` -- returns `{entity, context, sentence, start, end, score}`.
  - `clean_name(name) -> str` -- lowercases, strips punctuation/possessives, removes a fixed `REMOVAL_LIST` of corporate suffixes/stopwords (inc/corp/ltd/plc/group/holdings/class a/class b/... /"and"/"the"/"of").
  - `is_equity_instrument(ticker, asset_class, name) -> bool` -- instrument filter (asset_class must be equity/equity fund/stock; excludes CASH/TREASURY/DERIVATIVE/INDEX names unless financial-company keywords present).
  - `compute_context_similarity(entity_context, company_sector, bi_encoder, wiki_description=None, wiki_industry=None) -> float` -- cosine similarity between entity sentence and company description (WikiData description if available, else a hardcoded per-sector template string) -- **this is the function to reuse for notebook 72's false-positive context check**, needs `wiki_description`/`wiki_industry` or sector fallback.
  - `is_likely_common_word(entity_text) -> bool` -- small hardcoded core set (sun/moon/star/news/times/...).
  - `match_org_with_context_validation(org, entity_context, name_lookup, name_list, bi_encoder, min_fuzzy_score=85) -> dict` -- adaptive thresholds: proper nouns need fuzzy>=85 + keyword-subset validation; common words need fuzzy>=90 AND context_similarity>=0.5 AND keyword-subset validation. Returns `status` in {MATCH, DISCARD, UNCERTAIN} plus `ticker`, `name`, `sector`, `location`, `fuzzy_score`, `context_similarity`.
  - `link_entities_improved_hybrid(article_text, article_metadata, nlp_bert, name_lookup, name_list, bi_encoder) -> List[Dict]` -- full pipeline entry point, one article at a time. Output dict includes `ticker`, `company_name`, `sector`, `match_score`, `match_method`, `fuzzy_score`, `context_similarity`, `is_keyword_validated`.
- `name_lookup`/`name_list` built by `prepare_fuzzy_lookup_structures(msci_df)` over **equity-filtered** MSCI rows (`msci_equities_only`, 1,347 companies after filtering ~35 non-equity instruments from 1,382 raw rows... note: current `msci_world.csv` on disk has 1,382 data rows total, not the 1,356 "Number of Securities" header count -- header is stale/approximate, use the actual filtered row count at runtime).
- WikiData enrichment (`enrich_msci_with_knowledge_base`, SPARQL bulk download) is optional context for `compute_context_similarity`; if `wiki_description` is None it falls back to one of 11 hardcoded sector-template strings (`sector_descriptions` dict in cell 25) -- this fallback path is what you'll likely use for tweets since there is no obvious new WikiData work needed.
- Validated precision on 200-sample manual review: **96.0%** (192/200).
- Known false-positive pattern that matters for notebook 72's own FP estimate: ambiguous abbreviations (Reuters->Thomson Reuters), partial names (United->UPS), generic words (Standard->Standard Chartered) -- all had fuzzy_score=100 but context_similarity<0.30.
- Output/processing function `process_articles_full_dataset(...)` has checkpoint/resume (`batch_size`, `resume=True`, keyed by `article_id`); good pattern to mirror for chunked/resumable tweet processing (RULE 3).

## 2. Stage 1 classification (`23_full_dataset_classification.ipynb`)

- Model: `BAAI/bge-m3` via `SentenceTransformer`.
- Input: `data/01_preprocessed/sentences_entity_linked_cleaned.parquet` (per-**sentence** rows with `article_id`, `text`) -- **classification operates on sentences, then aggregates to article level**, not on raw article text directly. For tweets (one tweet = one "sentence"), this aggregation step collapses to a no-op (k_sentences effectively 1, one row per tweet).
- `KEYWORD_DICTIONARY_PATH = 'results/phase i/13_final_dictionary_v4.csv'` -- **confirmed exact path and literal space in "phase i"**. File exists at `notebooks/results/phase i/13_final_dictionary_v4.csv` (42,348 bytes). Columns: `category`, `keyword` (grouped via `.groupby('category')['keyword'].apply(list)`).
- Categories (7, exact strings used as dict/column keys): `Governance`, `Personnel`, `Products`, `IT/Data`, `Processes`, `Legal`, `Communication`.
- Tiers (exact, from notebook constants):
  - `TIER_1 = ['Governance', 'Personnel']`
  - `TIER_2 = ['Products', 'IT/Data', 'Processes']`
  - `TIER_3 = ['Communication', 'Legal']`
  - Matches the prompt's "T1 Governance and Personnel, T2 Products/IT-Data/Processes, T3 Legal and Communication" exactly (order within T3 swapped in the prompt's prose, same set).
- Parameters confirmed exact: `BEST_K_KEYWORDS = 6`, `BEST_K_SENTENCES = 2`, `BEST_AMBIGUITY_DELTA = 0.01`, `CONFIDENCE_THRESHOLD = 0.40`.
- **Important nuance on "no detection threshold" claim**: the 0.40 confidence threshold IS applied in this notebook -- articles with `top_score < 0.40` are relabeled `'No Event'` and **dropped from `full_dataset_labeled.parquet`** (that file has 18,928 rows, zero of which are `'No Event'` -- confirmed, `predicted_category` value_counts shows only the 7 real categories). The prompt's "No detection threshold: every linked article is classified" refers to the **entity-linking** stage (every entity-linked article proceeds into Stage 1 scoring, nothing is dropped before classification) -- it is NOT claiming Stage 1's 0.40 "No Event" filter doesn't exist. This matters because notebook 73 explicitly says "do not apply my 0.40 news threshold" for tweets, i.e. the user already knows about this threshold and wants it *skipped* for tweets, not that it doesn't exist for news. No contradiction, just a terminology trap -- do not assume "every linked article is classified" means "every article gets a category label with no filtering."
- Core computation, exact method (needed to reproduce for RULE 1a regression guard and for the tweet classifier in notebook 73):
  1. Normalize sentence embeddings (`util.normalize_embeddings`).
  2. For each category: `util.semantic_search(sentence_embeds_norm, keyword_embeds_norm, top_k=min(k_keywords, n_keywords), score_function=util.dot_score)`, then average the top-k keyword hit scores per sentence (hits with score<=0 excluded; 0.0 if none).
  3. Aggregate sentence scores to article level: for each `article_id`, per category take `nlargest(k_sentences, cat)[cat].mean()` over that article's sentence rows.
  4. Pick `top_category`/`second_category` by sorted score; `score_delta = top - second`; if `score_delta < ambiguity_delta` -> ambiguous -> resolve via tier hierarchy (first category found scanning TIER_1 then TIER_2 then TIER_3 among all categories within `ambiguity_delta` of the top score); else predicted_category = top_category.
  5. Apply `CONFIDENCE_THRESHOLD`: `top_score < 0.40` -> `'No Event'` (excluded from this notebook's saved output, but the score columns are still computed -- for tweets, RULE says skip this step entirely and just report the score distribution).
- Embedding caches: `SENTENCE_EMBEDDINGS_CACHE = 'embeddings/sentence_embeddings_v4.pt'`, `KEYWORD_EMBEDDINGS_CACHE = 'embeddings/keyword_embeddings_v4.pt'` -- **these are literal strings in the notebook, relative to whatever cwd the notebook was last run from. See "Path conventions" below -- they resolve to the top-level `../embeddings/` dir relative to `notebooks/`, not a `notebooks/embeddings/` dir (which does not exist).**
- `embeddings/keyword_embeddings_v4.pt` **confirmed exists** at `/home/le/reputational-risk-pipeline/embeddings/keyword_embeddings_v4.pt` (4,545,927 bytes, repo-root-relative). Also present: `_relaxed`/`_strict` variants (not used by notebook 23 -- ignore them) and a 655MB `sentence_embeddings_v4.pt` (do not reload/regenerate this for tweets, it's news-sentence-specific; tweets need their own sentence embeddings generated fresh, cached separately e.g. under `results/phase_vi_tweets/`).
- `keyword_embeddings_dict` format: `torch.load` returns `Dict[str, Tensor]` keyed by category name, one tensor of keyword embeddings per category (`model.encode(keyword_list, convert_to_tensor=True)`).

## 3. Stage 2 + peak detection (`30_organization_emotion_profiles.ipynb` = prompt's "notebook 60")

- Emotion model: `j-hartmann/emotion-english-distilroberta-base`, `transformers.pipeline("text-classification", ..., return_all_scores=True)`, batch_size=256 (GPU) / 32 (CPU), `truncation=True, max_length=512`.
- `EMOTIONS = ['anger','fear','sadness','disgust','joy','neutral','surprise']` (all 7, confirmed).
- Aggregation: article-level emotion probabilities -> group by `(ticker, date)` -> `.agg({'article_id':'count', **{e:'mean' for e in EMOTIONS}})` -> firm-day mean (confirmed "firm-day mean").
- Rolling z-score, **exact code** (per ticker, chronological):
  ```python
  rm = cdf[emotion].rolling(10, min_periods=1).mean()
  rs = cdf[emotion].rolling(10, min_periods=1).std()
  cdf[f'{emotion}_z'] = np.where((rs > 0) & (~np.isnan(rs)), (cdf[emotion] - rm) / rs, 0)
  ```
  Window=10, `min_periods=1`, pandas `.rolling()` is inclusive of the current observation by default (confirmed matches prompt's "rolling window of 10 observations, min_periods=1, includes current"). z forced to 0 (not NaN) when std is 0 or undefined (e.g. first obs).
- `detect_peaks(df, z_threshold, min_days, emotion_cols=['anger','sadness','fear','disgust'])` -- **exact function, reusable almost verbatim for `src/peak_utils.py`**:
  ```python
  def detect_peaks(df, z_threshold, min_days, emotion_cols=EMOTION_COLS):
      peaks = []
      for ticker in df['ticker'].unique():
          cdf = df[df['ticker'] == ticker].sort_values('date').copy()
          cdf['is_elevated'] = False
          for emotion in emotion_cols:
              cdf['is_elevated'] |= (cdf[f'{emotion}_z'] > z_threshold)
          cdf['period_id'] = (cdf['is_elevated'] != cdf['is_elevated'].shift()).cumsum()
          for period_id, period_df in cdf.groupby('period_id'):
              if period_df['is_elevated'].iloc[0] and len(period_df) >= min_days:
                  # emits one peak row per contiguous elevated run >= min_days
                  ...
      return pd.DataFrame(peaks)
  ```
  Applied with `z_threshold=1.5, min_days=2` ("loose threshold") -> `LOOSE_Z_THRESHOLD`/`LOOSE_MIN_DAYS`. Matches prompt exactly ("z > 1.5 ... for at least 2 consecutive observations").
- **Peak count confirmed**: `all_peaks_loose_threshold.parquet` has **exactly 1,774 rows**, 270 unique tickers, date range 2008-02-15 to 2024-12-24. Columns: `peak_id, ticker, start_date, end_date, duration_days, max_anger_z, max_sadness_z, max_fear_z, max_disgust_z, mean_anger_z, mean_sadness_z, mean_fear_z, mean_disgust_z, max_z, dominant_emotion, total_articles, company_name, total_articles_in_dataset, category_evolution, primary_category`.
- `full_dataset_labeled.parquet` confirmed: **18,928 rows**, columns `article_id, predicted_category, is_ambiguous, ambiguous_categories, top_score, second_score, score_delta, Communication, Governance, IT/Data, Legal, Personnel, Processes, Products` (bare category names as score columns, 0-1 floats). `predicted_category` distribution: Governance 5186, Communication 4175, IT/Data 2385, Products 2172, Personnel 1997, Legal 1796, Processes 1217 (sums to 18,928; confirms "No Event" rows are absent from this file).
- Firm identity key throughout Stage 2/3 is **`ticker`** (not org name) -- confirms what notebook 70 needs to compute overlap against tweets.
- Upstream chain feeding notebook 30: `full_dataset_labeled.parquet` (Stage 1 scores) is joined to `data/01_preprocessed/entity_matches_cleaned.parquet` (article->ticker map, **this is the canonical post-cleaning entity-link table**, different from notebook 15's raw `articles_linked_improved_full.parquet` -- there's a cleaning step between 15 and this that isn't one of the "read first" notebooks; treat `entity_matches_cleaned.parquet` + `sentences_entity_linked_cleaned.parquet` as the two ground-truth inputs for reproducing Stage 1/2, not notebook 15's raw output directly) joined to `data/01_preprocessed/sentences_entity_linked_cleaned.parquet` (reconstructs article text by `' '.join` of its sentences, `published_date` taken as `.first()`).

## 4. Stage 3 (`src/event_study_utils.py`, `src/earnings_dates.py`, inline in `31_event_study.ipynb`)

- `event_window_stats(firm_rets, market_rets, trading_cal, ref_date, a, b, anchor='ffill', est_start=-210, est_end=-11)` -- full market-model CAR/SCAR computation for one event. `a, b` are trading-day offsets from the anchored ref_date (e.g. `a=-1, b=5` for CAR[-1,+5]).
- `MIN_EST_OBS = 50` (module constant) -- confirmed matches "at least 50 estimation observations."
- `estimate_market_model(firm_rets, market_rets, est_start, est_end)` -- OLS market model (`scipy.stats.linregress`), returns `None` if `len(y) < MIN_EST_OBS`.
- `bmp_test(scar_values)` -- Boehmer/Musumeci/Poulsen cross-sectional t-test, **one-sided H1: mean SCAR < 0**, in `src/event_study_utils.py`. Returns `(t_stat, p_value)`.
- **Wilcoxon test is NOT in `src/event_study_utils.py`** -- it's called inline in `31_event_study.ipynb` as plain `scipy.stats.wilcoxon(car_clean, alternative='less')` (requires `len(car_clean) >= 10`, else NaN in that notebook's convention). Note: Wilcoxon is applied to `car` (CAR, not SCAR); BMP is applied to `scar` (SCAR). Both are one-sided, H1: mean/median < 0. For your new `77_tweets_event_study.ipynb` you'll need to import `event_study_utils` for CAR/SCAR/BMP and write your own one-line Wilcoxon call (`from scipy import stats; stats.wilcoxon(car.dropna(), alternative='less')`) since there's no existing `src/` wrapper for it.
- `cluster_robust_mean_test_fast(values, clusters)` in `event_study_utils.py` is a fast firm-clustered one-sample t-test -- directly reusable for the prompt's "block bootstrap by firm-quarter" / "firm-clustered p only with at least 20 firms" requirement in notebook 77, though it clusters by whatever `clusters` array you pass (pass firm-quarter keys instead of firm if you want that granularity, or firm id for the "at least 20 firms" clustered-p rule).
- `src/earnings_dates.py`: `classify_coverage`/`nearest_gap_days`/`classify_reaction_day` give `'no_data'|'covered'|'gap'` earnings coverage per event and the nearest earnings-date gap in days on each side, using `yfinance.Ticker.get_earnings_dates()`. **`earn_pm5`-equivalent**: not a literal existing flag, but `nearest_gap_days(event_date, earnings_dates_sorted)` returning `days_before`/`days_after` <= 5 is exactly the primitive needed to build an `earn_pm5` boolean flag for notebook 76 (`(days_before <= 5) or (days_after <= 5)`).
- Event study sample size caveat: the **full event-study working sample in `31_event_study.ipynb` is 1,123 peaks across 198 firms**, not 1,774 -- because of additional filters (ticker->yfinance mapping, price-data availability, event-window-fully-observed requirement, `n_est >= MIN_EST_OBS`). The 1,774 regression guard (RULE 1b) is specifically about the **peak-detection step's output** (`detect_peaks` on the daily z-score panel), not the event-study-ready subsample -- don't confuse the two when writing the regression-guard check.

## 5 & 6. Schemas and firm/date coverage (verified via pandas, read-only)

**`notebooks/results/phase_iii/all_peaks_loose_threshold.parquet`**: 1,774 rows (matches prompt claim exactly). See column list and dtypes in section 3 above. Firm key: `ticker` (270 unique). Date range: `start_date` min 2008-02-15, `end_date` max 2024-12-24.

**`notebooks/results/full_dataset_classification/full_dataset_labeled.parquet`**: 18,928 rows. See column list in section 3. This file is at **article** granularity (`article_id`), not firm-day -- it has no `ticker` column itself; ticker comes from joining `entity_matches_cleaned.parquet` on `article_id` (one article can map to multiple tickers, one-to-many).

`results/final_labeled_dataset.parquet` referenced in the prompt **does not exist anywhere in the repo** (confirmed via filesystem search) -- per your instruction to the user, this was already flagged and skipped; only `full_dataset_labeled.parquet` and `all_peaks_loose_threshold.parquet` need to be schema-matched, and both are confirmed present with the above schemas.

## 7. Dictionary file (`results/phase i/13_final_dictionary_v4.csv`)

Exists at `notebooks/results/phase i/13_final_dictionary_v4.csv` (42,348 bytes) -- **note the literal space in the directory name "phase i"** (sibling dirs are `phase ii`, `phase_iii`, `phase_iv`, `phase_v_keyword_terms` -- inconsistent naming convention across phases, "phase i"/"phase ii" use a space, "phase_iii" onward use underscore -- watch this when writing paths). Two columns: `category`, `keyword`. Row = one (category, keyword) pair; grouped into per-category keyword lists for embedding.

## 8. Keyword embeddings cache

`embeddings/keyword_embeddings_v4.pt` confirmed to exist at the **repo-root-relative** path `/home/le/reputational-risk-pipeline/embeddings/keyword_embeddings_v4.pt` (4,545,927 bytes). From a notebook running with cwd=`notebooks/`, the correct relative reference is `../embeddings/keyword_embeddings_v4.pt`, NOT the bare `embeddings/keyword_embeddings_v4.pt` string literally found in notebook 23's source (see Path Conventions below for why that string still "worked" historically).

## 9. Regression guard reproduction paths (RULE 1)

**(a) Category columns of `full_dataset_labeled.parquet` on 200 random news articles (max abs diff < 1e-4):**
Minimal reproducible path: load `data/01_preprocessed/sentences_entity_linked_cleaned.parquet` (sentence-level text, needs `article_id`), load `BAAI/bge-m3`, load keyword dictionary from `results/phase i/13_final_dictionary_v4.csv`, load (or regenerate) `../embeddings/keyword_embeddings_v4.pt` keyed by category, run the exact 5-step scoring method from section 2 (semantic_search top-6 keywords -> top-2 sentences per article -> tier-hierarchy ambiguity resolution at delta=0.01) to reproduce the 7 bare-name score columns (`Communication`, `Governance`, `IT/Data`, `Legal`, `Personnel`, `Processes`, `Products`) and `predicted_category`/`top_score`/`second_score`/`score_delta`/`is_ambiguous` for a 200-article random sample, then compare to the corresponding rows in `full_dataset_labeled.parquet`. No hidden state beyond the two caches (`sentence_embeddings_v4.pt` not strictly needed if you re-encode the 200 sampled sentences fresh -- but must use the exact same `SentenceTransformer('BAAI/bge-m3')` call with no extra preprocessing: the notebook does **no text cleaning** beyond `.astype(str)` before encoding, i.e. raw sentence text goes straight into `model.encode`). One nuance: `full_dataset_labeled.parquet` already excludes "No Event" rows, so any of your 200 random articles that would score `top_score < 0.40` simply won't exist in that file -- sample only `article_id`s that ARE present in `full_dataset_labeled.parquet` to avoid false guard failures.

**(b) Exactly 1,774 peaks from the news daily z-scores:**
Minimal reproducible path: load `notebooks/results/phase_iii/organization_daily_emotions_v2.parquet` (firm-day emotion means, already computed -- this is the direct precursor, no need to re-run the emotion classifier), compute the rolling z-score exactly as in section 3 (window=10, min_periods=1, `np.where((rs>0)&(~np.isnan(rs)), (x-rm)/rs, 0)`) per ticker, then run `detect_peaks(df_with_z, z_threshold=1.5, min_days=2)` verbatim (reproduced in full in section 3) and assert `len(result) == 1774`. No hidden state -- this is a clean, deterministic, ~10-line reproduction once you have `organization_daily_emotions_v2.parquet` (confirmed present at that path, 1,143,711 bytes).

## Path conventions (critical for notebooks 70-77)

All five "read first" notebooks (00-34 range) assume **cwd = `notebooks/`** -- every relative path (`data/...`, `results/...`) resolves correctly only from inside that directory (confirmed: `notebooks/data/`, `notebooks/results/` exist; no top-level `data/` or `results/` exist in the repo root). **Exception**: the top-level `embeddings/` directory (containing `keyword_embeddings_v4.pt`, `sentence_embeddings_v4.pt`, etc.) lives at the **repo root**, not inside `notebooks/` -- yet notebook 23's own source literally reads it as the bare relative string `'embeddings/keyword_embeddings_v4.pt'`. This only "worked" historically if that notebook was actually executed with cwd = repo root at some point (plausible given the layout looks like a later `data/`+`results/` reorg moved those two directories under `notebooks/` but left `embeddings/` in place) -- **there is no cwd under which both path sets are simultaneously correct as literally written**. Recommendation for notebooks 70-77: put them in `notebooks/` (to match all five reference notebooks for `data/`, `results/`, and `results/phase i/...` style paths) and reference the keyword-embedding cache explicitly as `../embeddings/keyword_embeddings_v4.pt` (repo-root `embeddings/`). Per the prompt's own naming ("outputs in `data/00_raw_tweets/`, `data/01_preprocessed_tweets/`, `results/phase_vi_tweets/`"), these new directories should be created under `notebooks/data/...` and `notebooks/results/...` to match the existing convention -- NOT at repo root.

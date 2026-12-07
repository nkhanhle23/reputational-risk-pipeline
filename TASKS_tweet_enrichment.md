# Tweet Enrichment Task List

Branch: `tweets-enrichment`. Do not commit `data/` or `results/` per data protection rule.

## Phase 0: Setup and audit
- [x] Locate project folder, map notebook/file names to user's prompt (confirmed with user)
- [x] Create `tweets-enrichment` branch
- [ ] Audit Stage 1/2/3 code for exact reusable parameters and functions (fork running -> `TWEET_ENRICHMENT_SPEC.md`)
- [ ] Verify regression guards are reproducible (1,774 peaks; category columns match on 200 articles)
- [ ] Audit HF dataset candidates 2 (mjw/stock_market_tweets) and 3 (enryu43/twitter100m_tweets, 2M streamed sample)
- [ ] Audit Kaggle candidate 1 (h4t3h4k3rs/ticker-tweets-2018-2023) -- BLOCKED on user supplying KAGGLE_USERNAME/KAGGLE_KEY env vars
- [ ] Pick dataset per the rule (most eligible firm-days; ties go to clearer license; skip if license forbids research use)

## Phase 1: Notebooks (new files only)
- [x] `70_tweets_dataset_audit.ipynb` + `70_audit_REPORT.md` -- GATE PASSED (4 firms, 98 peaks). Chose mjw/stock_market_tweets.
- [x] `71_tweets_clean_filter.ipynb` + `filtering_log_tweets.json` -- 1,700,641 raw -> 1,568,131 cleaned
- [ ] `72_tweets_entity_linking.ipynb` -- RUNNING in background (~50 min): FP rate 17.2% at threshold 0.30 (user approved), applying filter to full 1.57M dataset + GOOG/GOOGL dual-class merge
- [x] `73_tweets_classification.ipynb` -- DONE. RULE 1a guard PASSED (max abs diff 1.8e-7). 1,305,987 tweets classified. Found+fixed a precision bug: iterrows() on numeric-only (tweet_id+scores) frame silently upcasts 18-19 digit tweet_id to float64, colliding distinct ids.
- [x] `74_tweets_emotion_profiles.ipynb` + FREEZE_params.json -- DONE. RULE 1b guard PASSED. 8,532 primary firm-days (>=10 tweets). Fixed a check-cell bug (Series.between() returns False not NaN for NaN input, so fillna(0) was a no-op and wrongly failed on variant B's expected burn-in NaNs).
- [x] `75_combined_peaks.ipynb` -- DONE. 98 news peaks, 416 tweet peaks (F x W, post burn-in). C3: 82 both / 16 news_only / 334 tweet_only. Median onset_lead_days=-1 (tweets lead). category_agree=52.4%. C1=405, C2=385 peaks (sanity-consistent with C3).
- [x] `76_peak_comparison_validation.ipynb` -- DONE. R1=True (0.847 vs placebo 0.786), R2=False (tweet_only 23.3% vs news_only 68.75% reputational-event rate, gap 45pp >> 10pp tolerance), R3=False (median lead -1, p=0.85 ns). VERDICT: Echo only. Price-chatter re-run not triggered (5.99% tweet_only peaks are price-move days, well under 50%). CORRECTION: earlier notes said 'tweets lead news' based on median onset_lead_days=-1 -- that was a sign-convention error; -1 actually means NEWS leads by 1 day on net (not significant either way).
- [x] `77_tweets_event_study.ipynb` -- DONE. Gate FAILED (news_only=16 < 30 minimum; both=82, tweet_only=334 OK). Wrote descriptive table only, no CAR/BMP/Wilcoxon computed, per spec.

## Phase 2: Finish
- [x] `results/phase_vi_tweets/SUMMARY.md` -- DONE (written to disk, NOT committed per RULE 4 -- results/ stays local)

## Notes / decisions log
- "Codes folder" = `/home/le/reputational-risk-pipeline` (confirmed with user)
- Prompt's `60_organization_emotion_profiles.ipynb` = actual `30_organization_emotion_profiles.ipynb` (confirmed with user)
- `results/final_labeled_dataset.parquet` does not exist anywhere; skipped (schema-only reference)
- No `PLAN_tweet_enrichment.md` exists; following prompt alone
- GPUs available: 2x NVIDIA A40 (46GB each)
- No Kaggle credentials in env; no HF token needed for public repos
- Pre-existing unrelated uncommitted work on branch (31_1_earnings_confounding.ipynb modified, several untracked notebooks) -- not ours, will not be committed by us

## Background agents
- Fork `ae8a374dddef52ee4`: codebase spec audit -> TWEET_ENRICHMENT_SPEC.md (running)
- Fork `adad2eacad53f6d32`: HF dataset audit (candidates 2,3) -> TWEET_DATASET_AUDIT_HF.md (running)

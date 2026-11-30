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
- [ ] `70_tweets_dataset_audit.ipynb` + `70_audit_REPORT.md` -- GATE: >=3 firms and >=40 news peaks in overlap, else stop
- [ ] `71_tweets_clean_filter.ipynb` + `filtering_log_tweets.json`
- [ ] `72_tweets_entity_linking.ipynb`
- [ ] `73_tweets_classification.ipynb`
- [ ] `74_tweets_emotion_profiles.ipynb` + `results/phase_vi_tweets/FREEZE_params.json` (sha256, freezes params for 75-77)
- [ ] `75_combined_peaks.ipynb`
- [ ] `76_peak_comparison_validation.ipynb` (includes `handread_tweet_peaks.csv`, blind LLM labelling pass)
- [ ] `77_tweets_event_study.ipynb` (only if >=30 peaks/group, else descriptive table + stop)

## Phase 2: Finish
- [ ] `results/phase_vi_tweets/SUMMARY.md`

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

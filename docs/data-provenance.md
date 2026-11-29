# Where the v0.0.5 build's data starts

The owner's decision for the from-scratch build (2026-10-22): **"Start from the raw clips on disk."** Two of the three sets cannot be re-selected by download:

![The three sets and where each comes from](images/data-sets.svg)

- **yue 22.0**: the Common Voice 22.0 pool selected from is no longer held, so the v0.0.5 build's own selection (its 55,668 selected clips, `audio/` + `transcripts.tsv`, made with the register filter on) is given as `LANG_SELECTED_DIR` (on the tag `v0.0.5`; this branch refuses a language selection recorded with the filter); ingest with edge-silence trimming at a 4.0 s floor should give v0.0.1's 33,104 (a 40-row sample of v0.0.1's set matches the trimmed decode, not the untrimmed one; the full count has not been re-run).
- **the donor's 343 clips**: they came from an earlier `yue` release whose number was not recorded. From 22.0 the donor has 777 clips, 338 of the 343 among them, so a re-selection would be a different speaker set. The v0.0.5 build's selected 348 clips are given as `SPEAKER_SELECTED_DIR`; ingest with edge-silence trimming at a 4.0 s floor gives 343, with the same transcripts and the same durations to 0.01 s as v0.0.1's speaker set (measured; at 3.0 s, or untrimmed, all 348 pass).
- **zh-HK 27.0** is selected from the original MDC archive by `src/select_mdc.py`.

For a pre-selected set `recipe.py select` runs no selector, only `ingest_recordings.py`, and `records/select.json` says which sets came pre-selected, with the sha256 of each `transcripts.tsv`. Everything from ingest on runs from scratch in this repository.

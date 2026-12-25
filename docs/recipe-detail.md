# The recipe in detail

What was measured to choose a value is said where the value is used; none of it is needed to run anything.

![The eight stages, in order](images/pipeline.svg)

| Step | What | Values (all in `recipe.toml`) |
|---|---|---|
| 1. Data | Common Voice `yue` 22.0 (validated, 3-30 s, every transcript, no down-votes, every speaker; edge silence trimmed at ingest, 4 s floor on the decoded audio); **plus Common Voice zh-HK 27.0** from Mozilla Data Collective (validated, 3-30 s, every transcript, no down-votes, no accent or gender filter, seed 4242); and one donor's clips. No register filter on either language set (below) | zh-HK: 60,329 clips selected (measured; v0.0.5 had 29,562 with the filter); yue: not yet counted without the filter (v0.0.5: 33,104); 343 donor clips |
| 2. Cleanup | Sidon v0.1 restoration, then `dynamics` (the raw clip's loudness contour put back), edges v2 and `trim` (0.10 s before the speech, 0.30 s after); `pad` back to the source length with digital silence on the **speaker clips only**; then `audio` and `encode` (the 12 Hz codec). Each step is an immutable, re-runnable store layer | exclude a clip whose Sidon envelope correlation is under 0.5 |
| 3. Sets | the language set is the trimmed yue rows followed by the trimmed zh-HK rows, concatenated; the speaker set is the padded donor clips (D1's, unchanged) | v0.0.5: 33,097 + 29,511 = 62,608 and 343 rows; without the register filter the language rows are not yet counted; `speaker_id` cv_yue_v22 / cv_zhhk_27 / cv_voice6 |
| 4. Training | language phase from the public base with `--keep_speaker_encoder`, then a speaker phase on the donor's clips, one voice `hk_voice_343` | LoRA r32/a64, lr 1e-4, warmup 0.03, batch 1 x grad-accum 4, 1 epoch, `sub_talker_weight` 0, sdpa, a checkpoint every 500 steps |
| 5. Voices | the chosen vectors copied into `codec_embedding` from a source checkpoint (`VOICE_SOURCE`, below), or on a base of another width derived by its own speaker encoder (below) | `hk_voice_343` row 3000 (the released voice); row 3001 is also baked |
| 5a to 5e. Mandarin | one more row, `cmn`, for the model that was just trained: the untouched base reads Common Voice zh-HK sentences in Mandarin in your voice, recognisers sort the clips, the row alone is trained, and a written rule chooses the step ([how](other-languages.md#what-run-does)). `[language_row].add = false` leaves it out | row 2087, a copy of `chinese` before training; 300 steps of 8 clips, lr 3e-3, saved at 100, 200 and 300; rule in `[language_row.choice]` |
| 6. Conversion | GGUF q8_0 for [Qwen-TTS Studio](https://github.com/hobpond/qwen-tts-studio), through the pinned qwen3-tts.cpp runtime | `tts_model_size` must be `[train].model_size` (`1b7`); a config without one is refused |
| 7. Measures | first-draw renders of held-out short lines and long prose at chunk ceiling 45, for each file and voice and for v0.0.1; the release gate's Part A and the checkpoint card, each file and voice on its own; every language; lost endings; then `recipe.py ready` | thresholds in `[gate]`, `[languages.rule]`, `[endings.rule]`; A7 waived by the owner (below) |
| 8. Listening | long prose by paragraph, blind, 1-5 ratings, per-character marks and notes, four cards with one clip on every side, skipped text redrawn for the final page | `[pages]` |

Why each piece is there, in one line each: Sidon cleans the crowd-recorded audio but compresses its dynamics, so `dynamics` restores the contour; Sidon's noisy edges caused runaways, so `trim` cuts to the speech; the trim also removed every edge silence, which made the speaker phase skip text, so `pad` puts the silence back as zeros (on the language set too, it brought runaways back); the voice row is chosen, never assumed; chunks of 70 characters skip whole clauses, 45 do not (but a chunk over 35 can still [lose its last words](what-went-wrong.md#long-sentences-lose-their-last-words)); zh-HK adds Hong Kong speech to a `yue` pool drawn from the whole Cantonese-speaking world (in one early selection only 3.9% of clips were labelled Hong Kong). zh-HK is a language set, so it is trimmed and not padded.

## Language data is not register-filtered

The selectors can keep only transcripts that carry a colloquial Cantonese marker (`--require-colloquial`). That filter drops formal written Chinese, idioms, place names and short phrases, all of which the contributors read aloud in Cantonese and all of which a model that reads books and news needs. On zh-HK 27.0 (validated, 3-30 s, no down-votes) it halves the selection, from 60,329 clips (81 h, 2,288 contributors) to 29,562 (42 h, 1,946); on `yue` it drops about a fifth of the transcripts. v0.0.5 was built with it on both language sets.

So the filter never applies to language data:

- both selectors default it off; it is an explicit opt-in;
- `recipe.py` refuses `require_colloquial = true` on every `[data]` set except `[data.speaker]`, whichever stage runs;
- a language set given already selected (`LANG_SELECTED_DIR`) whose `selection.json` records the filter is refused, and one with no `selection.json` is reported as unchecked;
- `python src/test_register_filter.py` shows each refusal firing and the speaker set still able to opt in.

The expected clip and row counts of the language sets were v0.0.5's, measured with the filter, so they are no longer recorded in `recipe.toml`; `recipe.py select` reports each set's count and says no expectation is recorded. The language phase trains on more rows, so it takes longer than the times quoted below.

The commands that run these stages are in [commands.md](commands.md). Where the three sets come from is in [data-provenance.md](data-provenance.md). The gate that judges the result is in [release-gate.md](release-gate.md).

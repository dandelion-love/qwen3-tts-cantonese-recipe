# Keeping the other languages

Off by default: v0.0.5 was trained without this, and a build that leaves it off is unchanged.

The renderer names a language with one row of the codec table in the prompt. v0.0.5 was trained on Cantonese alone, every row on the prompt with no language, so nothing in training kept the other languages in place. With a `[train.languages]` table in `recipe.toml`, each training row's `language` field picks its prompt, and rows in other languages (`REPLAY_SET`: the trainer's row format plus `language`) are trained beside the Cantonese ones. `trainer/languages.py` says what each key of the plan does.

| Name | Row | What it holds |
|---|---|---|
| `chinese`, `zh`, and the aliases `cantonese`, `yue` | 2055 | Cantonese, trained. Engines hard-code this number for `chinese`, so callers keep getting Cantonese |
| `cmn`, `mandarin` | 2087 | Mandarin: the base's own row 2055, copied bit for bit to a row the base left unused, and frozen |
| the other nine | unchanged | the base's rows, frozen |
| no language | none | Cantonese: a share of the Cantonese rows (`primary_untagged_share`) keeps that prompt |

- **What an engine needs.** qwen_tts reads the names from the export's `config.json`, and the GGUF converter copies them into the file. An engine with its own table of names needs `cmn` = 2087 added. Everything else works as before.
- **The rows** are also saved beside the adapter (`lora_adapter/language_rows.safetensors`). An adapter put on the public base needs them, as it needs the voice rows. `scripts/apply_adapter.py` puts them back. It refuses a package that lost one: a name without its row, a row without a name, or a row that the package's recovery report lists as trained and the package does not hold.
- **Watching for forgetting.** Every 100 optimizer steps the log has a `LANGLOSS` line, the mean loss per language since the last one, and MLflow has the same as `loss_language/<name>`. In a one-epoch run each row is scored before the model has trained on it, so a replayed language whose loss climbs is being forgotten.
- **Cost.** Every Cantonese row still trains once, so an epoch grows by 1 / (1 - `replay_share`): a language phase of 7.0 h on a 12 GB RTX 3080 Ti becomes about 8.2 h at 0.15, for replay clips of the same length. Memory follows the longest clip, which is 14.8 s in v0.0.5's Cantonese set: keep replay clips under it.
- **Resuming** (`--resume_from`) restores the mixed order and refuses other data or another plan.

## Which runs take a plan

- **Every way to start a training.** `recipe.py train-lang`, `train-spk` and `run --profile` read the same table and pass the same plan. The speaker phase is refused if its plan is not the language phase's. `recipe.py check`, the first stage of a run, checks the plan and the replay rows against the base before the data stages start.
- **`run --profile`** also needs the replay rows pinned: `replay_sha256` in the profile's `pins`, or `"record"` for a build that establishes it.
- **Full fine-tuning** (`--full_ft`), with any `--full_ft_precision` and `--full_ft_optimizer`, with or without `--freeze_text_embedding` and `--offload_master`. There the whole codec table trains, so the trainer holds every language row the plan does not train: it gets no gradient, and its value is written back after every step. `--full_ft_scope code_predictor` freezes the talker, so it refuses a plan that trains a row.
- **Both sizes.** The two bases share the row numbers. The plan is checked against the checkpoint it starts from, and a row that is in use there is never overwritten.
- **`recipe.py score`** writes a saved step's trained row into the codec table, and the plan's names into the scoring copy's `config.json`.

## The prompt that trains, and the prompt that renders

The trained prompt equals the one qwen_tts builds with `non_streaming_mode=True`, its default for a baked voice: all of the text comes first, then the audio. Streaming engines, qwen3-tts.cpp among them, and qwen_tts with `non_streaming_mode=False`, send the same prompt up to the first text token. They put `codec_bos` on that token, which is the last position of their prompt, and feed the rest of the text beside the audio. In the trained prompt that position holds `codec_pad`, and `codec_bos` comes after the text. The difference is not new and does not depend on the language: v0.0.5 was trained and is rendered the same two ways.

`python trainer/test_languages.py` checks all of this on a tiny random model, on the CPU, without a download. **No full-size model has been trained this way yet**, so how well the languages survive, and at what share, is not known.

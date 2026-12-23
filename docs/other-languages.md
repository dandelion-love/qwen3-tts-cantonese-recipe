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
- **The rows** are also saved beside the adapter (`lora_adapter/language_rows.safetensors`). An adapter put on the public base needs them, as it needs the voice rows.
- **Watching for forgetting.** Every 100 optimizer steps the log has a `LANGLOSS` line, the mean loss per language since the last one, and MLflow has the same as `loss_language/<name>`. In a one-epoch run each row is scored before the model has trained on it, so a replayed language whose loss climbs is being forgotten.
- **Cost.** Every Cantonese row still trains once, so an epoch grows by 1 / (1 - `replay_share`): a language phase of 7.0 h on a 12 GB RTX 3080 Ti becomes about 8.2 h at 0.15, for replay clips of the same length. Memory follows the longest clip, which is 14.8 s in v0.0.5's Cantonese set: keep replay clips under it.
- **Resuming** (`--resume_from`) restores the mixed order and refuses other data or another plan.

## Giving a finished model one language back

A model already trained on one language can get another back without touching what it does, by training that language's row alone. `trainer/train_language_rows.py` freezes every weight, copies `chinese` from the model (or from `--copy_from`) to the unused row 2087, and trains those 2,048 numbers on clips of the language:

```bash
echo '{"names": {"cmn": 2087, "mandarin": 2087}, "copy": {"cmn": "chinese"}, "train": ["cmn"]}' > plan.json
python trainer/train_language_rows.py train --start MODEL --language_plan plan.json --speaker hk_voice_343 \
    --train_jsonl train.jsonl --dev_jsonl dev.jsonl --out RUN --seed 1 \
    --opening_frames 2 --max_opening_loss 3                                      # the same command again resumes
python trainer/train_language_rows.py export --start MODEL --run RUN --step 200 --out MODEL2
```

- **The clips** are the public base's own Mandarin in the same voice, in the trainer's row format with `"language": "cmn"`. The base has not forgotten it, and its speech keeps the voice out of the question. Check each clip by reading it back and by which Chinese is spoken in it.
- **Keep the first frames of each clip.** The base usually starts a clip with a few frames of near silence: 4 in the middle case, up to 15. Silence cut off the sound file must stay in `audio_codes`. On 640 clips, 590 of them cut this way, the row spoke Mandarin but often lost the first character of a sentence. The same clips left whole and trained with the same settings gave a row that keeps it (table below). No speech had been cut off, only near silence: the voice still began 0.12 to 0.19 s into every cut clip. With the text fed as the renderers feed it, the base gives the first two codes of such a cut clip almost no chance, a loss of 21 each, against 0.3 and 0.1 on the same clips whole.
- **Let the trainer check that.** `--opening_frames 2` logs the loss of the first two frames of the held-out clips, and `--max_opening_loss 3` refuses the clips before the first step if it is higher. In the trainer's own layout it was 22.8 on the cut clips and 0.47 on the whole ones. Only the held-out clips are checked, so make the training clips the same way. After a refusal the run folder is kept for the clips it refused: mend both sets, then give a new `--out` or delete the folder.
- **Everything else stays as it was.** The export copies the model file, writes the row, and compares the two files byte for byte. A difference anywhere else removes the export. So Cantonese and the other languages need no new test of quality, only a check that the converted file still gives the same samples.
- **`language_rows.safetensors`** in the export is what the adapter package needs to carry the row.
- **Settings.** 300 steps of 8 clips at a learning rate of 3e-3, no weight decay, a checkpoint every 100 steps. In a try on the full-size v0.0.5 on a CPU (14 training clips, 8 others to measure, 15 steps of 4), the loss on the others began at 1.32. The base itself scores 0.92 on them. It reached 0.96 at a rate of 1e-3, 0.93 at 3e-3 and 0.90 at 1e-2, where the row had turned 64 degrees from its start.
- **How many clips.** The gradients of single clips agreed closely in that try: about 30 clips give the first direction to within a tenth. A few hundred leave room for the later, smaller steps.
- **The row's length** is held to the longest language row the model has (`--max_row_norm`), because the model has never read a longer one.
- **Time and memory.** On a 12 GB RTX 3080 Ti, 300 steps took 71 and 75 s for two seeds, loading included, and 7.3 GB at the peak. The 640 clips had been made before that, in about 26 minutes with their checks.
- **What the loss cannot say.** A low loss does not show that the model speaks Mandarin, or that it stops. Render each checkpoint, check which Chinese is spoken, and read it back. **No model has been released this way, and no row trained this way has been listened to.**

### What one row gave the full-size v0.0.5

60 new short Mandarin sentences, two takes each, rendered from q8_0 files with `hk_voice_343`. Two recognisers, Qwen3-ASR and whisper large-v3, read each take back.

| | Cut clips, step 100 | Whole clips, seed 1, step 200 | Whole clips, seed 2, step 300 | The base |
|---|---|---|---|---|
| First character missed by both recognisers | 24 of 119 | 0 of 120 | 0 of 120 | 0 of 120 |
| First character missed by whisper, whatever Qwen3-ASR wrote | 42 of 119 | 2 of 120 | 2 of 120 | 0 of 120 |
| Takes heard as Mandarin | 115 of 120 | 120 of 120 | 120 of 120 | 120 of 120 |
| Character error above the base's, Qwen3-ASR | +0.050 | -0.001 | +0.001 | |
| Character error above the base's, whisper | +0.070 | +0.002 | +0.003 | |

- **The other languages.** 39 takes for each seed gave the same samples as v0.0.5: 6 Cantonese, 6 with no language named, and 27 in the nine other languages.
- **What this does not show.** The sentences are short and plain, and there is one voice and one language. A recogniser does not hear a click, a clipped consonant, a wrong tone or an accent. A row that loses its first character in 3 takes of 100 could still give 0 of 120, about 3 times in 100.

`python trainer/test_train_language_rows.py` checks it on a tiny random model.

## Which runs take a plan

- **Every way to start a training.** `recipe.py train-lang`, `train-spk` and `run --profile` read the same table and pass the same plan. The speaker phase is refused if its plan is not the language phase's. `recipe.py check`, the first stage of a run, checks the plan and the replay rows against the base before the data stages start.
- **`run --profile`** also needs the replay rows pinned: `replay_sha256` in the profile's `pins`, or `"record"` for a build that establishes it.
- **Full fine-tuning** (`--full_ft`), with any `--full_ft_precision` and `--full_ft_optimizer`, with or without `--freeze_text_embedding` and `--offload_master`. There the whole codec table trains, so the trainer holds every language row the plan does not train: it gets no gradient, and its value is written back after every step. `--full_ft_scope code_predictor` freezes the talker, so it refuses a plan that trains a row.
- **Both sizes.** The two bases share the row numbers. The plan is checked against the checkpoint it starts from, and a row that is in use there is never overwritten.
- **`recipe.py score`** writes a saved step's trained row into the codec table, and the plan's names into the scoring copy's `config.json`.

## The prompt that trains, and the prompt that renders

The trained prompt equals the one qwen_tts builds with `non_streaming_mode=True`, its default for a baked voice: all of the text comes first, then the audio. Streaming engines, qwen3-tts.cpp among them, and qwen_tts with `non_streaming_mode=False`, send the same prompt up to the first text token. They put `codec_bos` on that token, which is the last position of their prompt, and feed the rest of the text beside the audio. In the trained prompt that position holds `codec_pad`, and `codec_bos` comes after the text. The difference is not new and does not depend on the language: v0.0.5 was trained and is rendered the same two ways.

`python trainer/test_languages.py` checks all of this on a tiny random model, on the CPU, without a download. **No full-size model has been trained this way yet**, so how well the languages survive, and at what share, is not known.

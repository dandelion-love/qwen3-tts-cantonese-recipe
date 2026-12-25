# Keeping the other languages

`python recipe.py languages` [tells you which languages a build has kept](release-gate.md#every-language). This page is about keeping them.

Off by default. v0.0.5 was trained without this and lost its Mandarin, most likely for that reason: it reads Mandarin sentences in Cantonese ([what went wrong](what-went-wrong.md#mandarin-was-lost)). A build that leaves it off trains the same way, so it most likely loses Mandarin too. That was not tested.

The renderer names a language with one row of the codec table in the prompt. v0.0.5 was trained on Cantonese alone, every row on the prompt with no language, so nothing in training kept the other languages in place. With a `[train.languages]` table in `recipe.toml`, each training row's `language` field picks its prompt, and rows in other languages (`REPLAY_SET`: the trainer's row format plus `language`) are trained beside the Cantonese ones. `trainer/languages.py` says what each key of the plan does.

This table is the plan for such a training. No full-size model has been trained with it, and it does not describe v0.0.6. In v0.0.6 `chinese` is the base's own row 2055, unchanged; `cmn` and `mandarin` are row 2087, which began as a copy of it and was then trained; and the model lists no `cantonese` or `yue`.

| Name | Row | What it holds |
|---|---|---|
| `chinese`, `zh`, and the aliases `cantonese`, `yue` | 2055 | Cantonese, trained. Engines hard-code this number for `chinese`, so callers keep getting Cantonese |
| `cmn`, `mandarin` | 2087 | Mandarin: the base's own row 2055, copied bit for bit to a row the base left unused, and frozen |
| the other nine | unchanged | the base's rows, frozen |
| no language | none | Cantonese: a share of the Cantonese rows (`primary_untagged_share`) keeps that prompt |

- **What an engine needs.** qwen_tts reads the names from the export's `config.json`, and the GGUF converter copies them into the file. An engine with its own table of names needs `cmn` = 2087 added. Everything else works as before.
- **The rows** are also saved beside the adapter (`lora_adapter/language_rows.safetensors`). An adapter put on the public base needs them, as it needs the voice rows. `scripts/apply_adapter.py` puts them back. It refuses a package that lost one: a name without its row, a row without a name, or a row that the package's recovery report lists as trained and the package does not hold. The trainer's own `lora_adapter` folder has no such report and names its rows only in that file: if the file is gone from there, nothing says so.
- **Watching for forgetting.** Every 100 optimizer steps the log has a `LANGLOSS` line, the mean loss per language since the last one, and MLflow has the same as `loss_language/<name>`. In a one-epoch run each row is scored before the model has trained on it, so a replayed language whose loss climbs is being forgotten.
- **Cost.** Every Cantonese row still trains once, so an epoch grows by 1 / (1 - `replay_share`): a language phase of 7.0 h on a 12 GB RTX 3080 Ti becomes about 8.2 h at 0.15, for replay clips of the same length. Memory follows the longest clip, which is 14.8 s in v0.0.5's Cantonese set: keep replay clips under it.
- **Resuming** (`--resume_from`) restores the mixed order and refuses other data or another plan.

## Giving a finished model one language back

**For a Mandarin row in the released v0.0.5, [Rebuild v0.0.6](rebuild-v0.0.6.md) does all of this with one command.** What follows is for another model or another language.

A model already trained on one language can get another back without touching what it does, by training that language's row alone. `trainer/train_language_rows.py` freezes every weight, copies `chinese` from the model (or from `--copy_from`) to the unused row 2087, and trains those 2,048 numbers on clips of the language:

```bash
echo '{"names": {"cmn": 2087, "mandarin": 2087}, "copy": {"cmn": "chinese"}, "train": ["cmn"]}' > plan.json
python trainer/train_language_rows.py train --start MODEL --language_plan plan.json --speaker hk_voice_343 \
    --train_jsonl train.jsonl --dev_jsonl dev.jsonl --out RUN --seed 1 \
    --opening_frames 2 --max_opening_loss 3                                      # the same command again resumes
python trainer/train_language_rows.py export --start MODEL --run RUN --step 200 --out MODEL2
```

Before you start:

1. **MODEL** is a finished merged model. Step 4 of [Rebuild v0.0.5](rebuild-v0.0.5.md) builds the released one.
2. **The clips** are the public base's own Mandarin in the same voice. [Build the voice on the untouched base](rebuild-v0.0.5.md#the-released-voice-on-the-untouched-base) and have it read your sentences as `chinese`. The base has not forgotten Mandarin, and its speech keeps the voice out of the question. Check each clip by reading it back and by which Chinese is spoken in it.
3. **Turn the untrimmed sound into tokens.** `render()` trims the edges unless you pass `max_edge_silence=None`. Do not run the recipe's `cleanup` on these clips: it cuts off their quiet start. For one clip, from the recipe's folder, with `BASE` the folder that the `--convert` of point 2 prints:

   ```python
   import json, sys
   sys.path.insert(0, "src")
   from audio_uri import write_flac
   from gguf_backend import render
   from qwen_tts import Qwen3TTSTokenizer

   codec = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz")
   text = "今天天气很好。"
   sound, rate, _ = render(BASE, text, speaker="hk_voice_343", language="chinese", seed=1, max_edge_silence=None)
   write_flac("clip.flac", sound, rate)
   codes = codec.encode(["clip.flac"]).audio_codes[0].tolist()
   with open("train.jsonl", "a", encoding="utf-8") as rows:
       rows.write(json.dumps({"text": text, "language": "cmn", "audio_codes": codes}, ensure_ascii=False) + "\n")
   ```

4. **Each clip is one line** of `train.jsonl` or `dev.jsonl`: a JSON object with `text`, `language` (here `"cmn"`) and `audio_codes`, a list that has 16 codes for each frame of 0.08 s. `dev.jsonl` holds clips that never train, with other texts.
5. **To hear MODEL2**, convert it with `python src/gguf_backend.py --convert MODEL2 --key NAME`, then ask for `cmn`: `python src/gguf_backend.py --key NAME --speaker hk_voice_343 --language cmn --text "今天天气很好。" --out hear.flac` ([Render languages](commands.md#render-languages)). If the renderer refuses the name, build it again with `bash scripts/build_gguf_runtime.sh`.
6. **To test it** in every language against the base, set `BASE_VOICE_GGUF` to the file of point 2 and run `python recipe.py languages --files` with the converted file ([commands](commands.md#every-language-recipepy-languages)). The names in your plan have to be ones it knows (`src/language_text.py`), or stand under `[languages.meant]` in `recipe.toml`.

What to know:

- **Keep the first frames of each clip.** The base usually starts a clip with a few frames of near silence: 4 in the middle case, up to 15. Where 590 of the 640 clips had lost those frames, the row spoke Mandarin but often lost the first character of a sentence. The same clips left whole and trained with the same settings gave a row that keeps it (table below). No speech had been cut off: the voice still began 0.12 to 0.19 s into every cut clip.
- **The trainer checks that** before the first step. It measures the starting row's loss on the first two frames, for the held-out clips and for up to 16 of the training clips, and warns if either is over 3. With `--opening_frames 2 --max_opening_loss 3` it refuses the clips instead. The held-out clips scored 22.8 when cut and 0.47 when whole. After a refusal delete both files and make them again from the untrimmed sound, then give a new `--out` or delete the folder.
- **Everything else stays as it was.** The export copies the model file, writes the row, and compares the two files byte for byte. A difference anywhere else removes the export. So Cantonese and the other languages need no new test of quality, only a check that the converted file still gives the same samples.
- **`language_rows.safetensors`** in the export is what the adapter package needs to carry the row. It also holds the rows MODEL had gained before, so a second language does not lose the first. After step 0, a step that no clip of one of the languages has reached yet is refused: that row would still be the copy.
- **Settings.** 300 steps of 8 clips at a learning rate of 3e-3, no weight decay, a checkpoint every 100 steps. The runs below used these. No other rate was trained to the end. The row's length is held to the longest language row the model has (`--max_row_norm`), because the model has never read a longer one.
- **Clips, time and memory.** 557 clips trained and 83 were held out. To keep those 640, 1,032 were made, in about 26 minutes with their checks. On a 12 GB RTX 3080 Ti, 300 steps took 71 and 75 s for two seeds, loading included. The peak was 7.3 GB, with training clips of 4.1 s on average and 10.7 s at most. Longer clips need more.
- **What the loss cannot say.** A low loss does not show that the model speaks Mandarin, or that it stops. Render each checkpoint, check which Chinese is spoken, and read it back. **v0.0.6 was released this way.** Its Mandarin row is the one of seed 1, step 200: candidate `a` in [Rebuild v0.0.6](rebuild-v0.0.6.md). One Cantonese speaker listened to its Mandarin before the release and accepted it. No native Mandarin speaker has judged it.

### What one row gave the full-size v0.0.5

60 new short Mandarin sentences, two takes each, rendered from q8_0 files with `hk_voice_343`. Two recognisers, Qwen3-ASR and whisper large-v3, read each take back.

| | Cut clips, step 100 | Whole clips, seed 1, step 200 | Whole clips, seed 2, step 300 | The base |
|---|---|---|---|---|
| First character missed by both recognisers | 24 of 119 | 0 of 120 | 0 of 120 | 0 of 120 |
| First character missed by whisper, whatever Qwen3-ASR wrote | 42 of 119 | 2 of 120 | 2 of 120 | 0 of 120 |
| Takes heard as Mandarin | 115 of 120 | 120 of 120 | 120 of 120 | 120 of 120 |
| Character error above the base's, Qwen3-ASR | +0.050 | -0.001 | +0.001 | |
| Character error above the base's, whisper | +0.070 | +0.002 | +0.003 | |

- **How the two steps were chosen.** Steps 100, 200 and 300 of each seed read 24 other sentences, one take each. They were ranked by the fewest first characters missed, then the most takes heard as Mandarin, then the lowest error, then the earliest step. Seed 2's step 200 lost 1 first character of 24 there. So render every checkpoint of your own run before you choose one.
- **The other languages.** 39 takes for each seed gave the same samples as v0.0.5: 6 Cantonese, 6 with no language named, and 27 in the nine other languages.
- **What this does not show.** The sentences are short and plain, and there is one voice and one language. A recogniser does not hear a click, a clipped consonant, a wrong tone or an accent. A row that loses its first character in 3 takes of 100 could still give 0 of 120: about 3 times in 100 if each take is lost by itself, and about 16 in 100 if both takes of a sentence are lost together.

`python trainer/test_train_language_rows.py` checks it on a tiny random model.

## Which runs take a plan

- **Every way to start a training.** `recipe.py train-lang`, `train-spk` and `run --profile` read the same table and pass the same plan. The speaker phase is refused if its plan is not the language phase's. `recipe.py check`, the first stage of a run, checks the plan and the replay rows against the base before the data stages start.
- **`run --profile`** also needs the replay rows pinned: `replay_sha256` in the profile's `pins`, or `"record"` for a build that establishes it.
- **Full fine-tuning** (`--full_ft`), with any `--full_ft_precision` and `--full_ft_optimizer`, with or without `--freeze_text_embedding` and `--offload_master`. There the whole codec table trains, so the trainer holds every language row the plan does not train: it gets no gradient, and its value is written back after every step. `--full_ft_scope code_predictor` freezes the talker, so it refuses a plan that trains a row.
- **Both sizes.** The two bases share the row numbers. The plan is checked against the checkpoint it starts from, and a row that is in use there is never overwritten.
- **`recipe.py score`** writes a saved step's trained row into the codec table, and the plan's names into the scoring copy's `config.json`.

## The prompt that trains, and the prompt that renders

The trained prompt equals the one qwen_tts builds with `non_streaming_mode=True`, its default for a baked voice: all of the text comes first, then the audio. Streaming engines, qwen3-tts.cpp among them, and qwen_tts with `non_streaming_mode=False`, send the same prompt up to the first text token. They put `codec_bos` on that token, which is the last position of their prompt, and feed the rest of the text beside the audio. In the trained prompt that position holds `codec_pad`, and `codec_bos` comes after the text. The difference is not new and does not depend on the language: v0.0.5 was trained and is rendered the same two ways.

`python trainer/test_languages.py` checks all of this on a tiny random model, on the CPU, without a download. **No full-size model has been trained with other languages beside the Cantonese yet**, so how well they survive, and at what share, is not known. The one-row runs above are another method.

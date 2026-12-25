# Keeping the other languages

v0.0.5 was trained on Cantonese alone and lost the base's Mandarin, most likely for that reason: it reads Mandarin sentences in Cantonese ([what went wrong](what-went-wrong.md#mandarin-was-lost)). There are three ways to keep a language:

1. **`run` adds a Mandarin row after the training.** This is the default, and the next section is about it.
2. [Give any finished model one language back](#giving-a-finished-model-one-language-back), by hand.
3. [Train the other languages beside the Cantonese](#training-other-languages-beside-the-cantonese). Off by default, and never tried on a full-size model.

`python recipe.py languages` [tells you which languages a build has kept](release-gate.md#every-language).

## What `run` does

`python recipe.py run --profile 1_7b` trains the Cantonese, puts your voice in, and then does this with the model it has just made:

| Stage | What it does | Time on a 12 GB RTX 3080 Ti |
|---|---|---|
| `row-start` | Converts your model as it is. Puts your voice on the untouched base, and converts that too | 1 min, no card |
| `row-lines` | Chooses sentences from the Common Voice zh-HK archive | under 1 min, no card |
| `row-clips` | The untouched base reads them in Mandarin, in your voice. Recognisers sort the clips | 25 min; 26 and 30 for v0.0.6 |
| `row-train` | Trains one row of 2,048 numbers, and nothing else | 73 and 75 s for v0.0.6 |
| `row-choose` | Chooses one of the three saved steps by the rule below | 9 min |
| `convert` | Converts the model with the row, and checks that nothing but the row was added | 1 min |
| `languages` | At the end: every language of both files against the untouched base | 100 min, with a second look at six languages. About 2 h 45 min if all eleven need it, an estimate |

**That adds about two and a quarter hours** to the 8 hours or more of the rest. The times were measured once, on another model than v0.0.5. The language test used nearly all of the 12 GB card (11.8 GB, with the desktop on it), so close other programs.

- **What you ask for.** `chinese` is Cantonese, as in our releases. `cmn` and `mandarin` are Mandarin. The base's nine other languages keep their names.
- **Whose voice.** The one that `speaker_name` under `[train]` names. **With nothing changed and `VOICE_SOURCE` set, that is our `hk_voice_343`**, copied from the model that you name there. For your own, [build your own voice](../README.md#three-ways-in). The row's stages use no clip, hash or list of ours.
- **What the row learns from.** The untouched base still speaks Mandarin, so it is the teacher. The sentences are Common Voice zh-HK transcripts (CC-0) that read as plain written Chinese, by the rule in `src/row_lines.py`. `src/row_clips.py` keeps a clip only if both Qwen3-ASR and SenseVoice read it back right, SenseVoice hears Mandarin, and its speed and length are usual. Before that it has to catch clips that were spoiled on purpose.
- **Your Cantonese stays as it was.** The row is the only thing that changes. The export is compared with your model byte for byte, and so is each converted file, before the quantising to 4 bits. `row-choose` also reads six sentences in Cantonese with the row and without it, and stops if one sample differs. A sentence that differs is read once more by both before that.
- **Disk.** 20 GB have to be free when it starts. A stopped run needs less by what the row has written already. The most in use at one time is about 15 GB, and about 11 GB stay: your model with the row, its converted files, and the two that `row-start` made. You can delete the last two after the test. What needs them later makes them again: `run` does it by itself, and a stage that you start by hand says to run `row-start` first.
- **Another bake.** After a second `bake`, give the `run` command again. It sees that the model has changed, and makes the clips, the row and the converted files again: about 40 minutes, by the times above, and then the test of every language. `convert` by itself refuses, because the row belongs to the model from before. A changed setting in the `[language_row]` tables is seen in the same way, and the stages that depend on it run again.
- **A second build.** Give it another `RECIPE_WORK` and another `key` under `[convert]`. The converted files are filed under the key, so two builds with one key overwrite each other's. `run` notices that and makes its own again, which takes time.

### What you have to download for it

`python recipe.py check --profile 1_7b` names each thing that is missing, and so does `run` before its first stage. [Commands](commands.md) has the download commands.

| What | Size | Licence | If it is missing |
|---|---|---|---|
| Common Voice zh-HK 27.0, the archive itself (`CV_ZHHK_MDC_ARCHIVE`). The training uses it too, but a set that is already selected does not replace it here | see its page | CC-0 | nothing starts |
| Qwen3-ASR and SenseVoice, which the other tests use too | | see their pages | nothing starts |
| Whisper large-v3 | about 3 GB | see its page | nothing starts |
| google/fleurs (`FLEURS_ROOT`): people reading sentences in every language | about 2.3 GB | CC BY 4.0 | the files are made, and then the run ends with an error |
| Our v0.0.1 (`BASELINE_GGUF`) | | | the files are made, and Cantonese is "not shown" in the test |

**Without google/fleurs you do not lose your model.** The files are finished and stay where they are. The run says that nobody has checked their languages, and ends with an error. Download the sentences and give the same command again: only the test is run.

### How the step is chosen

The training saves the row at steps 100, 200 and 300. Each one reads 40 sentences that it was not trained on, one clip each, and so does the untouched base. The rule is in `src/row_choice.py`, and its numbers are under `[language_row.choice]` in `recipe.toml`.

**First, known answers.** The recognisers have to notice clips whose first characters were cut off, and the base has to read at least 32 of the 40 right. Sentences that the base fails at are left out. If this does not hold, no step is chosen.

**Then a step is refused** if any of these is true:

- both recognisers missed the first character of a sentence, even once;
- fewer than 95 in 100 of its clips are heard as Mandarin;
- for one recogniser, it misread over 5 characters in 100 more than the base;
- more than one clip ran on without an end, or was far too slow or too fast.

**Of the steps that are left**, the one with the fewest missed first characters is used, then the most clips heard as Mandarin, then the fewest misread characters, then the earliest step. Do not read much into that order: one misread character in one clip can move the choice to another step. Every step that is left has passed all the checks.

**If no step is left, the run stops**, says what each step failed at, and leaves your Cantonese model as it was. Then you can:

- change `seed` under `[language_row.train]` and give the same command again. Only the row is trained and chosen again;
- set `add = false` under `[language_row]` and finish without Mandarin.

**If a check stops the run before that** (too few clips pass, too few cut clips are noticed, or the base reads too few sentences right), the same command stops at the same place again, because the clips start from fixed numbers. This can happen to a good model by chance: in our trial 14 of 16 cut clips were noticed, and 12 are needed. If the true share is 14 in 16, that check stops about 4 good runs in 100. The run names the ways on:

- change `seed_word` to any other word, under `[language_row.clips]` when `row-clips` or `row-train` stopped, and under `[language_row.choice]` when `row-choose` stopped. Other clips are then made;
- or set `add = false`, and finish without Mandarin.

Your Cantonese model stays as it was in every case.

A score can refuse a step here. It never says that a voice sounds good.

**On rows we already had**, the rule gives these answers. Each row had three saved steps that read 24 sentences:

| Row | Steps 100, 200, 300 | The rule |
|---|---|---|
| v0.0.6's, seed 1 | No first character missed. 300 is level with 200, and 100 misread a little more | 200, the released one |
| The other candidate, seed 2 | Step 200 missed one first character | 300, the one we had chosen too |
| The row that [lost first characters](what-went-wrong.md#our-first-mandarin-lost-first-characters) | 4, 4 and 7 of 24 first characters missed | none: the run would stop |

Those numbers were counted again from saved readings. They also helped us to write the rule, so they are no proof of it.

### Cantonese alone

```toml
[language_row]
add = false
```

`run` then leaves out the `row-` stages, and says at its start and at its end that Mandarin is most likely lost. (With [a plan for other languages](#training-other-languages-beside-the-cantonese) it says instead that nobody knows which ones are kept.) It still ends with the test of every language. If Mandarin is lost, that test rejects the files, so the run ends with an error. The files are finished all the same. To publish them as they are, [write down that you do](release-gate.md#is-it-ready).

If you turn the setting on later, the same command adds the row to the finished model without training it again.

### If the run rejects a file at its end

**With the settings as they are, expect this for the 4-bit file.** v0.0.6's 4-bit file was rejected for Japanese and Portuguese, and Italian was not shown. Its Mandarin passed. The 8-bit file passed in all ten languages of the base ([the table](release-gate.md#every-language)). We also ran these stages once on another model: v0.0.5, trained for two more epochs. Its 4-bit file was rejected for Japanese and Cantonese, and its 8-bit file was not shown for the same two. Mandarin passed in both. A fresh build has the same kind of training and the same 4-bit step, so expect it to end in a similar way. No fresh build has been through this test yet.

The message names each rejected file with its languages, the files that passed, and which file to use for a rejected language. It says that Mandarin or Cantonese is not affected only if every file passed in it; for Cantonese that takes `BASELINE_GGUF`. The same command ends with the same error again, because the files are the same.

**The files are finished.** The 8-bit file is the one to use for the languages that the 4-bit file lost. Then choose one:

- **Keep both files, and say so.** Our release did this: v0.0.6 has both files, and its model page tells you to use the 8-bit file for Japanese, Portuguese and Italian. `run` still ends with the error. For [`recipe.py ready`](release-gate.md#is-it-ready), write the decision into `recipe.toml`, one entry for each language that is rejected or not shown:

  ```toml
  [[set_aside]]
  test = "languages"
  part = "japanese"
  voice = "hk_voice_343"
  files = ["<the first 12 digits or more of the 4-bit file's sha256>"]
  reason = "Use the 8-bit file for Japanese. The model page says so."
  ```

- **Make no 4-bit file.** Set `q4_0 = false` under `[convert]` and give the same command again. Only `convert` and the last checks run again.

If the 8-bit file is rejected too, the training or the row did it, and not the 4-bit step. Keep the language [by one of the other ways](#keeping-the-other-languages), or say on the model page that it is lost. Do not loosen the test's numbers: it tries itself on made-up builds before every use, and refuses numbers that let a lost language through.

#### If the 4-bit file is rejected for Cantonese

The 4-bit file read formal Cantonese sentences clearly less well than v0.0.1 did. The sentences are written Chinese, like a newspaper or an encyclopedia, read aloud in Cantonese. They are not everyday speech. The error is the share of characters that a recogniser wrote otherwise. It says nothing about how the voice sounds.

The message names only the total. In our trial it had two parts:

- **The 4-bit step.** It added 5 misread characters in 100 for one recogniser and 9 for the other.
- **What was there before it.** The 8-bit file already had 4 to 5 in 100 more than v0.0.1. That is the training, and it may partly be the voice, because v0.0.1 has another one. Look at the 8-bit file's line for Cantonese: `not shown` with an average near 0.05 means the same for yours.

**Some clips came out as Mandarin**, although Cantonese was asked for: by the third recogniser, 7 of 96 from the 4-bit file and 2 of 96 from the 8-bit file. From v0.0.6 it was none. The test rejects a file for this only at half of the clips, and does not pass it under 90 in 100. The added row is not the cause: it is not read when you ask for Cantonese.

What to do:

1. Listen to a few clips of both files, in `$RECIPE_WORK/languages/clips`. Start with sentences that both recognisers misread, and check that they are Cantonese.
2. Use the 8-bit file for Cantonese, or make no 4-bit file (`q4_0 = false`).
3. If the 8-bit file is near the limit too, another 4-bit file will not mend that. The loss is in the model before the 4-bit step. We have not tried what mends it there.

**`not shown` for Cantonese is common and is not a rejection.** On these sentences v0.0.6's own two files are not shown: 0.02 (Qwen3-ASR) and 0.04 (Whisper) above v0.0.1 at 8 bits, 0.04 and 0.07 at 4 bits. Those clips were made on a processor. More sentences would settle it. Until then a listener decides, and [`ready`](release-gate.md#is-it-ready) wants that written down.

### What is not proven

- **The stages after the training have run to the end on a graphics card once,** on v0.0.5 trained for two more epochs, in the voice `hk_voice_343`. A step was chosen, nothing but the row changed, and Mandarin passed in both files. The last test rejected the 4-bit file for Japanese and Cantonese, so not every file passed. `run` as one command, from the training on, has not been run on a card with these stages in it.
- **It has not been tried on a model trained from the base,** in a voice other than `hk_voice_343`, or on the 0.6B base. Such a build may find no step.
- **No person has judged the Mandarin of a new build.** One Cantonese speaker accepted v0.0.6's. Recognisers do not hear an accent, a wrong tone or a click. So listen to it, or ask somebody who speaks Mandarin.
- **A row can lose first characters and get through.** With 40 sentences, a row that loses one in 10 is let through about once in 70 times for each step, and one that loses one in 100 about two times in three.
- **Nine other languages.** The row does not touch them, but the training before it may have harmed them. The test at the end is there for that.

## Training other languages beside the Cantonese

This is another method, off by default.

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

**`run` does this for Mandarin.** For a model that `run --profile 1_7b` made before it could, give the same command again: it finds the training finished and adds the row. For the released v0.0.5, [Rebuild v0.0.6](rebuild-v0.0.6.md) does it. For a merged model from somewhere else, [Commands](commands.md#a-mandarin-row-for-a-model-from-somewhere-else) has the stages. What follows is for another language, or to do it by hand.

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

- **How the two steps were chosen.** Steps 100, 200 and 300 of each seed read 24 other sentences, one take each. They were ranked by the fewest first characters missed, then the most takes heard as Mandarin, then the lowest error, then the earliest step. Seed 2's step 200 lost 1 first character of 24 there. So render every checkpoint of your own run before you choose one. `run` does that by [the rule above](#how-the-step-is-chosen).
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

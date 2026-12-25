# Rebuild v0.0.6

**Released on 2026-12-25, from candidate `a`.** `recipe.toml` holds both candidates, and `released` names the chosen one, so the steps below make and check only that one.

**What was listened to.** Before the release, one Cantonese speaker listened to short Mandarin sentences in `hk_voice_343` from the release's own 8-bit files, and accepted the Mandarin. No native Mandarin speaker has judged the accent, and no listener has confirmed that it sounds like the same person as the Cantonese. It may sound like a slightly different one.

v0.0.6 is v0.0.5 with one row more in its table of voices and languages. The row is Mandarin. Nothing else in the model changed.

- **What you can check exactly, with public files:** the list of sentences, each published file against its sha256, and that the Mandarin row is all that was added to v0.0.5's converted file.
- **What you can't rebuild from public files is the release's own row.** It was trained inside a v0.0.5 that is not published. The v0.0.5 you put together from its public adapter differs from that one in its last bits, and training turns that into a clearly different row. We ran the whole rebuild both ways: [what came out](#can-you-get-the-same-file).

| You ask for | You hear 今天天氣很好 in |
|---|---|
| `chinese` | Cantonese, as in v0.0.5 |
| `cmn` or `mandarin` | Mandarin |

## Can you get the same file?

**Not the row itself, today.** Your v0.0.5 and the one the row was trained in differ in about a third of the Cantonese weights, by 0.00195 at most. That is enough for training to end at another row. The last step then says "not the same" and names `row-start` as the reason. That is the expected end, not a fault.

We ran the whole rebuild twice on one RTX 3080 Ti, once each way, from a fresh copy of this repository. That was before the release, so both candidates were made. In this table and the one further down, "the release's" means our own files, also for `b`, which was not released:

| | From public files only | Started from the release's own v0.0.5 |
|---|---|---|
| The sentences, all 1,032 clips and the training files | The release's, bit for bit | The release's, bit for bit |
| The Cantonese adapter files | The release's, bit for bit | The release's, bit for bit |
| The Mandarin row of `a` | Another row: 0.693 alike (1 is the same, 0 is unrelated) | The release's, bit for bit |
| The Mandarin row of `b` | Another row: 0.916 alike | The release's, bit for bit |
| The q8_0 and q4_0 files | Not the same | The release's, bit for bit |
| Whole run | 33 minutes | 37 minutes |

So on this card every step after the first repeats exactly, and the starting model is the only cause. "Alike" is the cosine between your row and the release's. It does not say how well a row works: the release's own two candidates are only 0.640 alike.

### What you can check to the last bit

With public files:

- **The sentences**, from the public Common Voice archive: `python recipe.py row-lines --profile v0_0_6`.
- **The published files**, against the hashes in `recipe.toml`:

  ```bash
  python recipe.py row-verify --profile v0_0_6 --files language_rows.safetensors qwen-talker-...-q8_0.gguf
  ```

  It takes the adapter's four files, the q8_0 and q4_0 talkers, and the sound codec (`qwen-tokenizer-12hz-q8_0.gguf`). Keep their names. The codec and two of the adapter's files are v0.0.5's as well. If you name only those, it says that they are right and that they do not show the row.

- **That only the row was added.** This compares v0.0.5's converted file with v0.0.6's:

  ```bash
  python src/row_package.py only-row --before v0.0.5-q8_0.gguf --after v0.0.6-q8_0.gguf
  ```

### Does the rebuilt Mandarin work?

**Both rebuilt q8_0 (8-bit) files passed the Mandarin part of the machine check that the release's two candidates passed.** Each file read the same 60 short sentences twice. Two speech recognisers, Qwen3-ASR and Whisper, wrote down what they heard. A third, SenseVoice, said which Chinese it was.

| Of 120 clips from each file | Untouched base | Release's `a` | Release's `b` | Rebuilt `a` | Rebuilt `b` |
|---|---|---|---|---|---|
| First character missed by both recognisers | 0 | 0 | 0 | 0 | 0 |
| First character missed by Qwen3-ASR alone / Whisper alone | 0 / 0 | 0 / 2 | 0 / 2 | 1 / 0 | 0 / 2 |
| Heard as Mandarin | 120 | 120 | 120 | 120 | 120 |
| Wrong characters out of 2,760: Qwen3-ASR / Whisper | 2 / 3 | 0 / 8 | 5 / 11 | 3 / 5 | 1 / 8 |

"Missed" means that the recogniser left the first character out or wrote another one. In the 7 clips counted here it always wrote another one, and the other recogniser had it right. Simplified and traditional forms of a character count as the same.

What this does not tell you:

- **Nobody has listened to the rebuilt files.** Only the release's own files were listened to. The check finds a row that often misses first characters, speaks the wrong Chinese or can't be read back. A row that loses 2 first characters in 100 passes it about nine times in ten. It does not hear a click or a wrong tone, and it does not say how a row sounds.
- **It was one rebuild, on one kind of card.** Yours may give a third row, even on the same card, because the first step follows the number of processor threads. The two files checked here have these sha256: `a` is `afa85587384f6b48aa41f5fe2cfb1e6d2b977696bc454374871f0416979e670e`, `b` is `8e215fdffb0ddc78774c5a3931bd2c66b18941f1b58e297be5f34441fcc65460`. Listen to yours before you use it, or use the released file.
- **Only Mandarin was checked in them,** in short sentences and with the q8_0 files. Cantonese, the other languages and a request that names no language were not.

## Before you start

You need Linux or WSL, a CUDA card with 9 GB free, 20 GB of free memory, and 30 GB of free disk besides the downloads. The two whole runs took 16 GB of memory and about 27 GB of disk.

```bash
pip install -r requirements.txt
bash scripts/build_gguf_runtime.sh                     # the renderer and the converter, with both patches
export RECIPE_WORK=~/recipe-work-v006
export TTS_BASE_MODEL=~/models/Qwen3-TTS-12Hz-1.7B-Base
export V005_ADAPTER=~/models/hk-cantonese-v005-adapter
export CV_ZHHK_MDC_ARCHIVE=~/datasets/mdc/common-voice-scripted-speech-27-0-chines-26ba81db.tar.gz
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --revision fd4b254389122332181a7c3db7f27e918eec64e3 --local-dir "$TTS_BASE_MODEL"
hf download jmtl/hk-cantonese-cc0-qwen3-tts --revision v0.0.5 --local-dir "$V005_ADAPTER"
```

The archive is Common Voice zh-HK 27.0, which you download from the [Mozilla Data Collective](https://datacollective.mozillafoundation.org) under its terms. Qwen3-ASR and SenseVoice are fetched as in [Commands](commands.md#fetch-the-models-once).

## One command

```bash
python recipe.py run --profile v0_0_6 --dry-run        # prints every command and runs nothing
python recipe.py run --profile v0_0_6                  # 33 and 37 minutes in our two runs, which made both candidates
```

- **A stopped run goes on where it was:** give the same command again. Finished steps are skipped, but the last check never is. A run that ended with "not the same" ends that way again.
- **New settings need a new folder.** A finished step is not made again when you change `recipe.toml` or name another v0.0.5 with `ROW_START`. The run prints a note for it. Give a new `RECIPE_WORK` instead. The note also comes after a change that needs no new run, such as the one that named the released candidate.
- **A new run replaces the converted files of an earlier one.** They are the `v0.0.6-*` folders in `~/.qwen-tts-gguf`. To keep them, set `QWEN_TTS_GGUF_CACHE` to another folder first.
- **If a file in one of the `v0.0.6-*` folders gets damaged,** delete that folder. For `v0.0.6-a` and `v0.0.6-a-q4_0`, run `row-convert` and `row-verify` again. For `v0.0.6-start` and `v0.0.6-base-voice`, run `row-start` first.

### Before you publish a rebuild

`run` ends by pointing to `python recipe.py ready --profile v0_0_6`, which asks for [four results](release-gate.md#is-it-ready): `gate`, `endings`, `languages` and a listen. We have not run them on a rebuild.

- **`languages`, `endings` and the listen** need no more than the paths in [Commands](commands.md#every-language-recipepy-languages).
- **`gate` needs the donor's clips,** the collection `spk` in `$RECIPE_WORK/canto-store`, because it compares the tones with them. The steps of this profile do not make it. `select` and `cleanup` do, from the [paths of the full recipe](rebuild-v0.0.5.md).
- **Without those clips, set `gate` aside.** The rebuild adds a Mandarin row, and `gate` reads Cantonese only. If you publish it, write down that you did not run `gate`, and why, in [`[[set_aside]]`](release-gate.md#is-it-ready) of `recipe.toml`.

## Step by step

Each step is one command: `python recipe.py STEP --profile v0_0_6`. Each writes `$RECIPE_WORK/records/STEP.json`.

| Step | What it does | Time | Memory |
|---|---|---|---|
| `row-start` | Puts v0.0.5 together. Puts v0.0.5's voices on the untouched base. Converts both | 1 min 10 s | 16 GB, no card |
| `row-lines` | Chooses 1,403 sentences and checks the list's sha256 | 24 s | 0.4 GB, no card |
| `row-clips` | The base reads 1,032 of them. Two recognisers judge the clips. 640 are used | 26 and 30 min | asks for 9 GB of card |
| `row-train` | Trains the row, 300 steps for each candidate | 73 s and 75 s | 7.3 GB of card |
| `row-package` | Writes the row into the model, makes the adapter package, builds a model from it and compares | 44 s for each candidate | 16 GB, no card |
| `row-convert` | Makes the q8_0 and q4_0 files. Checks that only the row was added | 56 s for each candidate | 8.3 GB, no card |
| `row-verify` | Compares every file with the hashes in `recipe.toml` | 2.4 s for each candidate | not measured, no card |

Times are from a 12 GB RTX 3080 Ti that also ran the desktop. `row-clips` was timed in both whole runs and `row-train` in the second. The steps without a card were timed one by one, the last three of them on candidate `a`.

To hear your row:

```bash
python src/gguf_backend.py --key v0.0.6-a --speaker hk_voice_343 --language cmn --text "今天天氣很好。" --out mandarin.flac
python src/gguf_backend.py --key v0.0.6-a --speaker hk_voice_343 --language chinese --text "今天天氣很好。" --out cantonese.flac
```

## What each step comes to

| Step | The same every time? |
|---|---|
| The sentences | Yes, on any machine. Another list is refused |
| The base with v0.0.5's voices | Yes, on any machine. Another file is refused |
| v0.0.5 from its adapter | No. The last bits follow the number of processor threads. Measured once against the release's own, on 2 threads: no weight was more than 0.00195 away, and nothing outside the adapter's 196 tables differed |
| The clips | Yes in both runs, on the same card with the same renderer: all 1,032 came out the same. It is not promised: of 54 long readings by an earlier model, one differed a day later. A processor gives other clips. Another kind of card was not tried |
| Which clips are kept | Yes, when all 1,032 clips are the release's: its own choice is written in `recipe.toml` and used. One different clip is enough for the rules below to decide instead |
| The training files | Yes, from the same clips |
| The training | Yes, on the same card and from the same starting model: both rows came out bit for bit. From another starting model it gives another row, even when that model differs only in its last bits |
| The package | Yes, from the same row |
| The converted files | Yes, from the same model |

## How the clips are chosen

1. **The sentences** are the lines of Common Voice zh-HK that are standard written Chinese, 10 to 40 characters long. A line goes if anything in it is Cantonese alone, or if nothing in it is written Chinese that speech says another way. `src/row_lines.py` has the lists.
2. **The speaker** is the untouched base with the voice `hk_voice_343`. Its `chinese` is Mandarin.
3. **A clip goes** if one of these is true:
   - it ran into the length limit, or is over 14.8 s;
   - it is over twice or under half the usual pace;
   - Qwen3-ASR has over 5% of its characters wrong, or SenseVoice over 1 in 14;
   - SenseVoice hears Cantonese.
4. **The clips stay whole.** Only the recognisers hear them with the silence cut. [Why the first frames matter](other-languages.md#giving-a-finished-model-one-language-back).
5. **The split.** One sentence in eight is held out. Of the 640 clips, 557 train and 83 do not.

The rules are tested on faults first. Clips held against the wrong sentence, clips with their middle cut out, and clips in Cantonese must be caught, or the step stops. On the release's clips the first check caught 16 of 16, the second 15 of 16 and the third 24 of 24. The Cantonese clips are made by v0.0.5. This recipe has no recordings of people speaking Mandarin to test SenseVoice with.

**The release's choice is not quite these rules.** It used another second recogniser, Whisper large-v3, which this step does not use. It kept 646 of the 1,032 clips. These rules keep 673 of the same clips, and 614 are in both. If all your clips are the release's, its choice is used. If even one is not, the rules decide, and the step says so.

## The two candidates

They have the same clips and settings. The seed and the chosen step differ.

| | Seed | Step |
|---|---|---|
| `a` | 1 | 200 |
| `b` | 2 | 300 |

[What each of them gave](other-languages.md#what-one-row-gave-the-full-size-v005) in the two recognisers' reading. `a` was released, so `[profile.v0_0_6]` says `released = "a"`: only `a` is made, and only `a`'s files pass `row-verify`.

## What was checked

- **Two whole runs on a card, on 2026-12-24.** Started from the release's own v0.0.5, every file came out the release's. Started from the public adapter, the sentences, the clips, the training files and v0.0.5's own adapter files did. The v0.0.5 put together in the first step, the rows and the converted files did not.
- `python src/test_added_row.py` runs every step on a small made-up model, on the processor, twice from nothing. Both runs give the same hashes. It plants a fault for each refusal. The three models that need a card have stand-ins there.
- On the real files, without a card: `row-start` gave the base file that spoke the release's clips, and `row-lines` gave the release's list. From the release's clips, `row-clips` wrote its two training files byte for byte. From the two trained rows, the package came out byte for byte, and `row-verify` passed both candidates. It refused v0.0.5's q8_0 talker and its `adapter_config.json`.
- The trainer has changed since the rows were trained, in its checks and messages. The old and the new one give the same row on the small model.

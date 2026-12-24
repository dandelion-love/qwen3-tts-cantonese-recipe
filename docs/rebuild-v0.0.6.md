# Rebuild v0.0.6

**Not released yet.** Two candidates exist, and nobody has listened to either. `recipe.toml` holds both, and `released` says which one was chosen. It is empty today.

v0.0.6 is v0.0.5 with one row more in its table of voices and languages. The row is Mandarin. Nothing else in the model changed.

| You ask for | You hear 今天天氣很好 in |
|---|---|
| `chinese` | Cantonese, as in v0.0.5 |
| `cmn` or `mandarin` | Mandarin |

## Can you get the same file?

**Not the row itself, today.** The row was trained inside a v0.0.5 that is not published. The v0.0.5 you put together from its public adapter differs from that one in the last bits of about a third of the Cantonese weights. So the row you train will be close to the release's but not the same, and the last step will say "not the same". It will also say why.

What you can check to the last bit, with public files:

- **The sentences**, from the public Common Voice archive.
- **The published files**, against the hashes in `recipe.toml`:

  ```bash
  python recipe.py row-verify --profile v0_0_6 --files language_rows.safetensors qwen-talker-...-q8_0.gguf
  ```

- **That only the row was added.** This compares v0.0.5's converted file with v0.0.6's:

  ```bash
  python src/row_package.py only-row --before v0.0.5-q8_0.gguf --after v0.0.6-q8_0.gguf
  ```

## Before you start

You need Linux or WSL, a CUDA card with 9 GB free, 20 GB of free memory, and 30 GB of free disk besides the downloads.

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
python recipe.py run --profile v0_0_6                  # about 40 minutes
```

A stopped run goes on where it was: give the same command again.

## Step by step

Each step is one command: `python recipe.py STEP --profile v0_0_6`. Each writes `$RECIPE_WORK/records/STEP.json`.

| Step | What it does | Time | Memory |
|---|---|---|---|
| `row-start` | Puts v0.0.5 together. Puts v0.0.5's voices on the untouched base. Converts both | 1 min 10 s | 16 GB, no card |
| `row-lines` | Chooses 1,403 sentences and checks the list's sha256 | 24 s | 0.4 GB, no card |
| `row-clips` | The base reads 1,032 of them. Two recognisers judge the clips. 640 are used | 26 min | not measured; asks for 9 GB of card |
| `row-train` | Trains the row, 300 steps for each candidate | 71 s and 75 s | 7.3 GB of card |
| `row-package` | Writes the row into the model, makes the adapter package, builds a model from it and compares | about 3 min each | 16 GB, no card |
| `row-convert` | Makes the q8_0 and q4_0 files. Checks that only the row was added | about 1 min each | no card |
| `row-verify` | Compares every file with the hashes in `recipe.toml` | seconds | no card |

Times are from a 12 GB RTX 3080 Ti and its desktop. `row-start` and `row-lines` were timed with these commands. `row-clips` and `row-train` are the release's own runs. `row-package` and `row-convert` are estimates from runs of their parts. **The whole run has not been done on a card from this repository yet.**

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
| The clips | Yes on the same card with the same renderer. A processor gives other clips. Another kind of card was not tried |
| Which clips are kept | Not shown, so the release's own choice is written in `recipe.toml` |
| The training files | Yes, from the same clips |
| The training | Seeded, with exact kernels where they exist. One operation has none, and the trainer says so. Each seed was run once, so it is not shown |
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

**The release's choice is not quite these rules.** It used another second recogniser, which this recipe does not have. It kept 646 of the 1,032 clips. These rules keep 673 of the same clips, and 614 are in both. If your clips are the release's, its choice is used. If they are not, the rules decide, and the step says so.

## The two candidates

They have the same clips and settings. The seed and the chosen step differ.

| | Seed | Step |
|---|---|---|
| `a` | 1 | 200 |
| `b` | 2 | 300 |

[What each of them gave](other-languages.md#what-one-row-gave-the-full-size-v005) in the two recognisers' reading. While `released` is empty, every step makes both, and `row-verify` checks both. When one is released, set `released = "a"` or `"b"` in `[profile.v0_0_6]`. Then only that one is made, and only that one passes.

## What was checked

- `python src/test_added_row.py` runs every step on a small made-up model, on the processor, twice from nothing. Both runs give the same hashes. It plants a fault for each refusal. The three models that need a card have stand-ins there.
- On the real files, without a card: `row-start` gave the base file that spoke the release's clips, and `row-lines` gave the release's list. From the release's clips, `row-clips` wrote its two training files byte for byte. From the two trained rows, the package came out byte for byte, and `row-verify` passed both candidates and refused v0.0.5's files.
- The trainer has changed since the rows were trained, in its checks and messages. The old and the new one give the same row on the small model.

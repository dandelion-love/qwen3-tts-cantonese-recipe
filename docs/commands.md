# Commands, in order

Everything runs on Linux or WSL with a CUDA card (the reference machine: a 12 GB RTX 3080 Ti; the language phase takes 7 hours or more there). Set the paths, then run each stage and read its record before the next.

```bash
pip install -r requirements.txt
bash scripts/build_gguf_runtime.sh                 # qwen3-tts.cpp at the pinned commit + the two patches

export RECIPE_WORK=~/recipe-work                   # everything the recipe writes; a native disk, never /mnt
export TTS_BASE_MODEL=~/models/Qwen3-TTS-12Hz-1.7B-Base
export SIDON_MODELS=~/models/sidon-v0.1
export CV_ROOT=~/datasets/cv-yue-22                # or CV_MDC_ARCHIVE=<the MDC .tar.gz>
export CV_ZHHK_MDC_ARCHIVE=~/datasets/mdc/common-voice-scripted-speech-27-0-chines-26ba81db.tar.gz
                                                   # MDC dataset cmu5wp2bp00dgnq07ylmgbnrz, downloaded by you
export DONOR_IDS=~/private/donor-ids.txt           # the donor's Common Voice pseudonym; never in this repository
export LANG_SELECTED_DIR=~/datasets/cv-lang-v22    # or: a set already selected (audio/ + transcripts.tsv): no selector
export SPEAKER_SELECTED_DIR=~/datasets/cv-voice6   #     is run for it, only ingest (see above)
export VOICE_SOURCE=~/models/release-merged        # a merged checkpoint carrying the chosen rows 3000 and 3001; leave
                                                   #     it unset for your own voice, and set [bake].voice_audio
export BASELINE_GGUF=~/.qwen-tts-gguf/v0.0.1       # the published v0.0.1 (see "The baseline" below)
export EVAL_LINES=~/eval/held-out-lines.jsonl      # {"digest", "text"} per line, 200 lines
export EVAL_PROSE=~/eval/prose                     # <id>.txt: title, blank line, paragraphs; plus about.json
export FLEURS_ROOT=~/datasets/fleurs               # google/fleurs: sentences read aloud in many languages (below)

python recipe.py check                             # paths, modules, runtime, free card memory
python recipe.py select                            # 1
python recipe.py cleanup                           # 2   (GPU: Sidon, the codec)
python recipe.py sets                              # 3
python recipe.py train-lang                        # 4a  (GPU; refuses only on MEASURED free memory below
                                                   #      [train].min_free_mib: nvidia-smi x3, then torch; if
                                                   #      neither can measure, WARNING, proceeds, records card_free)
python recipe.py train-spk                         # 4b  (GPU)
python recipe.py bake                              # 5
python recipe.py row-start                         # 5a  a Mandarin row for the model of step 5, unless [language_row].add = false
python recipe.py row-lines                         # 5b
python recipe.py row-clips                         # 5c  (GPU: rendering, Qwen3-ASR; SenseVoice on the processor)
python recipe.py row-train                         # 5d  (GPU)
python recipe.py row-choose                        # 5e  (GPU: rendering, Qwen3-ASR, Whisper; SenseVoice on the processor)
python recipe.py convert                           # 6   the model with the row; after another `bake`, the row- stages come first again
python recipe.py render                            # 7a  (GPU)
python recipe.py gate                              # 7b  (GPU: Qwen3-ASR, the aligner)
python recipe.py card                              # 7c  (GPU: SenseVoice, ECAPA)
python recipe.py languages                         # 7d  (GPU: rendering, Qwen3-ASR, Whisper; SenseVoice on the processor)
python recipe.py endings                           # 7e  (GPU: rendering, Qwen3-ASR; SenseVoice on the processor)
python recipe.py pages                             # 8   (GPU: the redraw)
python recipe.py listened --code '...'             # 8   the listener's answers, then the owner's --accept or --reject
python recipe.py ready                             # 9   what is still untested, and the commands to run; changes nothing
python recipe.py score                             # any time after 4a or 4b: the saved checkpoints, scored
```

Stages 1 to 6 and 7d in one command, which also verifies the result: `python recipe.py run --profile 1_7b` (below).

Add `--dry-run` to any stage to print what it would run. Every stage writes `$RECIPE_WORK/records/<stage>.json` (commands, data sha256, MLflow run id, this repository's commit) and logs to `$RECIPE_WORK/logs/`. Those records ship with any weights this recipe produces.

The stages that begin with `row-` add Mandarin. [What each of them does, how long it takes, and how the row is chosen](other-languages.md#what-run-does). With `--profile v0_0_6` they build the released row again, on v0.0.5, with some stages of their own: [Rebuild v0.0.6](rebuild-v0.0.6.md). For another language, use the trainer by itself: [Giving a finished model one language back](other-languages.md#giving-a-finished-model-one-language-back).

### A Mandarin row for a model from somewhere else

For a merged Qwen3-TTS model that you have already, in the voices that `[bake].voices` names. Its `chinese` has to be Cantonese, and it must not have a `cmn` yet. The model itself is only read.

First make `recipe.toml` fit the model. If its voices or their rows are others than the two that we ship, change `voices` under `[bake]`, `speaker_name` under `[train]` and `voices` under `[eval]`. `row-start` refuses a model that does not have exactly the voices of `[bake]`. Do not run `bake`: it would write into your model, and it refuses a link. `python recipe.py check --profile 1_7b` also names what a training needs, such as `CV_ROOT`, `DONOR_IDS` and `SIDON_MODELS`. These stages do not need those.

```bash
export RECIPE_WORK=~/recipe-row                                        # a new folder
mkdir -p "$RECIPE_WORK/train/spk"
ln -s /path/to/your/merged-model "$RECIPE_WORK/train/spk/final_merged"
for s in row-start row-lines row-clips row-train row-choose convert languages; do
  python recipe.py $s --profile 1_7b || break                          # about two and a quarter hours on a 12 GB RTX 3080 Ti, measured once
done
```

The converted files are filed under `key` in `[convert]`. If you have files under that name already, choose another key first.

## What an export holds

Each phase writes a whole model to `train/<phase>/final_merged`. Its `speech_tokenizer` is a link to the base model's folder, because no phase changes it and a copy is 682 MB. So keep `TTS_BASE_MODEL` where it is while you use an export. To move an export to another machine, copy it with links followed (`cp -rL`, `rsync -L`): `hf upload` and other tools that skip links to folders leave the tokenizer out without saying so. On a filesystem without links the trainer refuses before it starts; `copy_speech_tokenizer = true` in `[train]` writes a real copy into each export instead.

## Fetch the models once

They are not downloaded by the stages:

```bash
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir "$TTS_BASE_MODEL"
hf download Qwen/Qwen3-TTS-Tokenizer-12Hz                           # the encode step's codec, from the HF cache
hf download sarulab-speech/sidon-v0.1 feature_extractor_cuda.pt decoder_cuda.pt --local-dir "$SIDON_MODELS"
hf download facebook/w2v-bert-2.0 preprocessor_config.json --local-dir "$SIDON_MODELS/w2v-bert-2.0-fe"
hf download Qwen/Qwen3-ASR-1.7B                                      # the measures' recogniser, from the HF cache
hf download FunAudioLLM/SenseVoiceSmall \
    --local-dir ~/.cache/modelscope/models/iic--SenseVoiceSmall/snapshots/main   # where src/steps.py looks for it
hf download openai/whisper-large-v3 --include "*.json" "*.txt" "model.safetensors"   # about 3 GB: chooses the Mandarin row, and tests the languages
```

Then download [the sentences for the test of every language](#every-language-recipepy-languages), which `run` ends with. `python recipe.py check --profile 1_7b` names whatever is still missing.

Those locations are where the code looks (the HF cache for the tokenizer and Qwen3-ASR; the snapshot directory above for SenseVoice, the aligner and second recogniser). The `w2v-bert-2.0-fe/preprocessor_config.json` the recipe looks for was not fetched by a recorded command; it is a `SeamlessM4TFeatureExtractor` config (80 mel bins, 16 kHz, stride 2), which is what facebook/w2v-bert-2.0 ships. Compare before relying on it.

## One command: `run --profile`

`python recipe.py run --profile NAME` runs `check`, `select`, `cleanup`, `sets`, `train-lang`, `train-spk`, `bake`,
`row-start`, `row-lines`, `row-clips`, `row-train`, `row-choose`, `convert`, `verify` and `languages` in that order, or the
stages in the profile's own `run` list. With `add = false` under `[language_row]` it leaves out the `row-` stages. A profile is a `[profile.NAME]`
table in `recipe.toml` that names only what differs from the tables above it, plus its own `pins`, `release`, `stages`
and `published` tables.

- **Pins.** Before anything runs, the profile must pin the base model's revision, the datasets, each set's selection
  sha256, the trainer's sha256, the runtime commit, and `[train].seed`. A missing pin is refused by name, and so is a
  trainer or runtime that differs from its pin. The base model's revision is checked when `hf download --local-dir`
  recorded it. Each selection is checked right after `select`, unless its pin is `"record"`, which means this build
  establishes it.
- **What is missing** is named before anything starts. If the files cannot be made without it (a path, a clip of your voice, a recogniser, the
  runtime, disk space for the row), nothing is started. It looks whether a file or folder is there, not whether it is whole. If only the test at the end needs it (`FLEURS_ROOT`), the files are made, and
  then the run ends with an error that says nobody has checked their languages.
- **Resume.** A stage is finished when `records/<stage>.json` exists and was written by the same profile. A rerun
  skips finished stages, but never `check` and the last checks (`verify`, `row-verify`, `languages`). The `row-` stages and `convert`
  also count as finished only for the model and the settings that they were made with, and only while the files that they made are
  there and unchanged. A file of the `row-` stages that nothing needs any more may be gone. So another `seed` under
  `[language_row.train]` makes `row-train`, `row-choose` and `convert` again, `add` makes `convert` again, and a second `bake` makes
  all of them again but `row-lines`. A converted file that is damaged or deleted is made again. For any other skipped stage it prints a note when something in `recipe.toml` has changed
  since, outside `[language_row]`, `[convert]` and the tables that only judge finished files. For a new training, give a new `RECIPE_WORK` and another `key` under `[convert]`: the converted files are filed
  under the key, not in `RECIPE_WORK`. The first stage that fails stops the run, which prints that stage's log.
- **Convert.** It writes the q8_0 talker. With `[convert].q4_0 = true` it also writes a Q4_0 talker from the q8_0
  file, using the vendored `scripts/cp_requant.py`. Only the transformer blocks' linear weights become Q4_0; heads,
  embeddings and norms stay q8_0. It then writes `SHA256SUMS`. The 4-bit file
  [loses more endings than the 8-bit one](what-went-wrong.md#the-4-bit-file-came-out-too-early). Each talker gets
  a folder of its own, `<key>` and `<key>-q4_0`, because `render` accepts one talker in a folder. So nothing has to be
  moved by hand. `SHA256SUMS` stays beside the q8_0 file and names both. A 4-bit file that an earlier version left in
  the 8-bit folder is moved.
- **Verify.** It compares `SHA256SUMS` with `[profile.NAME.release]` and reports each file as match, MISMATCH,
  missing or not recorded. On a mismatch, it compares each stage's recorded output digest with
  `[profile.NAME.stages]` and names the first stage that differs. `records/verify.json` holds every stage's digest,
  ready to copy into the profile once a build is released.
- **Requant check.** `python recipe.py requant-check --profile 1_7b --q8 <the published q8_0 talker>` rebuilds the
  Q4_0 talker from the published q8_0 file alone, and compares it with the published Q4_0's sha256.

- **Languages.** The last stage tests every language of every file that `convert` made. A lost language ends the run with an
  error, each time that you give the command. The files stay. **Expect that for the 4-bit file:** v0.0.6's was rejected for Japanese and Portuguese, and that of
  another model for Japanese and Cantonese. In our tests, no 8-bit file with the Mandarin row was rejected. [What the message says and what you can do](other-languages.md#if-the-run-rejects-a-file-at-its-end). A language that is "not shown" is no error, and the run names it.

The `1_7b` profile's release hashes are not recorded yet: this recipe without the register filter has not been
released. `verify` reports its talkers as "not recorded" until they are.

### Expected times on a 12 GB card (RTX 3080 Ti)

| Stage | Time | Source |
|---|---|---|
| `train-lang` | about 7 h on v0.0.5's 62,608 rows; longer now, since the language sets are no longer register-filtered | the v0.0.5 rebuild |
| every other stage, together | about 1 h | the v0.0.5 rebuild, about 8 h end to end |
| the five `row-` stages | about 36 min, measured once | [stage by stage](other-languages.md#what-run-does) |
| `languages` | about 100 min for the two files, measured once, with a second look at six languages | [Every language](#every-language-recipepy-languages) |
| `convert`'s Q4_0 step | 20 s (CPU) | `requant-check` on the published 1.7B q8_0 talker, under WSL |

The other stages have not been timed one by one.

## Every language: `recipe.py languages`

[What it tests and what it cannot hear](release-gate.md#every-language). It needs a CUDA card with 8 GB free, the GGUF runtime, Qwen3-ASR, SenseVoice, Whisper, and sentences. Download the last two once. `run --profile 1_7b` ends with this stage:

```bash
hf download openai/whisper-large-v3 --include "*.json" "*.txt" "model.safetensors"      # about 3 GB, to the HF cache
export FLEURS_ROOT=~/datasets/fleurs                                                    # about 2.3 GB, CC BY 4.0
for x in cmn_hans_cn en_us ja_jp ko_kr de_de fr_fr ru_ru pt_br es_419 it_it yue_hant_hk; do
  hf download google/fleurs --repo-type dataset --revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
      --local-dir "$FLEURS_ROOT" data/$x/dev.tsv data/$x/audio/dev.tar.gz
done
python recipe.py languages --profile 1_7b                    # the files that `convert` made
python recipe.py languages --files MY-q8_0.gguf              # or files that you name
python recipe.py languages --files MY-q4_0.gguf --q8 MY-q8_0.gguf      # a 4-bit file, and the 8-bit one it was made from
```

- **The base with your voice** is what a build is compared with. The stage makes it from `TTS_BASE_MODEL` and the voice rows in your export, and keeps it. If you have the file already, set `BASE_VOICE_GGUF`, and for a build that gets a Mandarin row set it before the first `run`: that base also reads the clips which the row learns from, so another file has the row made again. Files that you name with `--files` are asked for the voices in `[eval].voices`.
- **Cantonese** is compared with v0.0.1, so it needs [`BASELINE_GGUF`](#the-baseline-v001). The Mandarin answer needs a sound check of SenseVoice on people's Cantonese recordings, so keep `yue_hant_hk` in the download.
- **Your own sentences.** Set `LANGUAGE_LINES` to a file with one JSON object a line. `language` is a name from `src/language_text.py`, and `audio` is a recording of a person who reads the sentence. A language needs 24 sentences, or 48 for a second look. Without recordings the stage cannot tell whether the recognisers can score the language.

  ```json
  {"language": "japanese", "text": "...", "audio": "japanese-01.flac"}
  ```

- **If you tuned your model on these sentences**, change `order_word` in `[languages.sentences]`. The stage then picks others. With only `dev` downloaded there are few left in Japanese, Korean and Italian: add `test.tsv` and `audio/test.tar.gz` for those.
- **Where it goes.** Clips, sentences and readings lie in `$RECIPE_WORK/languages`. Each file and voice has a record in `$RECIPE_WORK/records/tests`, without any sentence in it. The command goes on where it was stopped, and a finished run is scored again in seconds.
- **Time.** 100 minutes for two files on a 12 GB RTX 3080 Ti, measured once: 16 for the known answers, 22 for the first look and 61 for a second look at six languages. If all eleven need the second look, about 2 h 45 min, an estimate. One file takes less, and was not timed.

## Lost endings: `recipe.py endings`

[What it tests and what it cannot hear](release-gate.md#lost-endings). It needs a CUDA card with 8 GB free, the GGUF runtime, Qwen3-ASR, SenseVoice, `EVAL_PROSE`, and `BASELINE_GGUF` for the 8-bit file.

```bash
python recipe.py endings --profile 1_7b                               # the files that `convert` made
python recipe.py endings --files MY-q4_0.gguf --q8 MY-q8_0.gguf       # a 4-bit file, and the 8-bit one it was made from
```

- **The prose.** At least 40 passages, and 24 pieces of 36 characters or more. Ours was three stories. With less, the test says what is missing and does not start.
- **Where it goes.** Clips and readings lie in `$RECIPE_WORK/endings`. The command goes on where it was stopped. A rebuilt file is rendered again.
- **Time.** Our own run of the same steps, two files with both looks, took 93 minutes on a 12 GB RTX 3080 Ti.

A 4-bit file is compared with its 8-bit file alone. To publish only the 4-bit one, test the 8-bit file too: [is it ready?](#is-it-ready-recipepy-ready)

## The baseline: v0.0.1

```bash
hf download jmtl/hk-cantonese-cc0-qwen3-tts-GGUF --revision v0.0.1 --local-dir ~/.qwen-tts-gguf/v0.0.1
```

The tests know the file by its sha256 and refuse any other one. [Why, and how to use a baseline of your own](release-gate.md#what-counts-as-v001). If you change `BASELINE_GGUF`, the results from before are stale. Move `$RECIPE_WORK/eval` and `$RECIPE_WORK/pages` away before you render again.

## When a test cannot tell

`languages` and `endings` first try themselves on clips with a known answer. If one comes out wrong, the result is "not shown". The same command then gives the same answer again, because the sentences and the starting numbers are fixed. The reason is in the table:

- **A model or a recording is missing:** set `BASELINE_GGUF`, or download what is named, and run the test again.
- **A known answer came out wrong in `languages`:** let it read other sentences. Change `order_word` in `[languages.sentences]`, or give your own in `LANGUAGE_LINES`. Every language is then read again.
- **A known answer came out wrong in `endings`:** give it other long texts in `EVAL_PROSE`, or more of them.
- **The clips differ too much to say:** more sentences may help. Below 48 in a language there is no second look.

Do this because a known answer was wrong, not because you did not like the result. The record keeps every earlier word, and `ready` shows an earlier rejection.

## The listen: `recipe.py pages` and `recipe.py listened`

`pages` builds one page for the 8-bit file, the 4-bit file and v0.0.1, and one more page for each further voice. Send `page.html` to the listener. Keep `key.json` to yourself.

```bash
python recipe.py listened --code '<the code from the page>'                  # says what was answered; decides nothing
python recipe.py listened --accept hk_voice_343 --why "<why, in a sentence>"     # the owner's decision on the 8-bit file
python recipe.py listened --reject hk_voice_343-q4_0 --why "<why>"               # and on the 4-bit file
```

- **A card starts when the listener asks:** the space bar plays it from the first side, a letter plays that side.
- **Same-clip cards.** `same_clip` under `[pages]` sets how many. They need a blind page with at least three times as many cards. A card can be called different in two ways: a side is chosen, or its sides get different ratings.
- **Old pages** still read: their answer codes have the same form.

## Is it ready? `recipe.py ready`

Set the same paths as for the tests (`EVAL_LINES`, `EVAL_PROSE`, `BASELINE_GGUF`, and `BASE_VOICE_GGUF` if you set it for `languages`). Without them `ready` cannot tell whether the texts or the models have changed, and it says "stale".

[What each result means](release-gate.md#is-it-ready). It takes a few seconds, most of them for hashing the files. The table also goes to `$RECIPE_WORK/records/ready.json`.

```bash
python recipe.py ready --profile 1_7b
python recipe.py ready --files MY-q8_0.gguf MY-q4_0.gguf --q8 MY-q8_0.gguf     # files that you name
```

To publish **only the 4-bit file**, the 8-bit one has to get through `endings` and `languages` as well:

```bash
python recipe.py endings --files MY-q8_0.gguf MY-q4_0.gguf --q8 MY-q8_0.gguf
python recipe.py languages --files MY-q8_0.gguf MY-q4_0.gguf --q8 MY-q8_0.gguf
python recipe.py ready --files MY-q4_0.gguf --q8 MY-q8_0.gguf
```

If the 8-bit file fails one of them, the 4-bit file's row stays open and says why.

`render`, `gate` and `pages` judge the files that this build made. For files that you name, only `languages` and `endings` take `--files`.

### The record that a test leaves

Every test writes one JSON file for each model file and voice: `$RECIPE_WORK/records/tests/<test>--<file>--<voice>.json`. `languages`, `endings`, `gate` and `listened` do. It names the model file by its sha256, the word of the whole test and of each part, what a person set aside, what was compared, and a hash of the material and of the rule. So a record cannot be taken for another file's by mistake, and it is stale once the rule or the sentences change. The records are plain files: nothing stops somebody who edits them. `src/verdicts.py` says what each field is.

## Render languages

`src/gguf_backend.py` takes each of the ten languages Qwen3-TTS has an id for, by name or code, as `--language` on its
command line and as `language=` in `render()`: Chinese `zh`, English
`en`, Japanese `ja`, Korean `ko`, German `de`, French `fr`, Russian `ru`, Spanish `es`, Italian `it`, Portuguese `pt`.
`chinese`, `cantonese`, `zh` and `yue` all send `zh`, which v0.0.5 and v0.0.6 read as Cantonese. The names `cantonese`
and `yue` are this program's own: neither model lists them, so ask another program for `chinese`. A model can name more languages in
its config's `codec_language_id`, and each is asked for by that name. `cmn` and `mandarin` are taken only by a model with
Mandarin on a different row from Cantonese; v0.0.5 has none, so it refuses them. Any other name is refused with the list.
Accepting a name says nothing about how well a checkpoint speaks that language. `python src/test_gguf_language.py` checks
all of this without a trained model.

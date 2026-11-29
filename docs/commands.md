# Commands, in order

Everything runs on Linux or WSL with a CUDA card (the reference machine: a 12 GB RTX 3080 Ti; the language phase took about two hours). Set the paths, then run each stage and read its record before the next.

```bash
pip install -r requirements.txt
bash scripts/build_gguf_runtime.sh                 # qwen3-tts.cpp at the pinned commit + the --serve patch

export RECIPE_WORK=~/recipe-work                   # everything the recipe writes; a native disk, never /mnt
export TTS_BASE_MODEL=~/models/Qwen3-TTS-12Hz-1.7B-Base
export SIDON_MODELS=~/models/sidon-v0.1
export CV_ROOT=~/datasets/cv-yue-22                # or CV_MDC_ARCHIVE=<the MDC .tar.gz>
export CV_ZHHK_MDC_ARCHIVE=~/datasets/mdc/common-voice-scripted-speech-27-0-chines-26ba81db.tar.gz
                                                   # MDC dataset cmu5wp2bp00dgnq07ylmgbnrz, downloaded by you
export DONOR_IDS=~/private/donor-ids.txt           # the donor's Common Voice pseudonym; never in this repository
export LANG_SELECTED_DIR=~/datasets/cv-lang-v22    # or: a set already selected (audio/ + transcripts.tsv): no selector
export SPEAKER_SELECTED_DIR=~/datasets/cv-voice6   #     is run for it, only ingest (see above)
export VOICE_SOURCE=~/models/release-merged        # a merged checkpoint carrying the chosen rows 3000 and 3001
export BASELINE_GGUF=~/.qwen-tts-gguf/v0.0.1       # v0.0.1 converted to GGUF
export EVAL_LINES=~/eval/held-out-lines.jsonl      # {"digest", "text"} per line, 200 lines
export EVAL_PROSE=~/eval/prose                     # <id>.txt: title, blank line, paragraphs; plus about.json

python recipe.py check                             # paths, modules, runtime, free card memory
python recipe.py select                            # 1
python recipe.py cleanup                           # 2   (GPU: Sidon, the codec)
python recipe.py sets                              # 3
python recipe.py train-lang                        # 4a  (GPU; refuses only on MEASURED free memory below
                                                   #      [train].min_free_mib: nvidia-smi x3, then torch; if
                                                   #      neither can measure, WARNING, proceeds, records card_free)
python recipe.py train-spk                         # 4b  (GPU)
python recipe.py bake                              # 5
python recipe.py convert                           # 6
python recipe.py render                            # 7a  (GPU)
python recipe.py gate                              # 7b  (GPU: Qwen3-ASR, the aligner)
python recipe.py card                              # 7c  (GPU: SenseVoice, ECAPA)
python recipe.py pages                             # 8   (GPU: the redraw)
python recipe.py score                             # any time after 4a or 4b: the saved checkpoints, scored
```

Add `--dry-run` to any stage to print what it would run. Every stage writes `$RECIPE_WORK/records/<stage>.json` (commands, data sha256, MLflow run id, this repository's commit) and logs to `$RECIPE_WORK/logs/`. Those records ship with any weights this recipe produces.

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
```

Those locations are where the code looks (the HF cache for the tokenizer and Qwen3-ASR; the snapshot directory above for SenseVoice, the aligner and second recogniser). The `w2v-bert-2.0-fe/preprocessor_config.json` the recipe looks for was not fetched by a recorded command; it is a `SeamlessM4TFeatureExtractor` config (80 mel bins, 16 kHz, stride 2), which is what facebook/w2v-bert-2.0 ships. Compare before relying on it.

# Rebuild v0.0.5

**Check out the tag `v0.0.5` to rebuild it.** Since then the recipe's language sets no longer use the register filter (`require_colloquial`, *Language data is not register-filtered* in [recipe-detail.md](recipe-detail.md)), so the language data this branch selects is not v0.0.5's and its talker md5 will not match.

What reproduces exactly, and what does not:

- **Training is exact.** Seeded training (`seed`, with `fast_kernels = false`) gives bit-identical weights on the same inputs and hardware class. The from-scratch reproduction, a run of this repository at `seed = 2`, reproduced the released talker GGUF, md5 `672040405ec852babf6accc15d82f81a`.
- **The inputs are the open question.** Bit-exact needs the same clips. Common Voice zh-HK 27.0 is selected here from the Mozilla Data Collective archive exactly as the release did. The `yue` 22.0 language set and the donor's 343 clips came from the v0.0.5 build's own selections, which cannot be re-hosted under the Data Collective's terms: a fresh selection from Common Voice gives a close build, not the same one (see [data-provenance.md](data-provenance.md)). `records/select.json` records the sha256 of every set's transcripts, so you can tell which you have.
- **The seed matters.** On long prose, training seeds 1-4 dropped 66, 25, 45 and 51 characters on the same reads (v0.0.1: 16); v0.0.5 is seed 2. Another seed is another model.

![The rebuild, step by step](images/rebuild-flow.svg)

Steps, on Linux or WSL with a CUDA card of 12 GB or more (about 8 hours end to end on an RTX 3080 Ti):

1. **Install and build the runtime:** `pip install -r requirements.txt`, then `bash scripts/build_gguf_runtime.sh`.
2. **Fetch the models** ([commands.md](commands.md)): the base, the codec, Sidon, Qwen3-ASR, SenseVoice.
3. **Get the data:** Common Voice `yue` and `zh-HK` 27.0 from the [Mozilla Data Collective](https://datacollective.mozillafoundation.org), under its terms (no re-hosting, no speaker identification). Point `CV_ROOT` or `CV_MDC_ARCHIVE`, and `CV_ZHHK_MDC_ARCHIVE`, at them; `DONOR_IDS` names the donor's Common Voice pseudonym (a private file, never in a repository).
4. **The voice rows (`VOICE_SOURCE`):** build the released model from its adapter and point `VOICE_SOURCE` at it. Its rows 3000 and 3001 are bit-identical to the ones the release baked (checked 2026-10-25):

   ```bash
   hf download jmtl/hk-cantonese-cc0-qwen3-tts --revision v0.0.5 --local-dir ~/models/hk-cantonese-v005-adapter
   python ~/models/hk-cantonese-v005-adapter/scripts/apply_adapter.py --base "$TTS_BASE_MODEL" \
       --adapter ~/models/hk-cantonese-v005-adapter --out ~/models/hk-cantonese-v005
   export VOICE_SOURCE=~/models/hk-cantonese-v005
   ```

5. **The baseline (`BASELINE_GGUF`):** the measures compare every build with v0.0.1: `hf download jmtl/hk-cantonese-cc0-qwen3-tts-GGUF --revision v0.0.1 --local-dir ~/.qwen-tts-gguf/v0.0.1`.
6. **Evaluation material (`EVAL_LINES`, `EVAL_PROSE`):** your own held-out lines and prose, never training text. The gate is relative (the candidate against v0.0.1 on the same material), so any fair set works.
7. **Run the stages** in order ([commands.md](commands.md)) and read each stage's `records/<stage>.json` before the next. Training is the `train-lang` stage, about 7 hours; the rest is minutes to an hour each.
8. **Check:** after `convert`, compare the talker md5 with `672040405ec852babf6accc15d82f81a`. Equal means you have v0.0.5; different means different inputs or seed, and the gate (`gate`, `card`) tells you how it compares with v0.0.1.

## The released voice on the untouched base

v0.0.5's package keeps its Cantonese weight changes apart from its voice rows, so `hk_voice_343` can speak on the public base alone: the base model as published, Mandarin and all, in this voice, with no Cantonese training. It runs on a CPU in under a minute and peaked at 12 GB of memory here:

```bash
hf download jmtl/hk-cantonese-cc0-qwen3-tts --revision v0.0.5 --local-dir ~/models/hk-cantonese-v005-adapter
mkdir -p ~/models/base-hk-voice && ln -s "$TTS_BASE_MODEL/speech_tokenizer" ~/models/base-hk-voice/   # saves 682 MB
python scripts/apply_adapter.py --base "$TTS_BASE_MODEL" --adapter ~/models/hk-cantonese-v005-adapter \
    --out ~/models/base-hk-voice --voice-only
python src/gguf_backend.py --convert ~/models/base-hk-voice --key base-hk-voice       # q8_0 GGUF
```

Use this repository's `scripts/apply_adapter.py` for it: the copy inside the v0.0.5 package has no `--voice-only`. The build ends by comparing itself with the base: every tensor must be the base's byte for byte except rows 3000 and 3001 of the codec embedding, which must be the released ones, and the speaker encoder, which is dropped. `model.safetensors` came out as sha256 `73bc093786e152b09c85cc8d5f909840bf151eef536a440209ea63aa35b47f8e`. `python scripts/test_apply_adapter.py` tests this on a small made-up model, and plants faults the comparison must refuse.

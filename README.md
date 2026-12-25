# qwen3-tts-cantonese-recipe

The recipe that builds **[hk-cantonese-cc0](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts)**, a Hong Kong Cantonese voice for [Qwen3-TTS 12Hz 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), from the data up: selection, cleanup, both LoRA training phases, the voice bake, GGUF conversion, the release gate and the listening pages, as one pipeline run stage by stage from a clean checkout. Code and configuration only: no audio, transcripts, clip ids, manifests or weights. You download Common Voice yourself.

| Release | Weights | This repository |
|---|---|---|
| **v0.0.5** (2026-10-25) | [adapter](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts) · [GGUF](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts-GGUF) (tag `v0.0.5` on both) | tag `v0.0.5`, `recipe.toml` with `seed = 2` |
| **v0.0.6** (2026-12-25) | [adapter](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts) · [GGUF](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts-GGUF) (tag `v0.0.6` on both) | tag `v0.0.6`, `recipe.toml` with `released = "a"` |

v0.0.6 adds Mandarin, under the name `cmn`, because our training for v0.0.5 had lost it and we noticed only after the release: [what went wrong](docs/what-went-wrong.md).

## Quick start: one command

Set the paths ([docs/commands.md](docs/commands.md) lists them and the models to fetch), then:

```bash
pip install -r requirements.txt
bash scripts/build_gguf_runtime.sh                 # the pinned GGUF runtime
python recipe.py run --profile 1_7b --dry-run      # every stage's command, and the pins checked; runs nothing
python recipe.py run --profile 1_7b                # select > cleanup > sets > train > bake > convert > verify
```

`run` checks the profile's pinned inputs first (base model revision, trainer, runtime, seed, and each set's selection
once selected), and refuses an unpinned one by name. It writes `qwen-talker-<key>-q8_0.gguf`, the Q4_0 talker made
from it, and a `SHA256SUMS`, then `verify` compares them with the profile's recorded release hashes. Rerun it to resume
after the last finished stage; a failing stage stops the run and names its log. The stages one by one, with their
times, are in [docs/commands.md](docs/commands.md).

`run` builds the files and does not test how they speak. Before you publish, ask what is missing:

```bash
python recipe.py ready --profile 1_7b              # a table of every file, voice and test, then what to do next
```

`ready` ends with an error while a test is missing, belongs to an older file, or rejects the build, and it prints the commands to
run, in order. It also asks whether a person has listened. [How it decides](docs/release-gate.md#is-it-ready).

This profile trains on Cantonese alone, as v0.0.5 did, so the model most likely loses its Mandarin. `ready` does not let that pass:
[`recipe.py languages` checks it](docs/release-gate.md#every-language), with every other language that the file lists.

## Three ways in

![Use the voice, rebuild v0.0.5, or build your own voice](docs/images/three-doors.svg)

**Use the voice.** You do not need this repository, unless you want v0.0.6's Mandarin from the GGUF. Take the [GGUF](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts-GGUF) for [qwen3-tts.cpp](https://github.com/Danmoreng/qwen3-tts.cpp) or [Qwen-TTS Studio](https://github.com/hobpond/qwen-tts-studio), or the [adapter](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts) for Python; both cards say how. The speaker is `hk_voice_343`. To render it, use [ggtts](https://github.com/dandelion-love/ggtts). ggtts 1.1.3 and earlier cannot ask for v0.0.6's Mandarin. The adapter in Python can, and so can the patched qwen3-tts.cpp that `scripts/build_gguf_runtime.sh` in this repository builds.

**Rebuild v0.0.5.** Check out the tag `v0.0.5` and follow [docs/rebuild-v0.0.5.md](docs/rebuild-v0.0.5.md). Seeded training is bit-exact on the same inputs; the talker md5 to match is `672040405ec852babf6accc15d82f81a`. About 8 hours end to end on an RTX 3080 Ti.

**Build your own voice.** The recipe also builds on the 0.6B base, including full fine-tuning on a 12 GB card. See [docs/building-on-0.6b.md](docs/building-on-0.6b.md). On the 1.7B base, leave `VOICE_SOURCE` unset and name clips for every voice in `[bake].voice_audio`; otherwise the bake copies our voice over yours.

## Where to go next

- [What went wrong](docs/what-went-wrong.md): our mistakes, how we found them, and what to check in your own build.
- [The recipe in detail](docs/recipe-detail.md): the eight stages, why each piece is there, and why language data is not register-filtered.
- [Rebuild v0.0.5](docs/rebuild-v0.0.5.md): what reproduces exactly, the steps in order, and the released voice on the untouched base.
- [Rebuild v0.0.6](docs/rebuild-v0.0.6.md): v0.0.5 with a Mandarin row, step by step.
- [Where the data starts](docs/data-provenance.md): the three sets, and what can and cannot be re-selected.
- [Commands, in order](docs/commands.md): every stage, the model downloads, and what each stage records.
- [The release gate](docs/release-gate.md): the tests that every file must pass, the owner's listen, and how `recipe.py ready` puts them together.
- [Measuring](docs/measuring.md): scoring saved checkpoints, and the story render checks.
- [Building on the 0.6B base](docs/building-on-0.6b.md): the 0.6B build, and full fine-tuning on a 12 GB card.
- [Keeping the other languages](docs/other-languages.md): training each language under its own id, off by default.
- [Open items](docs/open-items.md): what is still a table, not code.
- [The clean room](docs/clean-room.md): the rule before every commit, and what was checked.

## Licence

Apache-2.0 (`LICENSE`); third-party components and what is fetched rather than shipped are in `NOTICE`.

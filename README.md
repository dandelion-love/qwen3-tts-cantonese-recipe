# qwen3-tts-cantonese-recipe

The recipe that builds **[hk-cantonese-cc0](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts)**, a Hong Kong Cantonese voice for [Qwen3-TTS 12Hz 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), from the data up: selection, cleanup, both LoRA training phases, the voice bake, GGUF conversion, the release gate and the listening pages, as one pipeline run stage by stage from a clean checkout. Code and configuration only: no audio, transcripts, clip ids, manifests or weights. You download Common Voice yourself.

| Release | Weights | This repository |
|---|---|---|
| **v0.0.5** (2026-10-25) | [adapter](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts) · [GGUF](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts-GGUF) (tag `v0.0.5` on both) | tag `v0.0.5`, `recipe.toml` with `seed = 2` |

## Three ways in

![Use the voice, rebuild v0.0.5, or build your own voice](docs/images/three-doors.svg)

**Use the voice.** You do not need this repository. Take the [GGUF](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts-GGUF) for [qwen3-tts.cpp](https://github.com/Danmoreng/qwen3-tts.cpp) or [Qwen-TTS Studio](https://github.com/hobpond/qwen-tts-studio), or the [adapter](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts) for Python; both cards say how. The speaker is `hk_voice_343`. To render it, use [ggtts](https://github.com/dandelion-love/ggtts).

**Rebuild v0.0.5.** Check out the tag `v0.0.5` and follow [docs/rebuild-v0.0.5.md](docs/rebuild-v0.0.5.md). Seeded training is bit-exact on the same inputs; the talker md5 to match is `672040405ec852babf6accc15d82f81a`. About 8 hours end to end on an RTX 3080 Ti.

**Build your own voice.** The recipe also builds on the 0.6B base, including full fine-tuning on a 12 GB card. See [docs/building-on-0.6b.md](docs/building-on-0.6b.md).

## Where to go next

- [The recipe in detail](docs/recipe-detail.md): the eight stages, why each piece is there, and why language data is not register-filtered.
- [Rebuild v0.0.5](docs/rebuild-v0.0.5.md): what reproduces exactly, and the steps in order.
- [Where the data starts](docs/data-provenance.md): the three sets, and what can and cannot be re-selected.
- [Commands, in order](docs/commands.md): every stage, the model downloads, and what each stage records.
- [The release gate](docs/release-gate.md): the tests a candidate must pass, and the owner's listen.
- [Measuring](docs/measuring.md): scoring saved checkpoints, and the story render checks.
- [Building on the 0.6B base](docs/building-on-0.6b.md): the 0.6B build, and full fine-tuning on a 12 GB card.
- [Open items](docs/open-items.md): what is still a table, not code.
- [The clean room](docs/clean-room.md): the rule before every commit, and what was checked.

## Licence

Apache-2.0 (`LICENSE`); third-party components and what is fetched rather than shipped are in `NOTICE`.

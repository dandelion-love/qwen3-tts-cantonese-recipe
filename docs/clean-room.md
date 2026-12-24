# The clean room

Before every commit:

```bash
python scripts/check_clean_room.py --staged
```

It refuses inlined or binary audio, opaque payloads, `audio_codes` arrays, corpus clip paths, speaker ids and donor names, whatever the file extension (checked: a staged `notes.md` holding a manifest row and a listening page renamed `.md` are both refused). A bare line of Cantonese is only flagged REVIEW, because no scanner can tell a transcript from prose about Cantonese; for those the line is `.gitignore`, which blocks text, tables, JSON and JSONL along with media, weights and pages by extension. There is no hook: running it is the rule.

## What was checked, and what was not

Checked without a GPU (2026-10-22): every module imports; every stage's `--dry-run` prints its commands; the CPU self-tests pass (`scripts/check_clean_room.py`, `scripts/check_publishable.py`, `src/gguf_backend.py`, `src/bake_voices.py`, `src/render_short.py`, `src/skipped_text.py`, `src/select_mdc.py`, `src/release_gate.py`, `src/checkpoint_card.py`, `trainer/test_voice_bank.py`, `trainer/test_epoch_accounting.py`; since 2026-11-05 `src/test_card_memory.py`, the free-memory probe with faked failures; since 2026-12-24 `src/test_added_row.py`, every `row-*` stage on a small made-up model; since 2026-11-27 `src/test_register_filter.py`, the register filter's refusals on language sets); `cleanup` and `sets` ran end to end on synthetic yue, zh-HK and speaker clips with Sidon and the codec replaced by CPU stand-ins (the language set came out as the yue rows then the zh-HK rows, zh-HK trimmed and not padded); the standard page built from a synthetic clip and round-tripped a code. Checked against the stored D1 layers and the v0.0.1 layers (D1 is the build behind v0.0.1), `src/release_gate.py` reproduced every number of the earlier gate read and the card reproduced the earlier card. The cleanup steps' code hashes equal the D1 build's (sidon and tails differ only in where their helpers live); the trainer is the file that trained D1, byte for byte, apart from one argument guard; and `train-lang --dry-run` and `train-spk --dry-run` print exactly the flags of D1's and H1's recorded commands, paths aside, with the language phase reading the concatenated `lang-yue-zhhk.jsonl`. Read-only on the stored H1 layers (H1 is the build behind v0.0.5), the gate reads A7 at -0.828 dB (matching H1's recorded -0.828), fires it, and with the owner's waiver reports it as `waived_vetoes` and returns OBJECTIVELY_BETTER.

**The `v0_0_6` profile has been run whole**, twice, on an RTX 3080 Ti on 2026-12-24: it renders, reads back, trains one row and converts. [What came out](rebuild-v0.0.6.md#can-you-get-the-same-file).

**The full recipe, which also trains the Cantonese, was not run for these checks**: Sidon, the codec, that training, its conversion, rendering, ASR and alignment, or any page with real audio. Its own from-scratch run is in [Rebuild v0.0.5](rebuild-v0.0.5.md). Acceptance is a from-scratch run of these commands that passes the gate and the owner's listen.

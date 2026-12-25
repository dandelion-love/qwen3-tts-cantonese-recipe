# Building on the 0.6B base

The recipe trains the 1.7B base by default. To build on `Qwen/Qwen3-TTS-12Hz-0.6B-Base` instead:

![Point at the 0.6B base, derive each voice, convert](images/build-0.6b.svg)

1. Point `[paths].base_model` (`TTS_BASE_MODEL`) at the 0.6B base and set `[train].model_size = "0b6"`. Every size check reads that one value: the base before the language phase starts, each phase's export, the bake and the conversion. A `config.json` with no `tts_model_size` is refused whatever the setting, because Qwen-TTS Studio's converter reads a missing size as `0b6` and would mislabel a 1.7B model without a word.
2. Give each voice's clips in `[bake].voice_audio` (`hk_voice_343 = ["/path/clip.flac", ...]`). The 0.6B talker's codec embedding is 1024 wide; the released voice rows are 2048 wide, so they cannot be copied and no slice of one is the same voice. `bake_voices.py` refuses the copy and instead runs the 0.6B speaker encoder (from the language export, which keeps it) over the clips at 24 kHz and writes the fp32 mean, the same arithmetic the speaker phase uses for row 3000. For one of our voices, the mean of many clips [measured flatter than one clip](what-went-wrong.md#an-averaged-voice-was-flatter), so try both. A voice with neither a same-width source row nor clips is refused. `VOICE_SOURCE` may stay unset when every voice has clips. Every voice in `[bake].voices` needs clips, including row 3001.
3. Set `q4_0 = false` in `[convert]`. By default the stage also makes a 4-bit file, for either size, and we have released none for the 0.6B. `recipe.py convert` then converts with the same pinned runtime; its converter handles both sizes. A 0.6B `custom_voice` export converts without voice instructions (the converter enables them on `1b7` only).

`run` also adds a Mandarin row on this base ([how](other-languages.md#what-run-does)). That has never been tried on the 0.6B. If no step gets through, the run stops and says so, and `add = false` under `[language_row]` leaves the row out.

`python src/test_model_size.py` checks the size setting and the bake command; `python src/bake_voices.py --self-test` checks the copy, the refusals and the derivation against a 1024-wide target with a small real speaker encoder.

## Full fine-tuning on a 12 GB card

The release recipe trains LoRA. The trainer also runs a full fine-tune (`--full_ft`, with `--full_ft_scope` and `--full_ft_precision`), and two options exist to fit the 0.6B base on a 12 GB card:

- `--full_ft_optimizer adamw8bit` stores both AdamW moments as 8-bit blockwise codes (bitsandbytes `AdamW8bit`). With `--full_ft_precision bf16_master_fp32` the weights stay bf16, the masters fp32, and only the moments are 8-bit; with `--offload_master` the masters and that 8-bit state live in host RAM. Install it with `pip install -r requirements-8bit.txt` (bitsandbytes 0.50.2, which leaves torch 2.4.1 as it is). Without bitsandbytes the trainer refuses; it never falls back to fp32 moments.
- `--freeze_text_embedding` keeps the talker's text embedding table (151,936 x 2,048 = 311.2M parameters on the 0.6B base) frozen: no gradient, no optimizer state, no master, and the checkpoint carries it unchanged.
- `--full_ft_precision bf16_sr` (with `--full_ft_optimizer adamw8bit`) drops the fp32 masters: the weights stay bf16 and each update is rounded back to bf16 stochastically, so updates too small for round-to-nearest are kept on average. `python trainer/test_full_ft_sr.py` checks the rounding and the update on CPU.

Per trainable parameter that is about 10 bytes (bf16 weight and gradient, fp32 master, 8-bit moments) against 16 with fp32 moments. `python trainer/test_full_ft_optim.py` checks both options on a tiny model on CPU (`FULLFT_TEST_DEVICE=cuda` runs the same steps on the GPU). Since these options, the trainer differs from the one that trained the release by more than the argument guard named under "What was checked" in [clean-room.md](clean-room.md); the LoRA path is unchanged (it builds the same `AdamW`).

Measured on the 0.6B base on an RTX 3080 Ti (12 GB, under WSL, with a desktop holding 1.7 to 4.8 GB of the card). Settings: `--full_ft_scope all --freeze_text_embedding --gradient_checkpointing --full_ft_optimizer adamw8bit`, lr 2e-6, gradient accumulation 1, 594.6M trainable parameters, a 192-clip slice of 4 to 9.6 s clips (mean 5.1 s). Peak memory is what torch reports for the process (allocated / reserved). Step times are upper bounds, because other CPU-heavy jobs were running on the same machine.

![Peak reserved memory, GiB, by precision and batch](images/full-ft-memory.svg)

| `--full_ft_precision` | batch | peak GiB (alloc / reserved) | s/step | samples/s |
|---|---|---|---|---|
| `bf16_master_fp32` | 1 | 8.49 / 8.78 | 0.79 | 1.27 |
| `bf16_master_fp32` | 2 | 8.51 / 8.72 | 0.84 | 2.37 |
| `bf16_master_fp32` | 8 | 8.66 / 9.80 | 1.34 | 5.98 |
| `bf16_sr` | 1 | 4.11 / 4.37 | 0.98 | 1.02 |
| `bf16_sr` | 8 | 4.37 / 5.36 | 1.02 | 7.87 |

- With fp32 masters the optimizer step takes about 0.15 s. With `bf16_sr` it takes about 0.30 s, because each tensor is widened to fp32 for its own update.
- Over 200 steps at batch 1, `bf16_master_fp32` reached 8.90 GiB reserved, so on a 12 GB card shared with a desktop it has almost no room to batch. `bf16_sr` leaves several GiB free at batch 8.
- At lr 2e-6, after 200 steps, 40% of the trainable weights' bf16 values had changed with fp32 masters and 62% with `bf16_sr`. A weight's bf16 value changes only when its update crosses a rounding step, so that fraction grows with steps.

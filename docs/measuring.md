# Measuring

## Scoring saved checkpoints

`recipe.py score` (`src/score_checkpoints.py`, settings in `[score]`) scores every `step-<N>` a phase saved, and its `final_merged`, **after** training, from disk. Training is never paused for it: a paused and resumed full fine-tune is not the same run, and a render beside training slows a 12 GB card's steps about threefold. It refuses while a trainer process is running on this host (`--beside-training` overrides and is recorded; it cannot see a trainer in another OS or VM, or another GPU job). The trainer keeps only the newest `step-<N>` unless the phase is given `--keep_step_checkpoints` (`[train].language_extra` or `speaker_extra`); each one is a whole model, so budget the disk: the stage prints each checkpoint's size and the total first.

![From saved checkpoints to a scored summary](images/scoring-flow.svg)

Each checkpoint is refused by name if it is missing or partial (an unfinished `step-<N>.tmp`, no `resume_state.json`, a truncated weights file); otherwise its weights are written over a copy of the model the phase started from (LoRA folded in, every key and dtype checked), a fixed voice is baked into that copy if `[score].bake` names one, and it is converted to GGUF and renders your lines (`[score].lines`, JSONL `{"digest", "text"}`) at the same per-clip seeds as `render`. A speaker phase's steps are scored in their own voice (the running mean each step saved); a copy given a voice is marked `custom_voice` in that copy only. The untrained starting model is scored first as the step-0 `base` row, and every reading carries its difference from it. Qwen3-ASR then judges every clip, on the release gate's script fold (OpenCC required). Per checkpoint it writes CER (mean, median) and the runaway, silence and skipped-text rates (uncalibrated thresholds, so read them against the base row) to `$RECIPE_WORK/scores/<phase>/summary.json` and to MLflow (`scores/<phase>/mlflow.db`, step N). The backend is recorded on every clip, and a run mixing backends is refused.

**The no-op floor.** One checkpoint (the last, by default) is scored twice, and the difference between the two scorings is reported beside every reading (`<measure>_floor` in MLflow). `floor_mode = "reseed"` renders the second scoring at fresh seeds, so the floor is draw-to-draw noise; `"repeat"` uses the same seeds and reads zero on GGUF. A difference between checkpoints inside the floor means nothing.

**An extra scorer** is `[score].scorer = "module:function"` (or `--scorer`): imported only when set, called once per scoring with the clips and their transcripts, its numbers logged as `hook/<name>` with their floor. The measures, yours included, report; they never choose a checkpoint. `python src/test_score_checkpoints.py` is the CPU test.

## Story render checks

The recipe's [story judge at fd625d6](https://github.com/dandelion-love/qwen3-tts-cantonese-recipe/blob/fd625d6e1e9efa6d29dccb4191dd097016c09407/src/render_story.py) classifies speech-span seconds per counted character, with the near-silent bar at 0.07. It is a duration check, not a loudness measurement. A separate passage check (`tts_api.defects`) exists outside this repository; it is not present here, so no mapping between the two judges is claimed. `python src/test_story_judge.py` checks the recipe threshold and a planted change to 0.08.

Story renders keep the first draw by default. `--redraw N` requires an explicit `--published-demo`; the manifest records that choice and, for each chunk, which draw was kept and why. The checkpoint card refuses redrawn reads. The demo flag is the caller's declaration, not proof of publication.

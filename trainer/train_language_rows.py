# SPDX-License-Identifier: Apache-2.0
"""Give a finished model one more language by training that language's row alone, with every weight frozen.

    python trainer/train_language_rows.py train  --start MODEL --language_plan PLAN.json --speaker VOICE \
        --train_jsonl TRAIN.jsonl --dev_jsonl DEV.jsonl --out RUN --seed 1 --opening_frames 2 --max_opening_loss 3
    python trainer/train_language_rows.py export --start MODEL --run RUN --step 200 --out MODEL2

The renderer names a language with one row of `talker.model.codec_embedding` (see languages.py). A model fine-tuned on
one language can lose another while that other language's row is still the base's: the weights moved under it. This asks
whether a different vector in that one place brings the language back. MODEL2 is MODEL with one new row and its names in
config.json, and nothing else, so everything MODEL already does comes out as it did.

THE PLAN is languages.py's, with every trained row a new one:

    {"names": {"cmn": 2087, "mandarin": 2087}, "copy": {"cmn": "chinese"}, "train": ["cmn"]}

`copy` is the vector the row starts from. It is read from --start, or from --copy_from: another checkpoint, such as the
public base. A plan that trains a row --start already names is refused: that would change a language it already has.

WHAT IS TRAINED. One fp32 parameter per row (languages.attach_rows). Everything else is frozen, the optimizer holds that
parameter alone, and the frozen weights are hashed before and after training. The loss is the talker's, on each clip's
first codebook, as in the main trainer; --sub_talker_weight adds the code predictor's. There is no weight decay: decay
pulls a row towards zero, and zero is no language at all.

THE ROW'S LENGTH IS BOUNDED, by default to the longest language row --start names. With Adam and no decay the row's
length only drifts up, by about the learning rate times the square root of (width x steps). The model has only ever read
language rows of one size (1.05 to 1.27 in the public 1.7B base). A longer one is a prompt it has not seen, added to
every sequence, and a loss on short clips would not show the harm. In the 1.7B base `chinese`, the usual start, is itself
the longest, so from there the bound acts on most steps (287 and 295 of 300 in the recorded runs) and the row turns
rather than grows. `cos` in the log says how far it has turned from the start: 66 to 69 degrees at those runs' saved steps.

THE SETTINGS, 300 steps of 8 clips at a learning rate of 3e-3, are those of the recorded runs on the full-size model
(docs/other-languages.md). They worked there. No other rate was trained to the end, so nothing says they are the best.

THE CLIPS HAVE TO BEGIN WHERE THE MODEL BEGINS. A model that made its own clip usually starts it with a few frames of
near silence, and usually with the same codes. If those frames are cut off the token stream, as edge silence is cut off
sound, the first codes left are ones the model hardly ever says first. A row trained on such clips lost the first
character of 24 of 119 takes. Trained on the same clips left whole, with the same settings, two seeds lost it in 0 of 120
each. So train on the tokens from the first frame on.

THE OPENING CHECK. Before the first step the starting row's loss on the first two frames is measured, on the held-out
clips and on up to 16 training clips spread evenly over the file. Over 3 a frame, it prints a warning. On the full-size
model the held-out clips cost 22.8 when they were cut and 0.47 when they were whole. --max_opening_loss X refuses the clips
instead, if either set is over X. --opening_frames N makes it the first N frames, and also logs that loss for the held-out
clips at every checkpoint. The check draws no random number and changes no step. It says that the clips begin like the model
does, not that a row trained on them will.

THE DRAW. Which clips each step sees depends only on --seed and the step, so a killed run continues exactly where it
was: give the same command again. A run folder made with other data, another model or other settings is refused.
Checkpoints are a few tens of KB, so all of them are kept, step 0 included: that one is the untrained copy.

    RUN/run.json               what was asked, with the hash of every input
    RUN/log.jsonl              the opening check; per step: loss, gradient, row length; per checkpoint: loss on --dev_jsonl
    RUN/step-000100/           the row and its optimizer state
    RUN/done.json              written last
    RUN/unusable.json          only if a frozen weight changed: nothing trains on from this folder or exports from it

THE EXPORT copies MODEL's file, writes the row's bytes, and then compares the two files byte for byte. Any difference
outside those bytes, or in config.json beyond the new names, removes the export. language_rows.safetensors in it is what
a LoRA package of MODEL needs to carry the language too. It holds the new row and every language row MODEL had gained
before, and is read back and compared with the table.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import itertools
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import languages as lg  # noqa: E402
from dataset import TTSDataset  # noqa: E402

TABLE = "talker.model.codec_embedding.weight"
STATE_FILE, STATE_JSON, RUN_JSON, LOG, DONE = "row_state.safetensors", "state.json", "run.json", "log.jsonl", "done.json"
UNUSABLE, LINK_CHECK = "unusable.json", ".link-check"
FORMAT = 1
OPENING_FRAMES, OPENING_LIMIT, OPENING_SAMPLE = 2, 3.0, 16      # the opening check: frames, the loss it warns over, training clips
CODEBOOKS = 16
PLAN_FORM = '{"names": {"cmn": 2087}, "copy": {"cmn": "chinese"}, "train": ["cmn"]}'
ROW_FORM = 'a JSON object with "text", "language" (such as "cmn") and "audio_codes", a list that has 16 codes for each frame'


class RowTrainingError(SystemExit):
    """A run or an export that would not be what it says."""


def read_json(path, then: str = "Put the file back, or give the right path") -> dict:
    """`then`: what to do when it is not there or cannot be read."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise RowTrainingError(f"cannot read {path}: {exc.strerror}. {then}") from None
    except ValueError as exc:
        raise RowTrainingError(f"{path} is not valid JSON: {exc}. {then}") from None


def read_run(run: Path, then: str) -> dict:
    record = read_json(run / RUN_JSON, then)
    asked = record.get("settings") if isinstance(record, dict) else None
    if not isinstance(asked, dict) or not {"plan", "start_sha256"} <= asked.keys() or "fingerprint" not in record:
        raise RowTrainingError(f"{run / RUN_JSON} does not say what was trained. {then}")
    return record


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def model_file(checkpoint) -> Path:
    path = Path(checkpoint) / "model.safetensors"
    if not path.is_file():
        raise RowTrainingError(f"{path} is not there: this mode works on a merged model in one safetensors file. Give the "
                               "folder of such a model")
    return path


def config_of(checkpoint) -> dict:
    """The model's config.json, once it is known to have what this file reads from it."""
    model_file(checkpoint)
    path = Path(checkpoint) / "config.json"
    config = read_json(path, "Give the folder of a finished merged model")
    try:
        lg.Languages({}, config)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RowTrainingError(f"{path} is not the config of a Qwen3-TTS model ({exc!r}). Give the folder of a finished "
                               "merged model") from None
    return config


def check_links(start, folder: Path) -> None:
    """An export links to --start's speech tokenizer (682 MB). Make one link and remove it, before any work is lost."""
    if not (Path(start) / "speech_tokenizer").is_dir():
        return
    link = folder / LINK_CHECK
    try:
        link.unlink(missing_ok=True)
        os.symlink(folder, link, target_is_directory=True)
        link.unlink()
    except OSError as exc:
        if exc.errno == errno.EACCES:
            raise RowTrainingError(f"cannot write in {folder} ({exc.strerror}). Give an --out in a folder you can write to") from None
        raise RowTrainingError(f"cannot make a symbolic link in {folder} ({exc.strerror}), and an export links to "
                               f"{Path(start) / 'speech_tokenizer'}. Give an --out on a disk that has links") from None


# ---------------------------------------------------------------------------------------------------------- the plan
def plan_for(plan_path, start) -> lg.Languages:
    config, form = config_of(start), f"A plan looks like {PLAN_FORM}"
    plan = read_json(plan_path, form)
    try:
        langs = lg.Languages(plan, config)
    except lg.LanguagePlanError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RowTrainingError(f"{plan_path} is not a plan ({exc}). {form}") from None
    if langs.applied_before or not langs.copies:
        raise RowTrainingError(f"{start} already carries every name in the plan, or the plan copies nothing: there is no "
                               "new row to train. Name a new row and copy a vector to it, or start from the model as it "
                               "was before")
    new = set(langs.new_names.values()) - set(langs.named_before)
    if not langs.trained or not set(langs.trained) <= new:
        raise RowTrainingError(f"`train` is rows {langs.trained}; it has to name new rows only ({sorted(new)}). Any other "
                               "row is a language the model already has")
    if {t for t, _ in langs.copies} != set(langs.trained):
        raise RowTrainingError(f"`copy` writes rows {sorted(t for t, _ in langs.copies)} and `train` trains "
                               f"{langs.trained}: each new row needs one starting vector, and nothing else may be written")
    if new - set(langs.trained):
        raise RowTrainingError(f"names point at rows {sorted(new - set(langs.trained))}, which nothing trains")
    return langs


def table_of(checkpoint) -> torch.Tensor:
    path = model_file(checkpoint)
    try:
        with safe_open(str(path), framework="pt") as f:
            return f.get_tensor(TABLE)
    except (SafetensorError, OSError) as exc:
        raise RowTrainingError(f"{path} cannot be read as a Qwen3-TTS model ({exc}). Build or download it again") from None


def starting_table(langs: lg.Languages, start, copy_from=None) -> torch.Tensor:
    """`start`'s table with the plan's starting vectors in it. Every rule of languages.py applies, the unused-row one
    included."""
    table = table_of(start)
    out = table.clone()
    langs.write_copies(out)
    if copy_from is not None:
        other = table_of(copy_from)
        if other.shape[1] != table.shape[1]:
            raise RowTrainingError(f"--copy_from has rows of {other.shape[1]} values and --start of {table.shape[1]}")
        for t, s in langs.copies:
            out[t] = other[s].to(out.dtype)
    return out


# ---------------------------------------------------------------------------------------------------------- the data
class RowDataset(TTSDataset):
    """The trainer's dataset without the reference audio: the voice is a baked row here, so no clip is opened."""

    def __getitem__(self, idx):
        item = self.data_list[idx]
        ids = self._tokenize_texts(self._build_assistant_text(item["text"]))
        return {"text_ids": ids[:, :-5], "audio_codes": torch.tensor(item["audio_codes"], dtype=torch.long),
                "ref_mel": torch.zeros(1, 1, 1), "language_id": self.languages.id_of(item.get("language"))}


def named(langs: lg.Languages, rows) -> str:
    """The first name of each row, for a message."""
    return " and ".join(f'"{next(n for n, r in langs.ids.items() if r == row)}"' for row in sorted(rows))


def read_rows(path, langs: lg.Languages, codes: int) -> list[dict]:
    """The clips of one file, refused by line if any could not be trained on. `codes`: how many a codebook has."""
    rows, at = [], []
    try:
        with open(path, encoding="utf-8-sig") as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise RowTrainingError(f"{path}, line {n} is not valid JSON: {exc}. A row is {ROW_FORM}") from None
                    at.append(n)
    except (OSError, UnicodeDecodeError) as exc:
        raise RowTrainingError(f"cannot read {path}: {exc}. Give a UTF-8 file with one JSON row a line") from None
    if not rows:
        raise RowTrainingError(f"{path} has no rows. A row is {ROW_FORM}")

    def refuse(bad, what: str) -> None:
        if ix := [i for i, r in enumerate(rows) if bad(r)]:
            raise RowTrainingError(f"{path}: {len(ix)} of {len(rows)} rows (first: line {at[ix[0]]}) {what}")

    refuse(lambda r: not isinstance(r, dict), f"are not JSON objects. A row is {ROW_FORM}")
    langs.check_rows(rows, str(path))
    new = named(langs, langs.trained)
    refuse(lambda r: langs.id_of(r.get("language")) is None,
           f'name no language, so they are not in a trained language. Add "language" to each row that is in one: {new}')
    refuse(lambda r: langs.id_of(r["language"]) not in langs.trained,
           f'are not in a trained language, {new}. If a clip is in one, give that name as its "language", also when another '
           "model read it as `chinese`. Leave out the others: they cannot reach the row")
    refuse(lambda r: not isinstance(r.get("text"), str) or not r["text"].strip() or not r.get("audio_codes"),
           f"have no text or no audio codes. A row is {ROW_FORM}")
    refuse(lambda r: not isinstance(r["audio_codes"], list) or any(
        not isinstance(f, list) or len(f) != CODEBOOKS or any(type(c) is not int for c in f) for f in r["audio_codes"]),
           f"have `audio_codes` that are not {CODEBOOKS} whole numbers for each frame. Are they the other way round, as "
           f"{CODEBOOKS} long lists? Then write list(zip(*audio_codes))")
    refuse(lambda r: any(not 0 <= c < codes for f in r["audio_codes"] for c in f),
           f"have a code that is not between 0 and {codes - 1}. Make the codes again with the model's own speech tokenizer")
    return rows


def overlap(train: list[dict], dev: list[dict]) -> int:
    key = lambda r: "".join(c for c in str(r["text"]) if c.isalnum()).lower()
    seen = {key(r) for r in train}
    return sum(key(r) in seen for r in dev)


def picks(seed: int, n: int, size: int, step: int) -> list[int]:
    """The rows of one step. Epochs are shuffles of all rows laid end to end, each made from (seed, epoch) alone, so a
    step's rows need no saved generator state."""
    out = []
    for at in range(step * size, (step + 1) * size):
        epoch, i = divmod(at, n)
        if not out or epoch != last:
            g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{seed}|{epoch}".encode()).digest()[:7], "big"))
            order, last = torch.randperm(n, generator=g).tolist(), epoch
        out.append(order[i])
    return out


# ---------------------------------------------------------------------------------------------------------- the step
def embeddings(model, batch, speaker: int) -> torch.Tensor:
    """What the talker reads for one batch: the main trainer's arithmetic, with the baked voice row in the voice slot."""
    talker, dev = model.talker, model.talker.device
    ids = batch["input_ids"].to(dev)
    text = talker.text_projection(talker.model.text_embedding(ids[:, :, 0])) * batch["text_embedding_mask"].to(dev)
    codec = talker.model.codec_embedding(ids[:, :, 1]) * batch["codec_embedding_mask"].to(dev)
    at = batch["speaker_pos"].to(dev)
    slot = torch.zeros(codec.shape[:2], dtype=torch.bool, device=dev)
    slot[torch.arange(len(at), device=dev), at] = True
    codec = torch.where(slot.unsqueeze(-1), talker.model.codec_embedding.weight[speaker], codec)
    x, codes = text + codec, batch["codec_ids"].to(dev)
    mask = batch["codec_mask"].to(dev).unsqueeze(-1)
    for i in range(1, 16):
        x = x + talker.code_predictor.get_input_embeddings()[i - 1](codes[:, :, i]) * mask
    return x


def losses(model, batch, speaker: int, sub: bool, opening: int = 0) -> dict:
    """Summed cross-entropies and their counts, so micro-batches of any size add up to the same mean. `opening`: also over
    each clip's first so many frames, for the log alone."""
    dev = model.talker.device
    labels = batch["codec_0_labels"].to(dev)[:, 1:]             # logits[i] predicts token i + 1; not handed to the talker,
    out = model.talker(inputs_embeds=embeddings(model, batch, speaker)[:, :-1],         # which would shift them again
                       attention_mask=batch["attention_mask"].to(dev)[:, :-1], output_hidden_states=sub)
    ce = torch.nn.functional.cross_entropy
    got = {"talker": ce(out.logits.float().reshape(-1, out.logits.size(-1)), labels.reshape(-1), ignore_index=-100,
                        reduction="sum"), "talker_n": int((labels != -100).sum())}
    if sub:                                                     # state p predicts frame p + 1; both must be audio
        mask = batch["codec_mask"].to(dev)
        keep = mask[:, :-1] & mask[:, 1:]
        frames = batch["codec_ids"].to(dev)[:, 1:][keep]
        logits, _ = model.talker.forward_sub_talker_finetune(frames, out.hidden_states[0][-1][keep])
        got |= {"sub": ce(logits.float().reshape(-1, logits.size(-1)), frames[:, 1:].reshape(-1), reduction="sum"),
                "sub_n": int(frames[:, 1:].numel())}
    if opening:
        first = (labels != -100) & ((labels != -100).cumsum(1) <= opening)
        got |= {"opening": ce(out.logits.detach().float()[first], labels[first], reduction="sum"), "opening_n": int(first.sum())}
    return got


def frozen_digest(model) -> str:
    """One hash over every tensor of the model but the trained parameter. The table's own row is frozen too: the trained
    values live beside it."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        if not name.endswith("." + lg.ROWS_PARAM):
            h.update(name.encode())
            h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def lr_at(step: int, steps: int, lr: float, warmup: int) -> float:
    """Linear up over `warmup` steps, then linear down to zero after the last one."""
    return lr * (step + 1) / warmup if step < warmup else lr * (steps - step) / max(1, steps - warmup)


@torch.no_grad()
def bound(param: torch.Tensor, longest: float) -> int:
    """Shorten any row over `longest` to it. Returns how many were."""
    if not longest:
        return 0
    n = param.norm(dim=1, keepdim=True)
    param.mul_(torch.clamp(longest / n, max=1.0))
    return int((n > longest).sum())


# --------------------------------------------------------------------------------------------------- the checkpoints
def step_dir(run: Path, step: int) -> Path:
    return run / f"step-{step:06d}"


def save_step(run: Path, step: int, param, optimizer, fingerprint: str, langs: lg.Languages) -> None:
    dest, tmp = step_dir(run, step), run / f".step-{step:06d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    state = optimizer.state.get(param, {})
    save_file({"rows": param.detach().cpu().contiguous().clone(),
               "exp_avg": state.get("exp_avg", torch.zeros_like(param)).detach().cpu().contiguous().clone(),
               "exp_avg_sq": state.get("exp_avg_sq", torch.zeros_like(param)).detach().cpu().contiguous().clone()},
              tmp / STATE_FILE)
    write_json(tmp / STATE_JSON, {"step": step, "rows": langs.trained, "fingerprint": fingerprint,
                                  "sha256": lg._sha256(str(tmp / STATE_FILE))})
    if dest.exists():                                           # the same step again after a kill: the same bytes
        shutil.rmtree(dest)
    os.replace(tmp, dest)


def read_step(folder: Path, fingerprint: str) -> dict:
    again = f"Delete {folder} and give the same train command again: it goes on from the checkpoint before it"
    state, path = read_json(folder / STATE_JSON, again), folder / STATE_FILE
    if not isinstance(state, dict):
        raise RowTrainingError(f"{folder / STATE_JSON} is not the file that was written: it is damaged. {again}")
    if state.get("fingerprint") != fingerprint:
        raise RowTrainingError(f"{folder} was written by another run. {again}")
    if not path.is_file() or lg._sha256(str(path)) != state.get("sha256"):
        raise RowTrainingError(f"{path} is not the file that was written: it is damaged. {again}")
    return state | load_file(path)


def steps_saved(run: Path) -> list[int]:
    return sorted(int(p.name[5:]) for p in run.glob("step-*")
                  if p.name[5:].isdecimal() and p == step_dir(run, int(p.name[5:])) and (p / STATE_JSON).is_file())


def check_usable(run: Path) -> None:
    if (run / UNUSABLE).is_file():
        raise RowTrainingError(f"{run} cannot be used: a frozen weight changed during its training, so its rows were made for "
                               f"a model that is not --start. Delete {run} and give the train command again. If it happens "
                               "again, look for what changes the weights: this computer's memory, or an edit to the code")


# ---------------------------------------------------------------------------------------------------------- training
def loaded(start, device: str):
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    q = Qwen3TTSModel.from_pretrained(str(start), dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
    q.model.speech_tokenizer = None                             # 682 MB that training never calls
    return q.model.eval().requires_grad_(False), q.processor    # eval: no dropout, so a step draws no random number


def settings(a, langs: lg.Languages) -> dict:
    """Everything that decides the result. Two runs with the same settings are the same run."""
    voices = config_of(a.start)["talker_config"].get("spk_id") or {}
    if a.speaker not in voices:
        raise RowTrainingError(f"--speaker {a.speaker!r} is not a baked voice of {a.start}. Give one of {sorted(voices)}")
    return {"format": FORMAT, "plan": langs.plan, "trained_rows": langs.trained, "codec_language_id": langs.ids,
            "start_sha256": lg._sha256(str(model_file(a.start))),
            "copy_from_sha256": lg._sha256(str(model_file(a.copy_from))) if a.copy_from else None,
            "speaker": a.speaker, "speaker_row": int(voices[a.speaker]),
            "train_sha256": lg._sha256(a.train_jsonl), "dev_sha256": lg._sha256(a.dev_jsonl) if a.dev_jsonl else None,
            "steps": a.steps, "batch_size": a.batch_size, "accumulate": a.accumulate, "lr": a.lr, "warmup": a.warmup,
            "seed": a.seed, "max_row_norm": a.max_row_norm, "sub_talker_weight": a.sub_talker_weight,
            "checkpoint_every": a.checkpoint_every,
            # Absent when they are off, as in the runs made before they existed: those still resume.
            **{k: v for k in ("opening_frames", "max_opening_loss") if (v := getattr(a, k))}}


def opening_fault(cost: dict, frames: int, limit: float) -> str | None:
    """What is wrong with sets of clips whose first frames cost over `limit`, in words, or None. `not <=`: a loss that is
    not a number is a fault too."""
    over = " and ".join(f"{v:.1f} a frame in --{name}_jsonl" for name, v in cost.items() if not v <= limit)
    return over and (f"the first {frames} frames of the clips cost the starting row {over}, over {limit:g}: they do not begin "
                     "as this model begins a clip. Were their first frames cut off?")


def train(a) -> int:
    if not torch.cuda.is_available() and os.environ.get("QWEN_ALLOW_CPU_TRAIN") != "1":
        raise RowTrainingError("no GPU. A full-size step takes minutes on a CPU; to do it on purpose set "
                               "QWEN_ALLOW_CPU_TRAIN=1")
    if min(a.steps, a.batch_size, a.accumulate, a.checkpoint_every) < 1 or not a.lr > 0 or not 1 <= a.warmup <= a.steps:
        raise RowTrainingError("--steps, --batch_size, --accumulate and --checkpoint_every are at least 1, --lr is over "
                               "0, and --warmup is between 1 and --steps")
    if a.opening_frames < 0 or a.max_opening_loss < 0 or a.max_opening_loss and not (a.opening_frames and a.dev_jsonl):
        raise RowTrainingError("--max_opening_loss needs --opening_frames, which says what the opening is, and --dev_jsonl, "
                               "clips to hold out, and neither number may be under 0. Leave it out and the check only warns")
    if a.max_row_norm is not None and not a.max_row_norm > 0:
        raise RowTrainingError("--max_row_norm is a length, so it is over 0. Leave it out to hold the row to the longest "
                               "language row --start names, or give inf for no bound. A run started with 0 had no bound: "
                               "it goes on with inf")
    a.max_row_norm = 0.0 if a.max_row_norm == math.inf else a.max_row_norm      # how run.json has always said "no bound"
    run = Path(a.out)
    if run.exists() and not run.is_dir():
        raise RowTrainingError(f"--out {run} is a file. Give a folder, or a name that is not taken")
    check_usable(run)
    langs = plan_for(a.language_plan, a.start)
    codes = int(config_of(a.start)["talker_config"]["code_predictor_config"]["vocab_size"])
    rows = read_rows(a.train_jsonl, langs, codes)
    dev = read_rows(a.dev_jsonl, langs, codes) if a.dev_jsonl else []
    if missing := set(langs.trained) - {langs.id_of(r["language"]) for r in rows}:
        raise RowTrainingError(f"--train_jsonl has no clip in {named(langs, missing)}, which the plan trains: the export would "
                               "give such a name to a copy of another language. Add clips in it to the same file, or take the "
                               "name out of the plan")
    if n := overlap(rows, dev):
        raise RowTrainingError(f"{n} of the {len(dev)} rows of --dev_jsonl have a text that is also trained on: they "
                               "cannot choose a checkpoint. Take them out of one of the two files")
    first = starting_table(langs, a.start, a.copy_from)[langs.trained].float()
    asked = settings(a, langs)
    due = sorted({0, *range(a.checkpoint_every, a.steps, a.checkpoint_every), a.steps})
    # A checkpoint someone deleted, because it was damaged, is made again, and so is every later one.
    saved = list(itertools.takewhile(steps_saved(run).__contains__, due))
    if (run / RUN_JSON).is_file():
        was = read_run(run, f"Delete {run} and train again")["settings"]
        if was != asked:
            raise RowTrainingError(f"{run} holds another run. Different: " + ", ".join(
                k for k in sorted(set(was) | set(asked)) if was.get(k) != asked.get(k))
                + ". Give a new --out, or what that run was started with")
        if (run / DONE).is_file() and saved == due:
            print(f"{run} is finished")
            return 0
    else:                                                       # a stop before run.json was there leaves these two
        if run.exists() and {p.name for p in run.iterdir()} - {RUN_JSON + ".tmp", LINK_CHECK}:
            raise RowTrainingError(f"{run} is not empty and holds no {RUN_JSON}. Give another --out, or empty it")
        try:
            run.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RowTrainingError(f"cannot make the folder {run} ({exc.strerror}). Give another --out") from None
        check_links(a.start, run)
    fingerprint = hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()
    write_json(run / RUN_JSON, {"settings": asked, "fingerprint": fingerprint, "torch": torch.__version__,
                                "train_rows": len(rows), "dev_rows": len(dev),
                                "train_frames": sum(len(r["audio_codes"]) for r in rows)})

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)    # the kernels the main trainer uses with a seed
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    model, processor = loaded(a.start, device)
    table = model.talker.model.codec_embedding
    longest = a.max_row_norm if a.max_row_norm is not None else \
        float(table.weight.detach()[langs.named_before].float().norm(dim=1).max())
    before = frozen_digest(model)
    param = lg.attach_rows(table, langs.trained)
    with torch.no_grad():
        param.copy_(first.to(param.device))
    if [n for n, p in model.named_parameters() if p.requires_grad] != [TABLE[: -len("weight")] + lg.ROWS_PARAM]:
        raise RowTrainingError("something other than the language row would train. That is a fault in the code: undo any edit "
                               "to it")
    optimizer = torch.optim.AdamW([param], lr=a.lr, weight_decay=0.0)

    done, log = 0, run / LOG
    if saved:
        s, done = read_step(step_dir(run, saved[-1]), fingerprint), saved[-1]
        with torch.no_grad():
            param.copy_(s["rows"].to(param.device))
        if done:
            optimizer.state[param] = {"step": torch.tensor(float(done)), "exp_avg": s["exp_avg"].to(param.device),
                                      "exp_avg_sq": s["exp_avg_sq"].to(param.device)}
        kept = []
        # No log yet: the run stopped after it saved step 0 and before it wrote a line.
        for line in log.read_text(encoding="utf-8").splitlines() if log.is_file() else []:
            try:
                if json.loads(line)["step"] <= done:
                    kept.append(line)
            except ValueError:                                  # the line a kill cut short
                pass
        log.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
        print(f"RESUMED at step {done}", flush=True)
    else:
        log.unlink(missing_ok=True)

    def note(**entry):
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        print("ROW " + " ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()), flush=True)

    config, sub = model.config, a.sub_talker_weight > 0
    data, dev_data = RowDataset(rows, processor, config, languages=langs), RowDataset(dev, processor, config, languages=langs)
    speaker = asked["speaker_row"]

    @torch.no_grad()
    def mean_losses(clips, which, sub, opening) -> dict:
        tot = {}
        for i in range(0, len(which), a.batch_size):
            batch = clips.collate_fn([clips[j] for j in which[i:i + a.batch_size]])
            for k, v in losses(model, batch, speaker, sub, opening).items():
                tot[k] = tot.get(k, 0) + float(v)
        return {k: tot[k] / tot[k + "_n"] for k in ("talker", "sub", "opening") if k in tot}

    def score_dev(step, opening=a.opening_frames):
        got = mean_losses(dev_data, range(len(dev)), True, opening)
        shown = {"opening": got["opening"]} if a.opening_frames else {}
        note(kind="dev", step=step, talker=got["talker"], sub=got["sub"], rows=len(dev), **shown)
        return got.get("opening")

    if not saved:
        frames, n = a.opening_frames or OPENING_FRAMES, min(OPENING_SAMPLE, len(rows))
        cost = {"dev": score_dev(0, frames)} if dev else {}
        # Evenly spread, so no random number is drawn for it and a file made of parts is seen in each.
        cost["train"] = mean_losses(data, [i * len(rows) // n for i in range(n)], False, frames)["opening"]
        note(kind="opening", step=0, frames=frames, **cost, train_clips=n)
        if a.max_opening_loss and (fault := opening_fault(cost, frames, a.max_opening_loss)):
            raise RowTrainingError(f"{fault} Nothing was trained. Make the codes again from the untrimmed sound, for the "
                                   f"training clips and the held-out ones, then give a new --out or delete {run}: it is kept "
                                   "for these clips and settings only")
        if fault := opening_fault(cost, frames, OPENING_LIMIT):
            print(f"WARNING: {fault} A row trained on such clips can lose the first character of a sentence. To mend it, stop "
                  "this run, make the codes again from the untrimmed sound, and train with a new --out. --opening_frames 2 "
                  "--max_opening_loss 3 refuses such clips", flush=True)
        save_step(run, 0, param, optimizer, fingerprint, langs)
    size, bounded = a.batch_size * a.accumulate, 0
    for step in range(done, a.steps):
        ix = picks(a.seed, len(rows), size, step)
        batches = [data.collate_fn([data[j] for j in ix[i:i + a.batch_size]]) for i in range(0, size, a.batch_size)]
        count = sum(int((b["codec_0_labels"][:, 1:] != -100).sum()) for b in batches)
        # Frames with audio on both sides: what the code predictor's loss is a mean over, 15 codebooks each.
        sub_count = 15 * sum(int((b["codec_mask"][:, :-1] & b["codec_mask"][:, 1:]).sum()) for b in batches)
        lr = lr_at(step, a.steps, a.lr, a.warmup)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        talker = subs = 0.0
        for batch in batches:
            got = losses(model, batch, speaker, sub)
            loss = got["talker"] / count + (a.sub_talker_weight * got["sub"] / sub_count if sub else 0)
            loss.backward()
            talker += float(got["talker"].detach()) / count
            subs += float(got["sub"].detach()) / sub_count if sub else 0.0
        if step == done:
            # With two languages, a step's clips can all be in one of them. The other row then gets no gradient.
            here = {langs.id_of(rows[j]["language"]) for j in ix}
            moved = (param.grad != 0).any(dim=1).tolist() if param.grad is not None else []
            reached = {row for row, m in zip(langs.trained, moved) if m}
            stray = [n for n, p in model.named_parameters() if p.grad is not None and p is not param]
            if stray or reached != here:
                raise RowTrainingError(f"step {step + 1}: the gradient must reach the rows of its clips' languages, "
                                       f"{sorted(here)}, and nothing else; it reached {sorted(reached) + stray}. That is a "
                                       "fault in the code, not in the clips: undo any edit to it")
        if not math.isfinite(talker) or not bool(torch.isfinite(param.grad).all()):
            raise RowTrainingError(f"step {step + 1}: the loss or its gradient is not a number. Train with a lower --lr and a "
                                   "new --out. If it is step 1, the model is broken: build it again")
        grad = float(param.grad.norm())
        torch.nn.utils.clip_grad_norm_([param], 1.0)
        optimizer.step()
        hit = bound(param, longest)
        bounded += bool(hit)
        note(kind="step", step=step + 1, talker=talker, **({"sub": subs} if sub else {}), lr=lr, grad=grad,
             norm=float(param.detach().norm(dim=1).max()),
             cos=float(torch.nn.functional.cosine_similarity(param.detach().cpu(), first).min()), bounded=hit)
        if (step + 1) % a.checkpoint_every == 0 or step + 1 == a.steps:
            if dev:
                score_dev(step + 1)
            save_step(run, step + 1, param, optimizer, fingerprint, langs)
    if frozen_digest(model) != before:
        write_json(run / UNUSABLE, {"why": "a frozen weight changed during training", "found_after_step": a.steps})
        raise RowTrainingError(f"a frozen weight changed during training: nothing in {run} may be used. Delete it and give the "
                               "train command again")
    write_json(run / DONE, {"step": a.steps, "fingerprint": fingerprint, "longest_row": longest,
                            "steps_bounded_since_start_or_resume": bounded, "frozen_weights_sha256": before,
                            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None})
    print(f"DONE {a.steps} steps, checkpoints {steps_saved(run)}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- export
def row_span(path: Path, row: int) -> tuple[int, int, str]:
    """Where one row of the codec table lies in a safetensors file: first byte, length, dtype."""
    with open(path, "rb") as fh:
        size = struct.unpack("<Q", fh.read(8))[0]
        entry = json.loads(fh.read(size))[TABLE]
    n, width = entry["shape"]
    begin, end = entry["data_offsets"]
    each = (end - begin) // n
    if not 0 <= row < n or each * n != end - begin or each % width:
        raise RowTrainingError(f"{path}: {TABLE} is not laid out in {n} equal rows")
    return 8 + size + begin + row * each, each, entry["dtype"]


def file_differs(a: Path, b: Path, spans) -> str | None:
    """The first byte where two files differ outside `spans` [(first, length)], as words, or None."""
    if a.stat().st_size != b.stat().st_size:
        return f"{a.stat().st_size} bytes and {b.stat().st_size}"
    at = 0
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while x := fa.read(1 << 23):
            y = fb.read(len(x))
            if x != y:
                x, y = bytearray(x), bytearray(y)
                for first, n in spans:
                    lo, hi = max(first - at, 0), min(first + n - at, len(x))
                    if lo < hi:
                        x[lo:hi] = y[lo:hi] = bytes(hi - lo)
                if x != y:
                    return f"byte {at + next(i for i, (p, q) in enumerate(zip(x, y)) if p != q)}"
            at += len(x)
    return None


def package_rows(start: Path, langs: lg.Languages) -> list[int]:
    """The rows a LoRA package of the export has to carry: the trained ones, the row of every name the public base lacks,
    and those in the starting model's own file, so that a second language does not lose the first."""
    path, own = start / lg.ROWS_FILE, set()
    if path.is_file():
        try:
            with safe_open(str(path), framework="pt") as f:
                own = {int(k.rpartition(".")[2]) for k in f.keys()}
        except (SafetensorError, OSError, ValueError) as exc:
            raise RowTrainingError(f"{path} cannot be read ({exc}). Build {start} again") from None
    named = {row for n, row in langs.ids.items() if n not in lg.BASE_NAMES or n in langs.plan["names"]}
    return sorted(set(langs.trained) | named | own & set(langs.ids.values()))


def package_rows_fault(made: Path, want: list[int], ids: dict) -> str | None:
    """Read language_rows.safetensors back and hold it against the table of the model beside it."""
    try:
        with safe_open(str(made / lg.ROWS_FILE), framework="pt") as f:
            got = {k: f.get_tensor(k) for k in f.keys()}
            names = json.loads((f.metadata() or {})["codec_language_id"])
    except (SafetensorError, OSError, KeyError, ValueError) as exc:
        return f"{lg.ROWS_FILE} cannot be read back ({exc!r})"
    table = table_of(made)
    if {k: (v.dtype, raw(v)) for k, v in got.items()} != {f"{TABLE}.{r}": (table.dtype, raw(table[r])) for r in want}:
        return f"{lg.ROWS_FILE} does not hold rows {want} as the model's table has them"
    return None if names == ids else f"{lg.ROWS_FILE} does not carry the model's language names"


def export_faults(start: Path, made: Path, langs: lg.Languages, table_rows: torch.Tensor) -> list[str]:
    """Every way `made` is not `start` plus the trained rows and their names. Read back from the disk."""
    faults, spans = [], []
    for j, row in enumerate(langs.trained):
        first, n, _ = row_span(start / "model.safetensors", row)
        spans.append((first, n))
        with open(made / "model.safetensors", "rb") as fh:
            fh.seek(first)
            if fh.read(n) != raw(table_rows[j]):
                faults.append(f"row {row} is not the trained vector")
    if d := file_differs(start / "model.safetensors", made / "model.safetensors", spans):
        faults.append(f"model.safetensors differs from the starting model's outside the trained rows ({d})")
    config = read_json(made / "config.json")
    ids = config["talker_config"]["codec_language_id"]
    if {n: ids.pop(n, None) for n in langs.new_names} != langs.new_names:
        faults.append("config.json does not carry the new names")
    if config != read_json(start / "config.json"):
        faults.append("config.json differs in more than the new names")
    if d := package_rows_fault(made, package_rows(start, langs), langs.ids):
        faults.append(d)
    ours = {"model.safetensors", "config.json", lg.ROWS_FILE}
    names = lambda d: {p.relative_to(d).as_posix() for p in Path(d).rglob("*")
                       if p.is_file() and p.relative_to(d).parts[0] != "speech_tokenizer"} - ours
    if names(start) != names(made):
        faults.append(f"files differ: {sorted(names(start) ^ names(made))}")
    faults += [f"{n} differs" for n in sorted(names(start) & names(made)) if file_differs(start / n, made / n, [])]
    if (start / "speech_tokenizer").is_dir() and not os.path.samefile(start / "speech_tokenizer", made / "speech_tokenizer"):
        faults.append("speech_tokenizer is not the starting model's folder")
    return faults


def raw(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def export(a) -> int:
    from sft_12hz_lora_mlflow import start_export
    start, run, out = Path(a.start), Path(a.run), Path(a.out)
    check_usable(run)
    record = read_run(run, "Give the --out of a train command as --run")
    asked = record["settings"]
    if out.exists():
        raise RowTrainingError(f"{out} is already there. Give another --out, or delete it if you no longer need it")
    if (sha := lg._sha256(str(model_file(start)))) != asked["start_sha256"]:
        raise RowTrainingError(f"{start} (sha256 {sha[:12]}) is not the model this run started from "
                               f"({asked['start_sha256'][:12]}). Give the --start of the train command")
    config = config_of(start)
    langs = lg.Languages(asked["plan"], config)
    if a.step not in steps_saved(run):
        raise RowTrainingError(f"{run} has no step {a.step}. Give one of {steps_saved(run)}")
    state = read_step(step_dir(run, a.step), record["fingerprint"])
    # A row that no clip has reached has an optimizer state of zeros, and is still the copy it began as.
    if a.step and (idle := [r for r, seen in zip(langs.trained, state["exp_avg_sq"].any(dim=1).tolist()) if not seen]):
        raise RowTrainingError(f"no step up to {a.step} trained on a clip in {named(langs, idle)}: the export would give such a "
                               "name to a copy of another language. Export a later step, or train again with more clips in it")
    rows = state["rows"]
    table = table_of(start)
    table_rows = rows.to(table.dtype)
    if not bool(torch.isfinite(table_rows).all()):
        raise RowTrainingError("the trained row holds a value that is not a number. Export an earlier step, or train again with "
                               "a lower --lr")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RowTrainingError(f"cannot make the folder {out.parent} ({exc.strerror}). Give another --out") from None
    check_links(start, out.parent)
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        start_export(str(start), str(tmp))
        with open(tmp / "model.safetensors", "r+b") as fh:
            for j, row in enumerate(langs.trained):
                first, n, _ = row_span(start / "model.safetensors", row)
                fh.seek(first)
                fh.write(raw(table_rows[j]))
                table[row] = table_rows[j]
        write_json(tmp / "config.json", langs.write_config(config))
        save_file({f"{TABLE}.{r}": table[r].clone() for r in package_rows(start, langs)}, tmp / lg.ROWS_FILE,
                  metadata={"codec_language_id": json.dumps(langs.ids)})
        if faults := export_faults(start, tmp, langs, table_rows):
            raise RowTrainingError("refusing the export, which is removed:\n  - " + "\n  - ".join(faults) + "\nGive the same "
                                   "command again. If it is refused again, check the disk, and undo any edit to the code")
        os.replace(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"out": str(out), "step": a.step, "rows": langs.trained, "names": langs.new_names,
                      "row_sha256": [hashlib.sha256(raw(r)).hexdigest() for r in table_rows],
                      "row_norm": [round(float(r.float().norm()), 4) for r in table_rows],
                      "everything_else": "identical, byte for byte"}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the plan's new rows; the same command again continues a killed run")
    t.add_argument("--start", required=True, help="the finished merged model, which no step changes")
    t.add_argument("--language_plan", required=True, help="see languages.py; every trained row has to be new")
    t.add_argument("--copy_from", help="read the plan's starting vector from this checkpoint instead of --start")
    t.add_argument("--speaker", required=True, help="the baked voice the clips are in: a name in --start's spk_id")
    t.add_argument("--train_jsonl", required=True, help="the trainer's rows (text, audio_codes) with `language`")
    t.add_argument("--dev_jsonl", help="rows that never train, scored at every checkpoint")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=300)
    t.add_argument("--batch_size", type=int, default=8)
    t.add_argument("--accumulate", type=int, default=1, help="micro-batches a step; the loss is the same mean")
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--checkpoint_every", type=int, default=100)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--max_row_norm", type=float, help="how long a row may get; default the longest language row --start "
                   "names, inf for no bound")
    t.add_argument("--sub_talker_weight", type=float, default=0.0)
    t.add_argument("--opening_frames", type=int, default=0,
                   help="log the held-out loss of each clip's first N frames at every checkpoint (the check before step 1 is "
                        "always made, on the first 2 without this)")
    t.add_argument("--max_opening_loss", type=float, default=0.0,
                   help="refuse the clips if that loss is over this before the first step, held out or trained on (0: only warn "
                        "over 3)")
    e = sub.add_parser("export", help="the starting model with a saved step's rows and names in it")
    e.add_argument("--start", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--step", type=int, required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return {"train": train, "export": export}[a.cmd](a)
    except lg.LanguagePlanError as exc:
        raise RowTrainingError(str(exc)) from None


if __name__ == "__main__":
    sys.exit(main())

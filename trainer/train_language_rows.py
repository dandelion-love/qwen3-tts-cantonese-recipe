# SPDX-License-Identifier: Apache-2.0
"""Give a finished model one more language by training that language's row alone, with every weight frozen.

    python trainer/train_language_rows.py train  --start MODEL --language_plan PLAN.json --speaker VOICE \
        --train_jsonl TRAIN.jsonl --dev_jsonl DEV.jsonl --out RUN --seed 1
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
the longest, so from there the bound acts on many steps and the row turns rather than grows. `cos` in the log says how
far it has turned from the start.

THE LEARNING RATE is 3e-3 with 8 clips a step, from a try on the full-size model (docs/other-languages.md): 1e-3 needed
three times the steps for the same loss, and 1e-2 turned the row away from every row the model knows for little more.

THE CLIPS HAVE TO BEGIN WHERE THE MODEL BEGINS. A model that made its own clip usually starts it with a few frames of
near silence, and usually with the same codes. If those frames are cut off the token stream, as edge silence is cut off
audio, the first codes left are ones the model hardly ever says first. In a run on such clips the first two frames, of
about 47, held 45% of the loss that was left. The row's clips began at once and lost the first character in one of six;
the cut is the likely cause, and no row has been trained on whole clips to show it. So train on the tokens from the
first frame on. --opening_frames N puts the mean loss of each held-out clip's first N frames in the log, and
--max_opening_loss X refuses the clips before the first step if it is over X with the starting row. In that run, with
N = 2, it was 22.8 on the cut clips and 0.47 on the same clips whole. Only the held-out clips are checked: training
clips that were cut pass if the held-out ones are whole, so make both the same way. And it says only that the clips
begin like the model does, not that a row trained on them will.

THE DRAW. Which clips each step sees depends only on --seed and the step, so a killed run continues exactly where it
was: give the same command again. A run folder made with other data, another model or other settings is refused.
Checkpoints are a few tens of KB, so all of them are kept, step 0 included: that one is the untrained copy.

    RUN/run.json               what was asked, with the hash of every input
    RUN/log.jsonl              per step: loss, gradient, row length; per checkpoint: loss on --dev_jsonl
    RUN/step-000100/           the row and its optimizer state
    RUN/done.json              written last

THE EXPORT copies MODEL's file, writes the row's bytes, and then compares the two files byte for byte. Any difference
outside those bytes, or in config.json beyond the new names, removes the export. language_rows.safetensors in it is what
a LoRA package of MODEL needs to carry the language too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import languages as lg  # noqa: E402
from dataset import TTSDataset  # noqa: E402

TABLE = "talker.model.codec_embedding.weight"
STATE_FILE, STATE_JSON, RUN_JSON, LOG, DONE = "row_state.safetensors", "state.json", "run.json", "log.jsonl", "done.json"
FORMAT = 1


class RowTrainingError(SystemExit):
    """A run or an export that would not be what it says."""


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def model_file(checkpoint) -> Path:
    path = Path(checkpoint) / "model.safetensors"
    if not path.is_file():
        raise RowTrainingError(f"{path} is not there: this mode works on a merged model in one safetensors file")
    return path


# ---------------------------------------------------------------------------------------------------------- the plan
def plan_for(plan_path, start) -> lg.Languages:
    langs = lg.load(str(plan_path), str(start))
    if langs.applied_before or not langs.copies:
        raise RowTrainingError(f"{start} already carries every name in the plan, or the plan copies nothing: there is no "
                               "new row to train")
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
    with safe_open(str(model_file(checkpoint)), framework="pt") as f:
        return f.get_tensor(TABLE)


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


def read_rows(path, langs: lg.Languages) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise RowTrainingError(f"{path} has no rows")
    langs.check_rows(rows, str(path))
    idle = [i for i, r in enumerate(rows) if langs.id_of(r.get("language")) not in langs.trained]
    if idle:
        raise RowTrainingError(f"{path}: {len(idle)} rows (first {idle[0]}) are not in a trained language. They cannot "
                               "reach the row")
    empty = [i for i, r in enumerate(rows) if not r["audio_codes"] or not str(r["text"]).strip()]
    if empty:
        raise RowTrainingError(f"{path}: {len(empty)} rows (first {empty[0]}) have no text or no audio codes")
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
    state = read_json(folder / STATE_JSON)
    if state["fingerprint"] != fingerprint:
        raise RowTrainingError(f"{folder} was written by another run")
    if lg._sha256(str(folder / STATE_FILE)) != state["sha256"]:
        raise RowTrainingError(f"{folder}/{STATE_FILE} is not the file that was written: it is damaged")
    return state | load_file(folder / STATE_FILE)


def steps_saved(run: Path) -> list[int]:
    return sorted(int(p.name[5:]) for p in run.glob("step-*") if (p / STATE_JSON).is_file())


# ---------------------------------------------------------------------------------------------------------- training
def loaded(start, device: str):
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    q = Qwen3TTSModel.from_pretrained(str(start), dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
    q.model.speech_tokenizer = None                             # 682 MB that training never calls
    return q.model.eval().requires_grad_(False), q.processor    # eval: no dropout, so a step draws no random number


def settings(a, langs: lg.Languages) -> dict:
    """Everything that decides the result. Two runs with the same settings are the same run."""
    config = read_json(Path(a.start) / "config.json")
    voices = config["talker_config"].get("spk_id") or {}
    if a.speaker not in voices:
        raise RowTrainingError(f"--speaker {a.speaker!r} is not a baked voice of {a.start}: {sorted(voices)}")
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


def train(a) -> int:
    if not torch.cuda.is_available() and os.environ.get("QWEN_ALLOW_CPU_TRAIN") != "1":
        raise RowTrainingError("no GPU. A full-size step takes minutes on a CPU; to do it on purpose set "
                               "QWEN_ALLOW_CPU_TRAIN=1")
    if min(a.steps, a.batch_size, a.accumulate, a.checkpoint_every) < 1 or not a.lr > 0 or not 1 <= a.warmup <= a.steps:
        raise RowTrainingError("--steps, --batch_size, --accumulate and --checkpoint_every are at least 1, --lr is over "
                               "0, and --warmup is between 1 and --steps")
    if a.opening_frames < 0 or a.max_opening_loss < 0 or a.max_opening_loss and not (a.opening_frames and a.dev_jsonl):
        raise RowTrainingError("--max_opening_loss needs --opening_frames, which says what the opening is, and --dev_jsonl, "
                               "which it is measured on")
    langs = plan_for(a.language_plan, a.start)
    rows = read_rows(a.train_jsonl, langs)
    dev = read_rows(a.dev_jsonl, langs) if a.dev_jsonl else []
    if n := overlap(rows, dev):
        raise RowTrainingError(f"{n} of the {len(dev)} rows of --dev_jsonl have a text that is also trained on: they "
                               "cannot choose a checkpoint")
    first = starting_table(langs, a.start, a.copy_from)[langs.trained].float()
    run, asked = Path(a.out), settings(a, langs)
    if (run / RUN_JSON).is_file():
        was = read_json(run / RUN_JSON)["settings"]
        if was != asked:
            raise RowTrainingError(f"{run} holds another run. Different: " + ", ".join(
                k for k in sorted(set(was) | set(asked)) if was.get(k) != asked.get(k)))
        if (run / DONE).is_file():
            print(f"{run} is finished")
            return 0
    elif run.exists() and any(run.iterdir()):
        raise RowTrainingError(f"{run} is not empty and holds no {RUN_JSON}")
    run.mkdir(parents=True, exist_ok=True)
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
        raise RowTrainingError("something other than the language row would train")
    optimizer = torch.optim.AdamW([param], lr=a.lr, weight_decay=0.0)

    done, log = 0, run / LOG
    if saved := steps_saved(run):
        s, done = read_step(step_dir(run, saved[-1]), fingerprint), saved[-1]
        with torch.no_grad():
            param.copy_(s["rows"].to(param.device))
        if done:
            optimizer.state[param] = {"step": torch.tensor(float(done)), "exp_avg": s["exp_avg"].to(param.device),
                                      "exp_avg_sq": s["exp_avg_sq"].to(param.device)}
        kept = []
        for line in log.read_text(encoding="utf-8").splitlines():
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
    def score_dev(step):
        if not dev:
            return
        tot = {}
        for i in range(0, len(dev), a.batch_size):
            batch = dev_data.collate_fn([dev_data[j] for j in range(i, min(i + a.batch_size, len(dev)))])
            for k, v in losses(model, batch, speaker, True, a.opening_frames).items():
                tot[k] = tot.get(k, 0) + float(v)
        opening = {"opening": tot["opening"] / tot["opening_n"]} if a.opening_frames else {}
        note(kind="dev", step=step, talker=tot["talker"] / tot["talker_n"], sub=tot["sub"] / tot["sub_n"], rows=len(dev), **opening)
        return opening.get("opening")

    if not saved:
        cost = score_dev(0)
        if a.max_opening_loss and not cost <= a.max_opening_loss:
            raise RowTrainingError(f"the first {a.opening_frames} frames of the --dev_jsonl clips cost the starting row {cost:.1f} "
                                   f"a frame, over --max_opening_loss {a.max_opening_loss:g}: they do not begin as this model "
                                   "begins a clip. Were their first frames cut off? If so, mend the training clips too, and "
                                   f"give a new --out or delete {run}: it is kept for these clips and settings only")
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
            stray = [n for n, p in model.named_parameters() if p.grad is not None and p is not param]
            if stray or param.grad is None or not bool((param.grad != 0).any(dim=1).all()):
                raise RowTrainingError(f"the gradient must reach every trained row and nothing else; it reached {stray}")
        if not math.isfinite(talker) or not bool(torch.isfinite(param.grad).all()):
            raise RowTrainingError(f"step {step + 1}: the loss or its gradient is not a number")
        grad = float(param.grad.norm())
        torch.nn.utils.clip_grad_norm_([param], 1.0)
        optimizer.step()
        hit = bound(param, longest)
        bounded += bool(hit)
        note(kind="step", step=step + 1, talker=talker, **({"sub": subs} if sub else {}), lr=lr, grad=grad,
             norm=float(param.detach().norm(dim=1).max()),
             cos=float(torch.nn.functional.cosine_similarity(param.detach().cpu(), first).min()), bounded=hit)
        if (step + 1) % a.checkpoint_every == 0 or step + 1 == a.steps:
            score_dev(step + 1)
            save_step(run, step + 1, param, optimizer, fingerprint, langs)
    if frozen_digest(model) != before:
        raise RowTrainingError("a frozen weight changed during training: nothing here may be used")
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
    record = read_json(run / RUN_JSON)
    asked = record["settings"]
    if out.exists():
        raise RowTrainingError(f"{out} is already there")
    if (sha := lg._sha256(str(model_file(start)))) != asked["start_sha256"]:
        raise RowTrainingError(f"{start} (sha256 {sha[:12]}) is not the model this run started from "
                               f"({asked['start_sha256'][:12]})")
    config = read_json(start / "config.json")
    langs = lg.Languages(asked["plan"], config)
    if a.step not in steps_saved(run):
        raise RowTrainingError(f"{run} has no step {a.step}: {steps_saved(run)}")
    rows = read_step(step_dir(run, a.step), record["fingerprint"])["rows"]
    table = table_of(start)
    table_rows = rows.to(table.dtype)
    if not bool(torch.isfinite(table_rows).all()):
        raise RowTrainingError("the trained row holds a value that is not a number")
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
        langs.save_rows(str(tmp), {TABLE: table})
        if faults := export_faults(start, tmp, langs, table_rows):
            raise RowTrainingError("refusing the export:\n  - " + "\n  - ".join(faults))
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
    t.add_argument("--max_row_norm", type=float, help="0 for no bound; default the longest language row --start names")
    t.add_argument("--sub_talker_weight", type=float, default=0.0)
    t.add_argument("--opening_frames", type=int, default=0, help="log the held-out loss of each clip's first N frames too")
    t.add_argument("--max_opening_loss", type=float, default=0.0,
                   help="refuse the clips if that loss is over this before the first step (0: do not ask); reads --dev_jsonl only")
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

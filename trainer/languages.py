# SPDX-License-Identifier: Apache-2.0
"""Training each language under its own id: which codec row carries which language, the prefix a row trains on, the
rehearsal of other languages, and a loss per language.

WHY. The renderer tells the model a language with one codec row in the prompt prefix:

    no language     nothink  think_bos              think_eos  SPEAKER  pad
    a language      think    think_bos  <language>  think_eos  SPEAKER  pad

Without this module every training row has the first prefix, whatever language it is in, and a Cantonese-only set gives
training nothing that holds the other languages in place. With it, a row's `language` field picks the prefix (dataset.py
writes it), other languages can be rehearsed beside the main set, and the loss is reported per language, so forgetting
shows up while the run is still going.

OFF BY DEFAULT. Without `--language_plan` nothing here runs, a row's `language` field is ignored as it always was,
and a run is the run it was. `test_languages.py` holds the old collate as a reference and requires equal batches.

THE PLAN is one JSON object. Every key is optional; `{}` only turns the per-row prefix on.

    names                   {name: row}. Names the export gains in talker_config.codec_language_id. A name for a row
                            that already has one is an alias.
    copy                    {target: source}, each a name or a row number. Vectors written before training, all read
                            from the starting checkpoint first, so {"cmn": "chinese", "chinese": 2062} moves both.
    train                   [name]. Rows trained beside the rest. Every other language row stays frozen: the adapters
                            never reach the embedding table, and a full fine-tune, which does, holds them (HeldRows).
    train_lr_scale          The trained rows' learning rate over --lr. Default 1.
    primary_language        The language of --train_jsonl rows that carry no `language` field.
    primary_untagged_share  The share of those rows left with no language, so that prompt is rehearsed too. Default 0.

THE PLAN THIS WAS BUILT FOR keeps `chinese` (row 2055) as the Cantonese id and gives Mandarin a row of its own:

    {"names": {"cantonese": 2055, "yue": 2055, "cmn": 2087, "mandarin": 2087},
     "copy": {"cmn": "chinese"}, "train": ["chinese"],
     "primary_language": "chinese", "primary_untagged_share": 0.25}

Engines hard-code the row NUMBER for `chinese`, not the vector in it. So the number stays Cantonese and every existing
caller keeps getting it, while the vector the base learned for Mandarin moves, bit for bit, to a row the base left
unused (its norm says so). The Mandarin prompt is then the base's own Mandarin prompt, and its row needs no training.
The two rows start out identical, so row 2055 has to be trained: otherwise the two prompts stay the same prompt for
ever and no amount of data could separate them.

CHAINED PHASES. A second phase starts from the first one's export, where row 2055 is no longer the base's. Copying it
again would replace Mandarin with Cantonese. So the copies run once: a starting checkpoint that already carries every
name in the plan is taken as done, and a copy onto a row that is in use is refused.

FULL FINE-TUNING (--full_ft) trains the whole codec table under the scopes `talker` and `all`. The plan's trained rows
are the same fp32 parameter there as under LoRA, whatever --full_ft_precision and --full_ft_optimizer are, and every
other language row gets no gradient and keeps its value bit for bit. The scope `code_predictor` freezes the talker, so a
plan that trains rows is refused with it; a plan with no `train` works.

    python trainer/languages.py PLAN.json START_CHECKPOINT [ROWS.jsonl ...]     check a plan, and rows, without training
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys

import torch

ROWS_PARAM = "language_rows"
ROWS_FILE = "language_rows.safetensors"
NO_LANGUAGE = "none"
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
# A row counts as unused when its norm is under this share of the median named language row's. In the public 1.7B base
# the named rows are 1.05 to 1.27, an untouched row is 0.02, and one unnamed row at 0.26 is partly trained.
UNUSED_RATIO = 0.1
KEYS = {"names", "copy", "train", "train_lr_scale", "primary_language", "primary_untagged_share"}
# The names the public base's config.json carries. A plan that copies rows must add one that is not among them.
BASE_NAMES = {"chinese", "english", "german", "italian", "portuguese", "spanish", "japanese", "korean", "french",
              "russian"}


class LanguagePlanError(ValueError):
    """A plan that would train or export something other than what it says."""


def _no_language(name) -> bool:
    return name is None or str(name).strip().lower() in ("", "auto", NO_LANGUAGE)


class Languages:
    """A plan resolved against the checkpoint a phase starts from. `ids` is every usable name -> row, `copies` the
    (target, source) rows still to write, `trained` the rows trained with the adapters."""

    def __init__(self, plan: dict, config: dict):
        problems = []
        if not isinstance(plan, dict):
            raise LanguagePlanError("the language plan must be a JSON object")
        if set(plan) - KEYS:
            problems.append(f"unknown key(s) {sorted(set(plan) - KEYS)}; known: {sorted(KEYS)}")
        tc = config["talker_config"]
        have = {str(k).lower(): int(v) for k, v in tc["codec_language_id"].items()}
        special = [int(v) for k, v in tc.items()
                   if k.startswith("codec_") and k.endswith("_id") and isinstance(v, int)]
        lo, hi = int(tc["code_predictor_config"]["vocab_size"]), min(special)
        self.plan = plan
        self.named_before = sorted(set(have.values()))
        self.new_names = {}
        self.ids = dict(have)
        for name, row in (plan.get("names") or {}).items():
            if not NAME_RE.match(str(name)) or _no_language(name) or "dialect" in name:
                problems.append(f"name {name!r}: use lower-case letters, digits, - and _, not auto or none, and "
                                f"without the word dialect (qwen_tts hides those)")
            elif not isinstance(row, int) or isinstance(row, bool) or not lo <= row < hi:
                problems.append(f"name {name!r}: row {row!r} is not a language row ({lo} to {hi - 1})")
            elif name in have and have[name] != row:
                problems.append(f"name {name!r} is row {have[name]} in the starting checkpoint, not {row}")
            else:
                self.ids[name] = row
                if name not in have:
                    self.new_names[name] = row
        copies = []
        for target, source in (plan.get("copy") or {}).items():
            t, s = self._row(target, problems, lo, hi), self._row(source, problems, lo, hi)
            if t is not None and s is not None:
                copies.append((t, s))
        if len({t for t, _ in copies}) != len(copies):
            problems.append("two copies write the same row")
        if copies and not set(plan.get("names") or {}) - BASE_NAMES:
            problems.append("a plan that copies rows must also add a language name the public base does not have: "
                            "that name is how the next phase knows the copies are done")
        self.applied_before = bool(copies) and not self.new_names
        self.copies = [] if self.applied_before else copies
        self.trained = sorted({r for r in (self._row(n, problems, lo, hi) for n in plan.get("train") or [])
                               if r is not None})
        self.train_lr_scale = float(plan.get("train_lr_scale", 1.0))
        self.primary_language = plan.get("primary_language")
        self.untagged_share = float(plan.get("primary_untagged_share", 0.0))
        if not 0.0 <= self.untagged_share <= 1.0:
            problems.append(f"primary_untagged_share {self.untagged_share} is not between 0 and 1")
        if not _no_language(self.primary_language) and str(self.primary_language).lower() not in self.ids:
            problems.append(f"primary_language {self.primary_language!r} is not one of {sorted(self.ids)}")
        if problems:
            raise LanguagePlanError("refusing the language plan:\n  - " + "\n  - ".join(problems))
        # Loss groups: no language, then one per row under the first name it has.
        self.rows = sorted(set(self.ids.values()))
        self.labels = [NO_LANGUAGE] + [next(n for n, i in self.ids.items() if i == r) for r in self.rows]

    def _row(self, ref, problems, lo, hi):
        if isinstance(ref, str) and ref.lower() in self.ids:
            return self.ids[ref.lower()]
        try:
            row = int(ref)
        except (TypeError, ValueError):
            row = None
        if row is None or not lo <= row < hi:
            problems.append(f"{ref!r} is neither a known language name nor a language row ({lo} to {hi - 1})")
            return None
        return row

    @property
    def held(self) -> list:
        """The language rows a run must not change: every named one the plan does not train."""
        return [r for r in self.rows if r not in self.trained]

    # ------------------------------------------------------------------------------------------------ rows of data
    def id_of(self, name):
        """The codec row for a data row's `language`, or None for the no-language prefix."""
        return None if _no_language(name) else self.ids[str(name).strip().lower()]

    def group_of(self, language_id) -> int:
        return 0 if language_id is None else 1 + self.rows.index(language_id)

    def check_rows(self, rows, what: str) -> None:
        """Refuse a data row whose language has no id, before the model loads. qwen_tts refuses the same name."""
        bad = {}
        for i, r in enumerate(rows):
            n = r.get("language")
            if not _no_language(n) and str(n).strip().lower() not in self.ids:
                bad.setdefault(str(n), []).append(i)
        if bad:
            raise LanguagePlanError(f"{what}: unknown language " + ", ".join(
                f"{n!r} ({len(ix)} rows, first {ix[0]})" for n, ix in sorted(bad.items()))
                + f". Known: {sorted(self.ids)}")

    def tag_primary(self, rows, seed) -> list:
        """Give the plan's primary language to the rows that carry none, leaving the untagged share as it is. Which
        rows stay untagged depends only on the seed and the row count, so every epoch and every resume agree.
        Returns new dicts for the rows it tags; the rows it leaves are the same objects."""
        if _no_language(self.primary_language):
            return list(rows)
        open_rows = [i for i, r in enumerate(rows) if "language" not in r]
        keep = random.Random(f"untagged:{seed}").sample(open_rows, round(self.untagged_share * len(open_rows)))
        tag = set(open_rows) - set(keep)
        return [{**r, "language": self.primary_language} if i in tag else r for i, r in enumerate(rows)]

    def counts(self, rows) -> dict:
        out = {}
        for r in rows:
            label = self.labels[self.group_of(self.id_of(r.get("language")))]
            out[label] = out.get(label, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    # -------------------------------------------------------------------------------------------- the embedding table
    def write_copies(self, weight: torch.Tensor) -> list:
        """Write the plan's copies into the table, in place, and return them. Refuses to overwrite a row in use whose
        vector no other copy keeps, and a name whose row holds nothing."""
        norms = weight.detach().float().norm(dim=1)
        floor = UNUSED_RATIO * float(norms[self.named_before].median())
        sources = {s for _, s in self.copies}
        for t, _ in self.copies:
            if norms[t] >= floor and t not in sources:
                raise LanguagePlanError(
                    f"refusing to copy onto row {t}: its norm is {norms[t]:.3f}, so it is in use (unused is under "
                    f"{floor:.3f}) and no other copy keeps its vector")
        old = {s: weight[s].detach().clone() for s in sources}
        with torch.no_grad():
            for t, s in self.copies:
                weight[t] = old[s]
        for name, row in self.ids.items():
            n = float(weight[row].detach().float().norm())
            if n < floor:
                raise LanguagePlanError(f"language {name!r} is row {row}, which holds nothing (norm {n:.3f}, unused is "
                                        f"under {floor:.3f}): copy a vector there")
        return self.copies

    def write_config(self, config: dict) -> dict:
        """Add the plan's names to an export's config.json. qwen_tts and the GGUF converter read them from there."""
        config["talker_config"]["codec_language_id"].update(self.new_names)
        return config

    def save_rows(self, directory: str, state_dict: dict) -> str | None:
        """Every row this plan writes or trains, beside the adapter: the adapter file cannot hold them, and without
        them the adapter on the public base is not this checkpoint."""
        from safetensors.torch import save_file
        rows = sorted(set(self.trained) | {r for n, r in self.ids.items() if n in (self.plan.get("names") or {})})
        if not rows:
            return None
        table = state_dict[_table_key(state_dict)]
        path = os.path.join(directory, ROWS_FILE)
        save_file({f"talker.model.codec_embedding.weight.{r}": table[r].clone() for r in rows}, path,
                  metadata={"codec_language_id": json.dumps(self.ids)})
        return path


def load(plan_path: str, init_model_path: str) -> Languages:
    """Read the plan against the starting checkpoint's config.json, before any model loads."""
    with open(plan_path, encoding="utf-8") as fh:
        plan = json.load(fh)
    with open(os.path.join(init_model_path, "config.json"), encoding="utf-8") as fh:
        return Languages(plan, json.load(fh))


def attach_rows(embedding: torch.nn.Embedding, rows) -> torch.nn.Parameter:
    """Make `rows` of a frozen embedding trainable, held in fp32.

    The table is bf16. One of its values is about 0.03, where bf16's neighbours are 1.2e-4 apart, so an update at
    learning rate 1e-4 or less mostly rounds away. The parameter is fp32 and accumulates; the forward casts it to
    the table's dtype, so training sees exactly the value the export writes. Attach AFTER get_peft_model, which
    freezes every parameter it did not add; under --full_ft, after apply_full_ft_scope, which sets every parameter."""
    rows = [int(r) for r in rows]
    param = torch.nn.Parameter(embedding.weight.detach()[rows].clone().float())
    embedding.register_parameter(ROWS_PARAM, param)

    def swap(module, inputs, output):
        for j, r in enumerate(rows):
            output = torch.where((inputs[0] == r).unsqueeze(-1),
                                 getattr(module, ROWS_PARAM)[j].to(output.dtype), output)
        return output

    embedding.register_forward_hook(swap)
    return param


class HeldRows:
    """Language rows a full fine-tune must not move, in a table that trains. The forward cuts their gradient. That is not
    enough: weight decay still shrinks a row with no gradient, and stochastic rounding turns that into changed values. So
    `restore` writes the starting values back after every optimizer step."""

    def __init__(self, embedding: torch.nn.Embedding, rows):
        self.embedding, self.rows = embedding, [int(r) for r in rows]
        self.values = embedding.weight.detach()[self.rows].clone()

        def cut(module, inputs, output):
            held = torch.isin(inputs[0], torch.tensor(self.rows, device=inputs[0].device))
            return torch.where(held.unsqueeze(-1), output.detach(), output)

        embedding.register_forward_hook(cut)

    @torch.no_grad()
    def restore(self) -> None:
        w = self.embedding.weight
        if self.values.device != w.device:              # accelerate moves the model after this is built
            self.values = self.values.to(w.device)
        w[self.rows] = self.values


def _table_key(state_dict: dict) -> str:
    return next(k for k in state_dict if k.endswith("model.codec_embedding.weight"))


def fold_rows(state_dict: dict, rows) -> dict:
    """Write the trained rows into an exported state dict's table and drop their parameter. The table is copied
    first: on CPU an export's tensors are the live model's."""
    key = _table_key(state_dict)
    trained = state_dict.pop(key[: -len("weight")] + ROWS_PARAM)
    table = state_dict[key].clone()
    table[[int(r) for r in rows]] = trained.detach().to(table.device, table.dtype)
    state_dict[key] = table
    return state_dict


# ------------------------------------------------------------------------------------------------------------ replay
class ReplaySampler(torch.utils.data.Sampler):
    """Every main row once per epoch, plus enough replay rows that they are `share` of the epoch, in one random order.

    Indices run over the main rows and then the replay rows. The replay rows are drawn without repeats until the file
    is used up, and only then again, so the file's own mix of languages is the mix that trains.

    Everything is drawn from the loader's generator when the epoch starts, and nothing is kept between epochs. That is
    what resume_position.py needs: walking a finished epoch's sampler makes the same draws, and the generator's state
    at the checkpoint then proves the order."""

    def __init__(self, n_main: int, n_replay: int, share: float, generator=None):
        if not 0.0 < share < 1.0:
            raise ValueError(f"replay share {share} is not between 0 and 1")
        if n_main < 1 or n_replay < 1:
            raise ValueError(f"{n_main} main rows and {n_replay} replay rows: both sets need rows")
        self.n_main, self.n_replay, self.generator = n_main, n_replay, generator
        self.drawn = max(1, round(n_main * share / (1.0 - share)))

    def __len__(self) -> int:
        return self.n_main + self.drawn

    def __iter__(self):
        g = self.generator
        if g is None:                               # unseeded, as torch's RandomSampler does it
            g = torch.Generator().manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        picks = []
        while sum(map(len, picks)) < self.drawn:
            picks.append(torch.randperm(self.n_replay, generator=g))
        pool = torch.cat([torch.arange(self.n_main), self.n_main + torch.cat(picks)[: self.drawn]])
        yield from pool[torch.randperm(len(pool), generator=g)].tolist()


class ReplayTagged(torch.utils.data.Dataset):
    """Marks the replay rows in each batch, so they train the weights and stay out of a baked voice's mean."""

    def __init__(self, base, n_main: int):
        self.base, self.n_main = base, n_main

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        item["replay"] = i >= self.n_main
        return item

    def collate_fn(self, batch):
        out = self.base.collate_fn(batch)
        out["replay"] = torch.tensor([b["replay"] for b in batch], dtype=torch.bool)
        return out


def add_own_rows(voice_means, emb, batch) -> None:
    """Fold a batch into the baked voices' means, leaving its replay rows out."""
    own, voice_idx = ~batch["replay"], batch.get("voice_idx")
    if bool(own.any()):
        voice_means.add_batch(emb[own], None if voice_idx is None else voice_idx[own])


# ------------------------------------------------------------------------------------------------- loss per language
class LanguageLoss:
    """The mean talker loss per language since the last report. It reads the logits the step already has, draws no
    random number and never touches the loss that trains.

    In a one-epoch run every row is seen once, before the model has trained on it. So each number is a held-out
    reading of the model at that step, and a rehearsed language whose line climbs is being forgotten."""

    def __init__(self, labels):
        self.labels, self.window, self.epoch = list(labels), {}, {}

    @torch.no_grad()
    def add(self, logits, targets, groups) -> None:
        per = torch.nn.functional.cross_entropy(logits.detach().float().reshape(-1, logits.size(-1)),
                                                targets.reshape(-1), ignore_index=-100, reduction="none")
        per = per.view(targets.shape).sum(1) / (targets != -100).sum(1).clamp(min=1)
        for g, v in zip(groups.tolist(), per.tolist()):
            for acc in (self.window, self.epoch):
                s, n = acc.get(g, (0.0, 0))
                acc[g] = (s + v, n + 1)

    def _take(self, name) -> dict:
        acc = getattr(self, name)
        setattr(self, name, {})
        return {self.labels[g]: (s / n, n) for g, (s, n) in sorted(acc.items())}

    def take_window(self) -> dict:
        return self._take("window")

    def take_epoch(self) -> dict:
        return self._take("epoch")

    @staticmethod
    def line(means: dict) -> str:
        return " | ".join(f"{k} {m:.4f} (n {n})" for k, (m, n) in means.items())


# ------------------------------------------------------------------------------------------------------------ resume
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(langs: Languages | None, train_jsonl: str, replay_jsonl: str | None, replay_share: float) -> dict | None:
    """What decides which rows train and on which prefix. A resume compares it: the data generator's state proves the
    order of the indices, and says nothing about what an index means. The names and the trained rows are what a scorer
    needs to turn a step checkpoint into an export (src/score_checkpoints.py)."""
    if langs is None:
        return None
    return {"plan": langs.plan, "codec_language_id": langs.ids, "trained_rows": langs.trained,
            "train_jsonl_sha256": _sha256(train_jsonl),
            "replay_jsonl_sha256": _sha256(replay_jsonl) if replay_jsonl else None,
            "replay_share": replay_share if replay_jsonl else 0.0}


def check_resume(saved: dict | None, now: dict | None) -> None:
    if saved == now:
        return
    if saved is None or now is None:
        raise SystemExit(f"RESUME refused: the checkpoint was written {'without' if saved is None else 'with'} "
                         f"--language_plan and this run is {'without' if now is None else 'with'} it")
    raise SystemExit("RESUME refused: not the run that wrote the checkpoint. Different: " + ", ".join(
        f"{k} ({saved.get(k)} then, {now.get(k)} now)" for k in sorted(set(saved) | set(now))
        if saved.get(k) != now.get(k)))


def main(argv) -> int:
    """Check a plan against a starting checkpoint, and rows against the plan, as the trainer will: seconds, no model."""
    if len(argv) < 2:
        print("usage: python trainer/languages.py PLAN.json START_CHECKPOINT [ROWS.jsonl ...]", file=sys.stderr)
        return 2
    try:
        langs = load(argv[0], argv[1])
        for path in argv[2:]:
            with open(path, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh]
            langs.check_rows(rows, path)
            print(f"{path}: {langs.counts(rows)}")
    except (LanguagePlanError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"language plan ok: {langs.ids}, trained rows {langs.trained}"
          + (", copies already in this checkpoint" if langs.applied_before else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Reconstitute the full checkpoint from the public base model and the shipped adapter.

THIS SCRIPT IS FOR SOMEONE WHO DOES NOT HAVE THIS REPOSITORY. It is copied into the
release package and must keep working there, so it depends on `torch` and
`safetensors` and nothing else -- no peft, no transformers, no imports from this tree.
Do not add one for convenience; the convenience is here and the cost is over there.

    python apply_adapter.py --base ./Qwen3-TTS-12Hz-1.7B-Base --adapter . --out ./hk-cantonese

WHAT IT DOES, and why it is more than `B @ A`:

  1. adds the rank-64 LoRA delta to the 196 talker projections it covers;
  2. writes the sparse rows in `extra_tensors.safetensors` -- the baked speakers' rows
     of `talker.model.codec_embedding.weight` (codec index 3000, and 3001 in v0.0.5),
     which are not a low-rank update and cannot live in the adapter;
  3. DROPS the 76 speaker-encoder tensors and sets `tts_model_type` to `custom_voice`,
     because a baked voice and a speaker encoder are two different ways to condition
     the model and shipping both produces one that does neither.

A package whose training gave a language a row of its own carries those rows too, in
`language_rows.safetensors` (at the top or in `lora_adapter/`) or among the rows of step
2. They are rows of the same table as the voices. They are written, their names go into
`config.json`, and `language_rows.json` in the output lists each row with its hash. A
package that names a language whose row it does not carry is refused, by name: that
language would speak on the base's row, as another language, and nothing would say so.
So is a package whose `docs/recovery_report.json` lists a changed row it does not carry,
which shows a lost row even when no name is left.

Step 3 is the one people get wrong. The model card explains the consequence: the
`custom_voice` export cannot be trained from, and reversing it needs the encoder
weights restored AND the type set back, not either alone. Pass `--trainable` for that
variant, which keeps the encoder and leaves the type as `base`. It keeps the language rows.

THE VOICE WITHOUT THE CANTONESE. `--voice-only` does steps 2 and 3 for the voices alone
and skips step 1 and the language rows: the
base model's own weights, unchanged, speaking as this package's voices. It needs only
`adapter_config.json` and `extra_tensors.safetensors`, and it speaks the languages the
base speaks (Chinese is Mandarin there, not Cantonese). The result is compared with the
base tensor by tensor before the script reports success; `--check-voice-only DIR` runs
the same comparison on a directory built earlier and builds nothing.

    python apply_adapter.py --base ./Qwen3-TTS-12Hz-1.7B-Base --adapter . --out ./base-voice --voice-only
    python apply_adapter.py --base ./Qwen3-TTS-12Hz-1.7B-Base --adapter . --check-voice-only ./base-voice

`speech_tokenizer/` (682 MB) is copied from the base unless `--out` already holds one, so
link it there first to save the space.

Verify what you built:

    python apply_adapter.py --base ... --adapter . --out ... --expect-sha256 <digest>

The digest is of the model you BUILD, so the package cannot ship it -- `SHA256SUMS`
covers the weight files you were given. Record the digest from your first rebuild and
pin later ones to it; that is what makes the rebuild reproducible rather than merely
repeatable. Pin it per machine and thread count: the weight change is a float product,
and its last bits follow how many threads computed it. A `--voice-only` build has no
such product, so its digest does not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SPEAKER_ENCODER_PREFIX = "speaker_encoder."
TABLE = "talker.model.codec_embedding.weight"            # voices and languages are rows of this table
LANGUAGE_IDS = "talker_config.codec_language_id"
LANGUAGE_FILES = ("language_rows.safetensors", "lora_adapter/language_rows.safetensors")
REPORTS = ("recovery_report.json", "docs/recovery_report.json")      # packaging moves the first onto the second
NO_TARGET = ("adapter_config.json carries no _target_config that names the voices; refusing to guess "
             "how the voice is baked. Re-run recover_lora.py to record it.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(adapter: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{tensor name: (row indices, row values)} from the package's extra_tensors.safetensors."""
    rows: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    extra_path = adapter / "extra_tensors.safetensors"
    if extra_path.exists():
        with safe_open(str(extra_path), framework="pt") as f:
            for name in sorted({k.split("::")[0] for k in f.keys()}):
                rows[name] = (f.get_tensor(f"{name}::rows").long(),
                              f.get_tensor(f"{name}::values"))
    return rows


class Languages:
    """The language rows and names a package adds to the base. `rows` is {row: vector}, `added` {name: row} for the
    names the base lacks, `trained` the rows the recovery report says training changed, the voices' too, and `faults`
    every reason not to build. `rows` and `added` are empty for a package that adds no language. `tgt` is the package's
    _target_config, None when it has none."""

    def __init__(self, base_cfg: dict, adapter: Path, tgt: dict | None, extra: dict):
        have = {k.lower(): r for k, r in (base_cfg.get("talker_config", {}).get("codec_language_id") or {}).items()}
        self.files, self.rows, self.faults = {}, {}, []
        said = [("adapter_config.json", (tgt or {}).get(LANGUAGE_IDS) or {})]
        for rel in LANGUAGE_FILES:
            if not (adapter / rel).exists():
                continue
            self.files[rel] = sha256(adapter / rel)
            with safe_open(str(adapter / rel), framework="pt") as f:
                said.append((rel, json.loads((f.metadata() or {}).get("codec_language_id", "{}"))))
                for key in f.keys():
                    name, _, row = key.rpartition(".")
                    if name == TABLE and row.isdigit():
                        self._carry(int(row), f.get_tensor(key), rel)
                    else:
                        self.faults.append(f"{rel}: {key} is not a row of {TABLE}")
        names = {}
        for where, ids in said:
            for name, row in ids.items():
                if names.setdefault(name.lower(), row) != row:
                    self.faults.append(f"language {name!r} is row {names[name.lower()]} and, in {where}, row {row}")
        self.added = {n: r for n, r in names.items() if have.get(n) != r}
        self.names = {**have, **names}
        held = extra[TABLE][0].tolist() if TABLE in extra else []
        # Without a _target_config nothing says which rows are voices: such a package builds only as --trainable. With one,
        # a row that is no voice's and no language's is a loss, also when it names no voice at all.
        voices = None if tgt is None else tgt.get("talker_config.spk_id") or {}
        for i, row in enumerate(held):                   # a package may hold every changed row there, not the voices' alone
            if row in self.names.values() if voices is None else row not in voices.values():
                self._carry(row, extra[TABLE][1][i], "extra_tensors.safetensors")
        self.faults += [f"language {n!r} is row {r}, and the package does not carry row {r}"
                        for n, r in sorted(self.added.items()) if r not in self.rows]
        self.faults += [f"row {r} is carried and no voice or language name points at it"
                        for r in sorted(set(self.rows) - set(self.names.values()))]
        report = next((adapter / x for x in REPORTS if (adapter / x).exists()), None)
        changed = json.loads(report.read_text(encoding="utf-8")).get("unexplained", []) if report else []
        table = [x.get("changed_rows") for x in changed if x.get("tensor") == TABLE]
        self.trained = {r for x in table for r in x or []}
        if None in table:
            self.faults.append(f"training changed rows of {TABLE} that {report.name} does not list")
        self.faults += [f"training changed row {r} ({report.name}), and the package does not carry it"
                        for r in sorted(self.trained - set(self.rows) - set(held))]

    def _carry(self, row: int, values: torch.Tensor, where: str) -> None:
        if row in self.rows and not torch.equal(self.rows[row].float(), values.float()):
            self.faults.append(f"language row {row} has two different values, the second in {where}")
        self.rows.setdefault(row, values)

    def without(self, rows: dict) -> dict:
        """`rows` with the language rows taken out: the voices alone."""
        if TABLE not in rows or not self.rows:
            return rows
        idx, vals = rows[TABLE]
        keep = torch.tensor([r not in self.rows for r in idx.tolist()])
        rest = {k: v for k, v in rows.items() if k != TABLE}
        return {**rest, TABLE: (idx[keep], vals[keep])} if bool(keep.any()) else rest

    def beside(self, rows: dict) -> dict:
        """`rows` with every language row in it."""
        voices = self.without(rows)
        if not self.rows:
            return rows
        order = sorted(self.rows)
        idx, vals = torch.tensor(order), torch.stack([self.rows[r].float() for r in order])
        if TABLE in voices:
            idx, vals = torch.cat([voices[TABLE][0], idx]), torch.cat([voices[TABLE][1].float(), vals])
        return {**voices, TABLE: (idx, vals)}

    def record(self, table: torch.Tensor) -> dict:
        """What was written: each row's names, and the sha256 of its bytes as they are in the built model."""
        return {"tensor": TABLE, "dtype": str(table.dtype).removeprefix("torch."), "package_files_sha256": self.files,
                "rows": {str(r): {"names": sorted(n for n, x in self.names.items() if x == r),
                                  "sha256": hashlib.sha256(bytes(raw(table[r]).tolist())).hexdigest()}
                         for r in sorted(self.rows)}}


def voiced_config(model_cfg: dict, tgt: dict) -> dict:
    """The base's config with the baked voices named in it."""
    for k, v in tgt.items():
        if k.startswith("talker_config."):
            model_cfg.setdefault("talker_config", {})[k.split(".", 1)[1]] = v
        else:
            # Includes tts_model_size, which convert_tts_to_gguf.py silently
            # defaults to "0b6" when absent -- converting a 1.7B model as a 0.6B.
            model_cfg[k] = v
    return model_cfg


def raw(t: torch.Tensor) -> torch.Tensor:
    """A tensor's bytes. Comparing bytes also separates 0.0 from -0.0, which `==` does not."""
    return t.contiguous().reshape(-1).view(torch.uint8)


def voice_only_faults(base: Path, adapter: Path, built: Path) -> list[str]:
    """Every way `built` differs from the base other than the released voice rows, the dropped speaker encoder and
    the config that names the voices. Empty means it is the untouched base speaking as the released voices."""
    tgt = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")).get("_target_config")
    rows = read_rows(adapter)
    base_cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    rows = Languages(base_cfg, adapter, tgt, rows).without(rows)
    tgt = tgt or {}
    tgt.pop(LANGUAGE_IDS, None)                          # the untouched base keeps its own languages
    faults: list[str] = []
    same = 0
    if not tgt.get("talker_config.spk_id"):              # absent, null or {}: no row is known to be a voice's
        faults.append(NO_TARGET)
    elif not rows:
        faults.append("the package carries no voice rows")
    with safe_open(str(base / "model.safetensors"), framework="pt") as fb, \
         safe_open(str(built / "model.safetensors"), framework="pt") as fo:
        want = {k for k in fb.keys() if not k.startswith(SPEAKER_ENCODER_PREFIX)}
        have = set(fo.keys())
        dropped = len(set(fb.keys()) - want)
        faults += [f"{k}: missing" for k in sorted(want - have)]
        faults += [f"{k}: not in the base, or a speaker-encoder tensor" for k in sorted(have - want)]
        faults += [f"{k}: the package has voice rows for it and the base does not have it"
                   for k in sorted(set(rows) - want)]
        for k in sorted(want & have):
            a, b = fb.get_tensor(k), fo.get_tensor(k)
            if a.dtype != b.dtype or a.shape != b.shape:
                faults.append(f"{k}: {tuple(b.shape)} {b.dtype}, the base has {tuple(a.shape)} {a.dtype}")
                continue
            if k not in rows:
                if torch.equal(raw(a), raw(b)):
                    same += 1
                else:
                    faults.append(f"{k}: differs from the base")
                continue
            idx, vals = rows[k]
            cast = vals.to(b.dtype)
            if not torch.equal(cast.to(vals.dtype), vals):
                faults.append(f"{k}: the released rows do not fit in {b.dtype} exactly")
            for i, r in enumerate(idx.tolist()):
                if not torch.equal(raw(b[r]), raw(cast[i])):
                    d = (b[r].float() - vals[i].float()).abs().max().item()
                    faults.append(f"{k} row {r}: not the released row (largest difference {d:.4g})")
            keep = torch.ones(a.shape[0], dtype=torch.bool)
            keep[idx] = False
            moved = [r for r in range(a.shape[0]) if keep[r] and not torch.equal(raw(a[r]), raw(b[r]))]
            if moved:
                faults.append(f"{k}: {len(moved)} other row(s) differ from the base, first {moved[:5]}")
    got_cfg = json.loads((built / "config.json").read_text(encoding="utf-8"))
    want_cfg = voiced_config(base_cfg, tgt)
    if not want_cfg.get("tts_model_size"):
        faults.append("config.json: tts_model_size is not set, so a converter may take it for the 0.6B model")
    if got_cfg != want_cfg:
        tw, tg = want_cfg.pop("talker_config", {}), got_cfg.pop("talker_config", {})
        diff = sorted({k for k in {**want_cfg, **got_cfg} if want_cfg.get(k) != got_cfg.get(k)}
                      | {f"talker_config.{k}" for k in {**tw, **tg} if tw.get(k) != tg.get(k)})
        faults.append(f"config.json: not the base's config with the voices named; differs at {', '.join(diff)}")
    print(f"checked {built}: {same} tensors identical to the base, {dropped} speaker-encoder tensors dropped; "
          f"the package's voice rows: " + ", ".join(f"{v[0].tolist()} of {k}" for k, v in rows.items()))
    for x in faults:
        print(f"  FAULT  {x}", file=sys.stderr)
    return faults


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True,
                    help="the Apache-2.0 Qwen3-TTS-12Hz-1.7B-Base directory "
                         "(the -Base variant, not -CustomVoice or -VoiceDesign)")
    ap.add_argument("--adapter", required=True, help="this package")
    ap.add_argument("--out", help="directory to build")
    ap.add_argument("--trainable", action="store_true",
                    help="keep the speaker encoder and leave tts_model_type as 'base', "
                         "producing the variant you can fine-tune from")
    ap.add_argument("--voice-only", action="store_true",
                    help="write the voice rows and skip the Cantonese weight changes: the "
                         "base model as it is, speaking as this package's voices")
    ap.add_argument("--check-voice-only", metavar="DIR",
                    help="build nothing; check that DIR is what --voice-only builds")
    ap.add_argument("--expect-sha256", help="fail unless the built model.safetensors matches")
    ap.add_argument("--device", default="cpu",
                    help="'cuda' is faster; 'cpu' needs about 8 GB of RAM")
    args = ap.parse_args()
    if args.voice_only and args.trainable:
        ap.error("--voice-only with --trainable would build the base with rows no voice name points at")
    if not args.out and not args.check_voice_only:
        ap.error("--out is required")

    base = Path(args.base)
    adapter = Path(args.adapter)

    base_st = base / "model.safetensors"
    if not base_st.exists():
        print(f"no model.safetensors in {base}\n"
              "Download the base first: Qwen/Qwen3-TTS-12Hz-1.7B-Base (Apache-2.0).\n"
              "Note the -Base suffix: upstream also ships -CustomVoice and\n"
              "-VoiceDesign variants, and this adapter is built against -Base.",
              file=sys.stderr)
        return 2
    cfg_path = adapter / "adapter_config.json"
    if not cfg_path.exists():
        print(f"no adapter_config.json in {adapter}", file=sys.stderr)
        return 2

    if args.check_voice_only:
        faults = voice_only_faults(base, adapter, Path(args.check_voice_only))
        print("NOT a voice-only build" if faults else "OK: the untouched base with the released voice rows")
        return 1 if faults else 0
    out = Path(args.out)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    scaling = cfg["lora_alpha"] / cfg["r"]

    # ---- gather the adapter deltas -------------------------------------------------
    deltas: dict[str, torch.Tensor] = {}
    if not args.voice_only:
        with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt") as f:
            stems = sorted({k.rsplit(".lora_", 1)[0] for k in f.keys()})
            for stem in stems:
                A = f.get_tensor(f"{stem}.lora_A.weight").to(args.device).float()
                B = f.get_tensor(f"{stem}.lora_B.weight").to(args.device).float()
                deltas[stem[len("base_model.model."):] + ".weight"] = (B @ A) * scaling

    rows = read_rows(adapter)
    model_cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    languages = Languages(model_cfg, adapter, cfg.get("_target_config"), rows)
    tgt = cfg.get("_target_config") or {}
    if args.voice_only:
        rows = languages.without(rows)
        tgt.pop(LANGUAGE_IDS, None)
    elif languages.faults:
        print("refusing to build from this package:\n  - " + "\n  - ".join(languages.faults), file=sys.stderr)
        return 1
    else:
        rows = languages.beside(rows)
    if not args.trainable and not tgt.get("talker_config.spk_id"):         # said before anything is written
        print(NO_TARGET, file=sys.stderr)
        return 1
    if args.voice_only and not rows:
        print(f"no voice rows in {adapter / 'extra_tensors.safetensors'}; nothing to build", file=sys.stderr)
        return 2

    print(f"adapter: rank {cfg['r']}, scaling {scaling}, {len(deltas)} modules, "
          f"{len(rows)} sparse tensor(s)")

    # ---- rebuild -------------------------------------------------------------------
    built: dict[str, torch.Tensor] = {}
    n_delta = n_row = n_dropped = 0
    with safe_open(str(base_st), framework="pt") as f:
        for key in f.keys():
            if key.startswith(SPEAKER_ENCODER_PREFIX) and not args.trainable:
                n_dropped += 1
                continue
            T = f.get_tensor(key)
            if key in deltas or key in rows:
                W = T.to(args.device).float()
                if key in deltas:
                    W = W + deltas[key]
                    n_delta += 1
                if key in rows:
                    idx, vals = rows[key]
                    W[idx.to(args.device)] = vals.to(args.device).float()
                    n_row += 1
                T = W.to(T.dtype).cpu()
            built[key] = T.contiguous()

    print(f"applied {n_delta} LoRA deltas, {n_row} sparse tensor(s), "
          f"dropped {n_dropped} speaker-encoder tensors")

    out.mkdir(parents=True, exist_ok=True)
    save_file(built, str(out / "model.safetensors"))

    # ---- carry the rest of the base, then fix the config ---------------------------
    for name in ("generation_config.json", "merges.txt", "preprocessor_config.json",
                 "tokenizer_config.json", "vocab.json"):
        src = base / name
        if src.exists():
            shutil.copy2(src, out / name)
    sp = base / "speech_tokenizer"
    if sp.is_dir() and not (out / "speech_tokenizer").exists():
        shutil.copytree(sp, out / "speech_tokenizer")

    if not args.trainable:
        # Both halves, together. Setting the type without dropping the encoder leaves
        # dead weights; dropping the encoder without setting the type gives you
        # `model.speaker_encoder(...)` on None at the first forward pass.
        #
        # THESE VALUES ARE COPIED FROM THE ORIGINAL CHECKPOINT, not decided here.
        # `spk_id` is a name -> codec-index map ({"hk_cantonese_speaker": 3000}), and
        # an earlier version of this script inferred a bare list from a registry field
        # that looked similar. A list carries no index, so the baked voice the whole
        # export exists to deliver would have had nowhere to resolve to.
        voiced_config(model_cfg, tgt)
    if languages.rows and not args.voice_only:
        model_cfg["talker_config"].setdefault("codec_language_id", {}).update(languages.added)
        record = languages.record(built[TABLE])
        (out / "language_rows.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        for r, x in record["rows"].items():
            print(f"language row {r}: {', '.join(x['names'])}  sha256 {x['sha256']}")
    elif languages.rows:
        print(f"left out: language rows {sorted(languages.rows)}, which are the Cantonese model's")
    (out / "config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    # The package's README describes the Cantonese model, so a voice-only build does not carry it.
    for doc in (("LICENSE", "NOTICE") if args.voice_only else ("README.md", "LICENSE", "NOTICE")):
        src = adapter / doc
        if src.exists():
            shutil.copy2(src, out / doc)

    if args.voice_only and voice_only_faults(base, adapter, out):
        print(f"\n{out} is NOT the base with the released voice rows", file=sys.stderr)
        return 1

    print(f"\nwrote {out}")
    print(f"  tts_model_type = {model_cfg.get('tts_model_type')}"
          f"{'  (trainable)' if args.trainable else '  (inference only)'}")

    digest = sha256(out / "model.safetensors")
    print(f"  model.safetensors sha256 {digest}")
    if args.expect_sha256:
        if digest == args.expect_sha256:
            print("  MATCHES --expect-sha256")
        else:
            print(f"\nMISMATCH: expected {args.expect_sha256}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

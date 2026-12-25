#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The adapter package that carries a language's row, and the checks on what is made from it.

    python src/row_package.py only-row --before v0.0.5-q8_0.gguf --after v0.0.6-q8_0.gguf --row 2087
                                          the two converted files are the same but for that row and the names on it

A release is an adapter: v0.0.5's two weight files as they are, the row in `language_rows.safetensors`, and the row's names
in `adapter_config.json`. recipe.py makes one (`row-package`), builds the model from it and compares that with the model the
row was exported into. `last_check` holds the files against the hashes in the profile, and takes nothing else for them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

TABLE = "talker.model.codec_embedding.weight"               # voices and languages are rows of this table
GGUF_TABLE = "talker.codec_embd.weight"                     # the same table in a converted file
ROWS_FILE, CONFIG_FILE = "language_rows.safetensors", "adapter_config.json"
WEIGHT_FILES = ("adapter_model.safetensors", "extra_tensors.safetensors")       # the Cantonese and the voices
PACKAGE_FILES = (*WEIGHT_FILES, ROWS_FILE, CONFIG_FILE)
LANGUAGE_IDS = "talker_config.codec_language_id"
TALKERS = ("q8_0", "q4_0")
TALKER_NAME = re.compile(r"qwen-talker-(?:.+-)?(q8_0|q4_0)\.gguf")
CODEC_FILE = "qwen-tokenizer-12hz-q8_0.gguf"                # the sound codec, in every release's GGUF folder
ALSO_V005 = (*WEIGHT_FILES, CODEC_FILE)                     # the same files in v0.0.5: they say nothing about the row
HOLD_THE_ROW = (ROWS_FILE, *TALKERS)
ROUNDING = 0.002        # adding the adapter again on another number of threads moves weights by their last bits: 0.00195 at most, measured


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def row_sha256(rows_file: Path, row: int) -> str:
    """sha256 of the row's own numbers. The file around them can differ while they are the same."""
    with open(rows_file, "rb") as fh:
        held = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        first = fh.tell()
        if (at := held.get(f"{TABLE}.{row}")) is None:
            raise SystemExit(f"{rows_file} does not hold row {row}; it holds {', '.join(k for k in held if k[0] != '_') or 'nothing'}")
        begin, end = at["data_offsets"]
        fh.seek(first + begin)
        return hashlib.sha256(fh.read(end - begin)).hexdigest()


def package_config(config: dict, languages: dict, base_name: str) -> dict:
    """The earlier package's config with the base named as it is published, and the languages put before the voices."""
    target = config.get("_target_config") or {}
    if not target.get("talker_config.spk_id"):
        raise SystemExit("the earlier package's adapter_config.json names no voice")
    named = {}
    for k, v in target.items():
        if k == "talker_config.spk_id":
            named[LANGUAGE_IDS] = languages
        named.setdefault(k, v)
    return {**config, "base_model_name_or_path": base_name, "_target_config": named}


def make_package(before: Path, export: Path, out: Path, base_name: str) -> dict[str, str]:
    """`before`'s weights, `export`'s row and the names of its languages. Returns each file's sha256."""
    if out.exists():
        shutil.rmtree(out)                                  # only ever a package this stage made
    out.mkdir(parents=True)
    for name in WEIGHT_FILES:
        shutil.copyfile(before / name, out / name)
    shutil.copyfile(export / ROWS_FILE, out / ROWS_FILE)
    languages = json.loads((export / "config.json").read_text(encoding="utf-8"))["talker_config"]["codec_language_id"]
    config = package_config(json.loads((before / CONFIG_FILE).read_text(encoding="utf-8")), languages, base_name)
    (out / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
    sums = {n: sha256(out / n) for n in PACKAGE_FILES}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items() if n != CONFIG_FILE), encoding="utf-8",
                                    newline="\n")
    return sums


def rebuilt_faults(export: Path, rebuilt: Path, package: Path) -> tuple[list[str], float]:
    """Every way the model built from the package is not the one the row was exported into, and how far the adapter's own
    weights are apart. Those may differ in their last bit (ROUNDING). Everything else, the row too, has to be the same."""
    import torch
    from safetensors import safe_open
    with safe_open(str(package / WEIGHT_FILES[0]), framework="pt") as f:
        adapted = {k.rsplit(".lora_", 1)[0].removeprefix("base_model.model.") + ".weight" for k in f.keys()}
    bits = lambda t: t.contiguous().reshape(-1).view(torch.uint8)  # noqa: E731
    faults, most = [], 0.0
    with safe_open(str(export / "model.safetensors"), framework="pt") as a, \
         safe_open(str(rebuilt / "model.safetensors"), framework="pt") as b:
        if set(a.keys()) != set(b.keys()):
            return [f"tensors in one of the two only: {sorted(set(a.keys()) ^ set(b.keys()))[:5]}"], most
        for k in a.keys():
            x, y = a.get_tensor(k), b.get_tensor(k)
            if x.shape != y.shape or x.dtype != y.dtype:
                faults.append(f"{k}: another shape or type")
            elif not torch.equal(bits(x), bits(y)):
                apart = float((x.float() - y.float()).abs().max())
                if k in adapted and apart <= ROUNDING:
                    most = max(most, apart)
                else:
                    faults.append(f"{k}: up to {apart:.4g} apart")
    a, b = (json.loads((d / "config.json").read_text(encoding="utf-8")) for d in (export, rebuilt))
    faults += [f"config.json: {k} differs" for k in sorted({*a, *b}) if a.get(k) != b.get(k)]
    return faults, most


def only_row_faults(before: Path, after: Path, row: int, names: dict[str, int]) -> list[str]:
    """Every way two converted files differ besides `row` of the table and `names` in the list of languages."""
    import numpy as np
    from gguf import GGUFReader
    a, b = GGUFReader(str(before)), GGUFReader(str(after))
    fields = [{k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")} for r in (a, b)]
    lists = [k for k in fields[1] if k.endswith((".language_names", ".language_ids"))]
    faults, languages = [], []
    for f in fields:
        both = [f.pop(next((k for k in lists if k.endswith(end)), ""), []) for end in ("_names", "_ids")]
        languages.append(dict(zip(*both)))
    if languages[1] != {**languages[0], **names}:
        faults.append(f"the languages are {languages[1]}, not {languages[0]} and {names}")
    faults += [f"{k} differs" for k in sorted({*fields[0], *fields[1]}) if fields[0].get(k) != fields[1].get(k)]
    x, y = ({t.name: t for t in r.tensors} for r in (a, b))
    if list(x) != list(y):
        return faults + [f"tensors in one of the two only, or in another order: {sorted({*x} ^ {*y})[:5]}"]
    changed = False
    for k, t in x.items():
        u = y[k]
        if t.tensor_type != u.tensor_type or t.shape.tolist() != u.shape.tolist():
            faults.append(f"{k}: another shape or type")
        elif not np.array_equal(p := np.asarray(t.data).view(np.uint8), q := np.asarray(u.data).view(np.uint8)):
            apart = np.flatnonzero((p.reshape(int(t.shape[-1]), -1) != q.reshape(int(t.shape[-1]), -1)).any(axis=1)).tolist()
            if k == GGUF_TABLE and apart == [row]:
                changed = True
            else:
                faults.append(f"{k}: differs" + (f" in rows {apart[:5]}" if k == GGUF_TABLE else ""))
    return faults + ([] if changed else [f"row {row} is the same in both files: nothing was added"])


def what_it_is(f: Path) -> str | None:
    """Which hash a file is held against: its own name's, or q8_0 or q4_0 for a talker. A talker is known by its whole name,
    because the sound codec's file ends in q8_0.gguf as well."""
    if f.name in (*PACKAGE_FILES, CODEC_FILE):
        return f.name
    talker = TALKER_NAME.fullmatch(f.name)
    return talker[1] if talker else None


def last_check(files: list[Path], want: dict[str, str], row: int) -> list[tuple[str, str, str]]:
    """(name, "same" or what is wrong, sha256) for each file, and for the row inside the rows file. A hash that the profile
    does not have is an error, never a pass."""
    if lacks := [k for k in (*PACKAGE_FILES, "row", *TALKERS, CODEC_FILE) if not want.get(k)]:
        raise SystemExit(f"the profile has no hash for {', '.join(lacks)}, so nothing can be called the same")
    out = []
    for f in files:
        name = what_it_is(f)
        if name is None:
            raise SystemExit(f"{f} is not a file that this check has a hash for: it takes {', '.join(PACKAGE_FILES)}, {CODEC_FILE} "
                             f"and talkers named {' or '.join(f'qwen-talker-...{k}.gguf' for k in TALKERS)}")
        got = sha256(f) if f.is_file() else None
        out.append((name, "missing" if got is None else "same" if got == want[name] else "NOT THE SAME", got or "-"))
        if name == ROWS_FILE and got:
            got = row_sha256(f, row)
            out.append(("row", "same" if got == want["row"] else "NOT THE SAME", got))
    return out


def without_the_row(names: list[str]) -> str:
    """What to say of right files when none of them holds the row, or "" when one does."""
    if any(n in HOLD_THE_ROW for n in names):
        return ""
    old = [n for n in names if n in ALSO_V005]
    why = [f"{', '.join(old)} {'is' if len(old) == 1 else 'are'} also v0.0.5's"] if old else []
    why += [f"{CONFIG_FILE} only names the row"] if CONFIG_FILE in names else []
    return f"right, but this does not show that the row is there: {', and '.join(why)}. Check {ROWS_FILE} or a talker too"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("make", help="the package: an earlier one's weights, an export's row and names")
    m.add_argument("--before", type=Path, required=True, help="the earlier adapter package")
    m.add_argument("--export", type=Path, required=True, help="what train_language_rows.py export wrote")
    m.add_argument("--base-name", required=True)
    m.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("rebuilt", help="the model built from the package is the one the row was exported into")
    b.add_argument("--export", type=Path, required=True)
    b.add_argument("--rebuilt", type=Path, required=True)
    b.add_argument("--package", type=Path, required=True)
    o = sub.add_parser("only-row", help="two converted files are the same but for one row and its names")
    o.add_argument("--before", type=Path, required=True)
    o.add_argument("--after", type=Path, required=True)
    o.add_argument("--row", type=int, default=2087)
    o.add_argument("--names", type=json.loads, default={"cmn": 2087, "mandarin": 2087}, help="the names on it, as JSON")
    a = ap.parse_args()
    if a.what == "make":
        for name, digest in make_package(a.before, a.export, a.out, a.base_name).items():
            print(f"{digest}  {name}")
        return 0
    if a.what == "rebuilt":
        faults, most = rebuilt_faults(a.export, a.rebuilt, a.package)
        good = "the package builds the model the row was exported into" + (
            f"; the adapter's own weights are up to {most:.4g} apart, the rounding of another build" if most else ", bit for bit")
    else:
        faults = only_row_faults(a.before, a.after, a.row, a.names)
        good = f"the same, but for row {a.row} and its names {', '.join(a.names)}"
    print("REFUSED:\n  " + "\n  ".join(faults[:20]) if faults else good)
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())

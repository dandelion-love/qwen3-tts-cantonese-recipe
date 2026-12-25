#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The untouched base with your voice in it, as a model file: what `recipe.py languages` compares a build with.

    python src/base_voice.py --base BASE --source EXPORT --voice NAME=ROW --model-size 1b7 --key KEY --work DIR

Only the rows of the voices are written into a copy of the base, and its config gets their names. Everything else is the
base's, so whatever the build reads worse in this voice was lost in training. The base itself is never written to: the copy has
its own weights file and its own config, and links for the rest. The copy is deleted once it is converted.

It is made again only when the base, the export's voice rows or the voices are other ones than last time, or when the file is no
longer the one that was made: another build with the same key writes to the same place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_voices import KEY, bake, codec_file, parse_voices  # noqa: E402


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def made_from(base: Path, source: Path, voices: dict[str, int]) -> dict:
    """What the file is made from: the base's size and time (its weights are gigabytes), and the voice rows themselves."""
    import torch
    from safetensors import safe_open
    with safe_open(str(codec_file(source)), "pt") as s:
        rows = s.get_slice(KEY)
        took = {n: hashlib.sha256(rows[r:r + 1].to(torch.float32).numpy().tobytes()).hexdigest() for n, r in voices.items()}
    at = codec_file(base).stat()
    return {"base": [str(Path(base).resolve()), at.st_size, at.st_mtime_ns], "voices": {n: [r, took[n]] for n, r in voices.items()}}


def copy_of(base: Path, out: Path) -> Path:
    """The base, with links for all that is not changed."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    own = {codec_file(base).name, "config.json"}
    for f in sorted(Path(base).iterdir()):
        if f.name in own:
            shutil.copyfile(f, out / f.name)
        elif not f.name.startswith("."):
            (out / f.name).symlink_to(f.resolve(), target_is_directory=f.is_dir())
    return out


def make(base: Path, source: Path, voices: dict[str, int], size: str, key: str, work: Path, convert=None) -> Path:
    """The model file. `convert(folder, key)` gives the folder that holds it; the tests put a stand-in there."""
    from score_checkpoints import set_custom_voice
    note, want = work / "base-voice.json", made_from(base, source, voices)
    try:
        there = json.loads(note.read_text(encoding="utf-8"))
        if there["made_from"] == want and there["sha256"] == sha256(there["talker"]):
            print(f"the base with this voice is there already: {there['talker']}")
            return Path(there["talker"])
    except (OSError, ValueError, KeyError):
        pass
    if convert is None:
        import gguf_backend as gb
        convert = lambda folder, name: gb.ensure_converted(folder, key=name, quant="q8_0", force=True)  # noqa: E731
    copy = copy_of(base, work / "base-voice")
    try:
        bake(copy, source, voices, model_size=size)
        set_custom_voice(copy)
        talker, = Path(convert(copy, key)).glob("qwen-talker-*.gguf")
    finally:
        shutil.rmtree(copy, ignore_errors=True)
    note.write_text(json.dumps({"talker": str(talker), "sha256": sha256(talker), "made_from": want}, indent=1) + "\n", encoding="utf-8")
    return talker


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True, help="the build's export, which carries the voices")
    ap.add_argument("--voice", action="append", required=True, metavar="NAME=ROW")
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--key", required=True, help="what the converted file is filed under")
    ap.add_argument("--work", type=Path, required=True, help="a folder outside this repository")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    print(make(a.base, a.source, parse_voices(a.voice), a.model_size, a.key, a.work))
    return 0


if __name__ == "__main__":
    sys.exit(main())

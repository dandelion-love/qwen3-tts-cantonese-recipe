#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The clips a Mandarin row is trained on: the untouched base model reads the chosen sentences in the released voice.

    python recipe.py row-clips --profile v0_0_6      for a build of your own: --profile 1_7b, and the voice is yours

The model that is to learn Mandarin speaks Cantonese for `chinese`. The base it grew from speaks Mandarin there, and with
the released voice's row in it, it speaks that Mandarin in that voice. So the base makes the clips, and they are judged:

  1. RENDER   each sentence once, at a seed that comes from its id. The renderer writes the codes it made beside the sound.
  2. READ     Qwen3-ASR writes down what it hears, told that it is Chinese. SenseVoice does too, and says whether it heard
              Mandarin or Cantonese.
  3. KEEP     a clip goes if it ran into the length limit, is over 14.8 s, is over twice or under half the usual pace, is
              read back wrong by either recogniser, or is Cantonese. The first 640 kept ones, in the order of the list, are used.
  4. WRITE    train.jsonl and dev.jsonl: the text, `cmn`, and EVERY frame the renderer made.

WHOLE CLIPS. The recognisers hear a clip with its silent ends cut to 0.12 s. The codes are not cut. The model begins a clip
with a few frames of near silence, and a row trained on clips without them loses the first character of one sentence in
five (docs/other-languages.md).

THE CHECKS ON THE CHECK, before the clips are used: 16 kept clips held against the wrong sentence must all go, at least 12
of 16 with their middle fifth cut out must go, and at least 22 of 24 clips of the Cantonese model must be heard as Cantonese.
Fewer than half of the first 40 clips kept also stops the run.

THE RELEASE'S OWN CHOICE. The release was chosen with a second reader that this stage does not use (Whisper large-v3 in the
place of SenseVoice's text). So the profile names which clips it kept, one bit a clip. The bits count only for the same
clips: if yours come out the same, code for code, those are used, and the run says where the rules above would differ. If
yours are not the same, the rules above decide.

A stopped run goes on where it was: give the same command again. Everything is written under --out, which holds Common
Voice sentences and stays outside this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import row_lines as rl  # noqa: E402

RATE, FRAME, BOOKS, CODES = 24000, 1920, 16, 2048               # samples a second and a frame; codes a frame, and their range
FRAMES_PER_S = RATE / FRAME
READERS = ("qwen", "sensevoice")


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_talker(folder: Path) -> str:
    """The hash of the one model file in a folder, 2 GB, without holding it in memory."""
    talker, = Path(folder).glob("qwen-talker-*.gguf")
    h = hashlib.sha256()
    with open(talker, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_whole(p: Path, text: str) -> None:
    """The file appears only when all of it is there."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(p)


def read_rows(p: Path) -> list[dict]:
    """A .jsonl; a last line that a stop cut short is passed over."""
    out = []
    for line in p.read_text(encoding="utf-8").split("\n") if p.is_file() else []:
        try:
            out += [json.loads(line)] if line.strip() else []
        except ValueError:
            pass
    return out


def seed_of(line_id: str, s: dict) -> int:
    return int(rl.sha(f"{s['seed_word']}|{line_id}|0")[:8], 16) % 2**31


def limit_frames(s: dict) -> int:
    """The most frames one clip may have: the longest line at three times the usual pace. One number for all of them,
    because the renderer takes it when it starts."""
    return math.ceil(s["limit_times"] * s["seconds_a_character"] * s["longest_line"] * FRAMES_PER_S)


def drop_reason(text: str, clip: dict, heard: dict, s: dict, share: float = 1.0) -> str | None:
    """Why a clip is not used, or None. The real clips and the planted faults go through the same lines; `share` is how much
    of a planted clip's speech is left."""
    seconds = clip["speech_s"] * share
    first, last = clip["start_sample"] // FRAME, math.ceil(clip["end_sample"] / FRAME)
    if clip["raw_s"] >= (limit_frames(s) - 1) / FRAMES_PER_S:
        return "ran into the length limit"
    if max(seconds, (last - first) * share / FRAMES_PER_S) > s["longest_s"]:
        return "too long"
    pace = seconds / len(text) / s["seconds_a_character"]
    if pace > s["slowest"] or pace < s["fastest"]:
        return "too slow" if pace > s["slowest"] else "too fast"
    return "read back wrong" if any(rl.misread(text, heard[r]) > s[f"{r}_limit"] + 1e-9 for r in READERS) else None


def frames_of(dump: dict, samples: int, rate: int) -> list[list[int]]:
    """The renderer's codes as frames. Refused when they are not the codes of the sound beside them."""
    n, books, flat = int(dump["frames"]), int(dump["codebooks"]), [int(c) for c in dump["codes"]]
    if books != BOOKS or len(flat) != n * books or not n:
        raise ValueError(f"{len(flat)} codes for {n} frames of {books}")
    if rate != RATE or samples != n * FRAME:
        raise ValueError(f"{samples} samples at {rate} Hz are not {n} frames")
    if not all(0 <= c < CODES for c in flat):
        raise ValueError(f"a code outside 0 to {CODES - 1}")
    return [flat[i:i + books] for i in range(0, len(flat), books)]


def codes_sha256(clips: list[dict]) -> str:
    """One hash over the codes of these clips, in order: the same number means the same sound came out."""
    h = hashlib.sha256()
    for c in clips:
        h.update((json.dumps(c["codes"]) + "\n").encode())
    return h.hexdigest()


def bits(hexed: list[str], n: int) -> list[bool]:
    text = "".join(hexed)
    if len(text) != 2 * math.ceil(n / 8):
        raise SystemExit(f"the profile's kept clips are {len(text)} hex digits, not the {2 * math.ceil(n / 8)} of {n} clips")
    return [x == "1" for x in "".join(f"{b:08b}" for b in bytes.fromhex(text))][:n]


# ------------------------------------------------------------------------------------------------ the three programs
class Machine:
    """What needs the models: each part in a process of its own, so that the card is free again after it. The tests put a
    stand-in here."""

    def __init__(self, out: Path, base: Path, cantonese: Path, voice: str, language: str, device: str = "cuda:0"):
        self.out, self.models, self.voice, self.language = out, {"made": base, "cantonese": cantonese}, voice, language
        self.device = device

    def _child(self, part: str, job: dict, hidden: bool = False) -> None:
        f = self.out / "jobs" / f"{part}.json"
        write_whole(f, json.dumps(job, ensure_ascii=False))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if hidden else None
        if rc := subprocess.run([sys.executable, str(Path(__file__).resolve()), part, str(f)], env=env).returncode:
            raise SystemExit(f"{part} stopped with exit {rc}; the same command goes on from here")

    def render(self, group: str, jobs: list[dict]) -> None:
        self._child("render", {"model": str(self.models[group]), "voice": self.voice, "language": self.language, "clips": jobs})

    def qwen(self, jobs: list[dict], to: Path) -> None:
        self._child("qwen", {"clips": jobs, "to": str(to), "device": self.device})

    def sensevoice(self, jobs: list[dict], to: Path) -> None:
        self._child("sensevoice", {"clips": jobs, "to": str(to)}, hidden=True)


def part_render(job: dict) -> None:
    import re

    import numpy as np
    import gguf_backend as gb
    from audio_trim import trim_edges
    from audio_uri import write_flac
    gb.require()
    folder = Path(job["model"])
    talker, = folder.glob("qwen-talker-*.gguf")
    made_by, row = sha_file(talker), gb.model_languages(folder).get(job["language"])
    model, t0 = gb.GGUFModel(folder, "row", max_edge_s=None), time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="row-codes-") as td:
            dump, limit = Path(td) / "codes.json", job["clips"][0]["limit"]
            start = ["--speaker", job["voice"], "--max-tokens", str(limit), "-l", gb.language_code(job["language"], folder),
                     "--dump-generated-codes", str(dump)]        # given at the start, it is written anew for every request
            for n, c in enumerate(job["clips"], 1):
                dump.unlink(missing_ok=True)
                (sound,), rate = model._render_serve([c["text"]], start, c["seed"])
                if not dump.is_file():
                    raise SystemExit("the renderer wrote no codes: build it with scripts/build_gguf_runtime.sh")
                sound = np.asarray(sound, dtype=np.float32)
                codes = frames_of(json.loads(dump.read_text()), len(sound), rate)
                y, cut = trim_edges(sound, rate, max_edge_s=0.12)
                flac = write_flac(Path(c["to"]), y, rate)
                write_whole(flac.with_suffix(".json"), json.dumps({
                    "seed": c["seed"], "limit": limit, "voice": job["voice"], "language": job["language"], "made_by": made_by,
                    "raw_s": cut["raw_s"], "speech_s": cut["trimmed_s"], "start_sample": cut["start_sample"],
                    "end_sample": cut["end_sample"], "sound_sha256": sha_file(flac), "codes": codes}))
                if n == 1:
                    said = re.findall(r"^\s*Language: .* \(row (-?\d+)\)", Path(model._log.name).read_text(errors="replace"), re.M)
                    if said and int(said[-1]) != row:
                        raise SystemExit(f"the renderer used row {said[-1]} for {job['language']!r}; the model has it on {row}")
                if n % 50 == 0 or n == len(job["clips"]):
                    print(f"  rendered {n} of {len(job['clips'])} in {time.time() - t0:.0f} s", flush=True)
    finally:
        model.close()


def part_qwen(job: dict) -> None:
    import steps
    asr = steps._asr(job["device"])
    with open(job["to"], "a", encoding="utf-8") as fh:
        for i in range(0, len(job["clips"]), 8):
            group = job["clips"][i:i + 8]
            for c, r in zip(group, asr.transcribe([c["path"] for c in group], language="Chinese"), strict=True):
                fh.write(json.dumps({"key": c["key"], "sound": sha_file(c["path"]), "heard": r.text}, ensure_ascii=False) + "\n")
            fh.flush()


def part_sensevoice(job: dict) -> None:
    """On the processor. SenseVoice names the language in the first of the four places before the sound. `cantonese` is
    Cantonese against Mandarin there, and 0.5 when it named neither. Its front end adds noise unless it is told not to when it
    is built, so the first clip is read twice and has to score the same."""
    import glob
    import re

    import librosa
    import soundfile as sf
    import torch
    from funasr import AutoModel

    import steps
    at = glob.glob(os.path.expanduser(f"~/.cache/modelscope/models/{steps.SENSEVOICE.replace('/', '--')}/snapshots/*/"))
    if not at:
        raise SystemExit(f"{steps.SENSEVOICE} is not in the local ModelScope cache (docs/commands.md)")
    am = AutoModel(model=at[0], device="cpu", disable_update=True, disable_pbar=True, frontend_conf={"dither": 0.0})
    ctc, sp = am.model.ctc, am.kwargs["tokenizer"].sp
    ids = {t: next(i for i in range(sp.GetPieceSize()) if sp.IdToPiece(i) == f"<|{t}|>") for t in ("zh", "yue")}
    seen, plain = [], ctc.log_softmax
    ctc.log_softmax = lambda x: seen.append(plain(x)) or seen[-1]       # the very scores its text is made from

    def read(path):
        y, sr = sf.read(path, dtype="float32")
        seen.clear()
        text = am.generate(input=librosa.resample(y, orig_sr=sr, target_sr=16000), language="auto", use_itn=False,
                           cache={})[0]["text"]
        first = seen[0][0, 0]
        named = re.match(r"<\|(\w+)\|>", text)
        zh, yue = (float(first[ids[t]].exp()) for t in ("zh", "yue"))
        if (int(first.argmax()) in ids.values()) != bool(named and named[1] in ids):
            raise SystemExit("SenseVoice's language is not where this code looks for it: another version of funasr?")
        return first, re.sub(r"<\|[^|]*\|>", "", text), round(yue / (zh + yue), 6) if named and named[1] in ids else 0.5

    if not torch.equal(*(read(job["clips"][0]["path"])[0] for _ in range(2))):
        raise SystemExit("SenseVoice gave one clip two scores: its front end still adds noise")
    with open(job["to"], "a", encoding="utf-8") as fh:
        for c in job["clips"]:
            _, heard, yue = read(c["path"])
            fh.write(json.dumps({"key": c["key"], "sound": sha_file(c["path"]), "heard": heard, "cantonese": yue},
                                ensure_ascii=False) + "\n")
            fh.flush()


# --------------------------------------------------------------------------------------------------------- the clips
class Clips:
    def __init__(self, out: Path, lines: list[dict], s: dict, machine, name: str = "cmn"):
        self.out, self.lines, self.s, self.machine, self.name = Path(out), lines, s, machine, name
        self._made_by = {}

    def made_by(self, group: str) -> str:
        """The hash of the model file that makes this group's clips."""
        if (folder := self.machine.models[group]) not in self._made_by:
            self._made_by[folder] = sha_talker(folder)
        return self._made_by[folder]

    def flac(self, key: str) -> Path:
        """`made/ID`, `cut/ID` and `cantonese/ID`."""
        return self.out / f"{key}.flac"

    def record(self, key: str) -> dict | None:
        """What is written of a clip, or None when the clip is not whole, was asked for otherwise, is another sound, or is of
        another model or voice."""
        f, by = self.flac(key), (self.made_by(key.split("/")[0]), self.machine.voice)
        try:
            r = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            asked = (seed_of(f.stem, self.s), limit_frames(self.s))
            return r if (r["seed"], r["limit"]) == asked and (r["made_by"], r["voice"]) == by and r["sound_sha256"] == sha_file(f) else None
        except (OSError, ValueError, KeyError):
            return None

    def render(self, group: str, lines: list[dict]) -> None:
        jobs = [{"text": x["text"], "seed": seed_of(x["id"], self.s), "limit": limit_frames(self.s),
                 "to": str(self.flac(f"{group}/{x['id']}"))} for x in lines if self.record(f"{group}/{x['id']}") is None]
        if jobs:
            print(f"{group}: {len(jobs)} clips to render", flush=True)
            self.machine.render(group, jobs)
        if left := sum(self.record(f"{group}/{x['id']}") is None for x in lines):
            raise SystemExit(f"{left} of {len(lines)} clips were not rendered")

    def readings(self, reader: str) -> dict[str, dict]:
        """Only of the sound that is there now: a clip that was made again is read again."""
        now = {}

        def present(r):
            if r["key"] not in now:
                f = self.flac(r["key"])
                now[r["key"]] = sha_file(f) if f.is_file() else None
            return now[r["key"]] == r["sound"]
        return {r["key"]: r for r in read_rows(self.out / f"{reader}.jsonl") if present(r)}

    def read(self, keys: list[str], readers=READERS) -> None:
        for reader in readers:
            have, to = self.readings(reader), self.out / f"{reader}.jsonl"
            if todo := [{"key": k, "path": str(self.flac(k))} for k in keys if k not in have]:
                print(f"{reader}: {len(todo)} clips to read", flush=True)
                if to.is_file():                            # end a line that a stop cut short
                    write_whole(to, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in read_rows(to)))
                getattr(self.machine, reader)(todo, to)
            if left := len(set(keys) - self.readings(reader).keys()):
                raise SystemExit(f"{reader} did not read {left} of {len(keys)} clips")

    def make(self, n: int) -> None:
        self.render("made", self.lines[:n])
        self.read([f"made/{x['id']}" for x in self.lines[:n]])

    def judge(self, n: int) -> list[str | None]:
        """For each of the first n lines, why its clip goes, or None."""
        heard, out = {r: self.readings(r) for r in READERS}, []
        for x in self.lines[:n]:
            k = f"made/{x['id']}"
            why = drop_reason(x["text"], self.record(k), {r: heard[r][k]["heard"] for r in READERS}, self.s)
            out.append(why or ("spoken as Cantonese" if heard["sensevoice"][k]["cantonese"] >= 0.5 else None))
        return out

    def checks(self, why: list[str | None]) -> dict:
        """The planted faults, on the first kept clips. Any that gets through stops the run."""
        s = self.s
        kept = [x for x, w in zip(self.lines, why) if w is None]
        if len(kept) < s["least_kept"] * len(why):
            raise SystemExit(f"only {len(kept)} of the first {len(why)} clips passed: the base, the voice or a recogniser is not "
                             "what it should be. Nothing was written")
        other, cut = kept[:s["wrong_sentence"]], kept[:s["cut_clips"]]
        for x in cut:
            self.cut_middle(x["id"])
        self.read([f"cut/{x['id']}" for x in cut])
        yue = self.lines[:s["cantonese_clips"]]
        self.render("cantonese", yue)
        self.read([f"cantonese/{x['id']}" for x in yue], ("sensevoice",))
        heard = {r: self.readings(r) for r in READERS}
        said = lambda k: {r: heard[r][k]["heard"] for r in READERS}  # noqa: E731
        rec = {x["id"]: self.record(f"made/{x['id']}") for x in kept[:max(len(other), len(cut))]}
        wrong = sum(drop_reason(x["text"], rec[x["id"]], said(f"made/{other[(i + 1) % len(other)]['id']}"), s) is not None
                    for i, x in enumerate(other))
        cuts = sum(drop_reason(x["text"], rec[x["id"]], said(f"cut/{x['id']}"), s, 1 - s["cut_share"]) is not None for x in cut)
        cantonese = sum(heard["sensevoice"][f"cantonese/{x['id']}"]["cantonese"] >= 0.5 for x in yue)
        got = {"wrong_sentence": [wrong, len(other)], "middle_cut_out": [cuts, len(cut)], "cantonese": [cantonese, len(yue)]}
        need = {"wrong_sentence": s["wrong_sentence"], "middle_cut_out": s["cut_caught"], "cantonese": s["cantonese_caught"]}
        if short := [f"{k}: {got[k][0]} caught, {need[k]} needed" for k in got if got[k][0] < need[k]]:
            raise SystemExit("the check on the clips lets planted faults through (" + "; ".join(short) + "). Nothing was written")
        return got

    def cut_middle(self, line_id: str) -> None:
        import numpy as np
        import soundfile as sf

        from audio_uri import write_flac
        y, sr = sf.read(str(self.flac(f"made/{line_id}")), dtype="float32")
        a, b = (int(len(y) * (0.5 + x * self.s["cut_share"] / 2)) for x in (-1, 1))
        write_flac(self.flac(f"cut/{line_id}"), np.concatenate([y[:a], y[b:]]), sr)

    def more(self, why: list[str | None]) -> int:
        """How many further lines to render for the clips that are still missing, at the share kept so far."""
        need = self.s["use"] - why.count(None)
        return max(0, math.ceil(1.05 * need * len(why) / max(why.count(None), 1)))

    def go(self, release: dict) -> dict:
        s, n = self.s, min(self.s["first"], len(self.lines))
        self.make(n)
        checks = self.checks(self.judge(n))
        same = None
        if release.get("made"):
            n = release["made"]
            if n > len(self.lines):
                raise SystemExit(f"the release rendered {n} lines and the list has {len(self.lines)}")
            self.make(n)
            got = codes_sha256([self.record(f"made/{x['id']}") for x in self.lines[:n]])
            same = got == release["clips_sha256"]
            print("the clips are the release's, code for code" if same else
                  f"NOTE these clips are not the release's (sha256 {got}, the profile names {release['clips_sha256']}), so the "
                  "rules decide which to keep, and the row will not be the release's")
        why = self.judge(n)
        while not same and (add := self.more(why)) and n < len(self.lines):
            n = min(len(self.lines), n + add)
            self.make(n)
            why = self.judge(n)
            print(f"{why.count(None)} of {n} clips kept", flush=True)
        keep, differ = [w is None for w in why], None
        if same:
            theirs = bits(release["kept"], n)
            differ = {"kept here, not in the release": sum(a and not b for a, b in zip(keep, theirs)),
                      "kept in the release, not here": sum(b and not a for a, b in zip(keep, theirs))}
            keep = theirs
        used = [x for x, k in zip(self.lines, keep) if k][:s["use"]]
        parts = {p: [x for x in used if x["part"] == p] for p in ("train", "dev")}
        if len(used) < s["use_least"] or len(parts["dev"]) < s["dev_least"]:
            raise SystemExit(f"{len(used)} clips to use, {len(parts['dev'])} of them held out; {s['use_least']} and "
                             f"{s['dev_least']} are the least. Nothing was written")
        out = {"rendered": n, "kept_by_the_rules": why.count(None), "dropped": dict(Counter(w for w in why if w)),
               "checks": checks, "same_clips_as_the_release": same, "chosen_by": "the release" if same else "the rules",
               "rules_against_the_release": differ, "clips_sha256": codes_sha256([self.record(f"made/{x['id']}") for x in self.lines[:n]]),
               "used": len(used), "script": dict(Counter(x["script"] for x in used)), "files": {}}
        for part, rows in parts.items():
            clips = [self.record(f"made/{x['id']}") for x in rows]
            text = "".join(json.dumps({"text": x["text"], "language": self.name, "audio_codes": c["codes"]}, ensure_ascii=False)
                           + "\n" for x, c in zip(rows, clips))
            write_whole(self.out / f"{part}.jsonl", text)
            want = release.get(f"{part}_sha256")
            out["files"][part] = {"clips": len(rows), "frames": sum(len(c["codes"]) for c in clips), "sha256": rl.sha(text),
                                  "same_as_the_release": rl.sha(text) == want if want else None}
        write_whole(self.out / "clips.json", json.dumps(out, indent=1) + "\n")
        return out


def main() -> int:
    parts = {"render": part_render, "qwen": part_qwen, "sensevoice": part_sensevoice}
    if len(sys.argv) == 3 and sys.argv[1] in parts:                  # one of the three programs, started by Machine
        parts[sys.argv[1]](json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lines", type=Path, required=True, help="what row_lines.py wrote")
    ap.add_argument("--base", type=Path, required=True, help="GGUF folder: the untouched base with the released voices")
    ap.add_argument("--cantonese", type=Path, required=True, help="GGUF folder: the Cantonese model, for the check on SenseVoice")
    ap.add_argument("--voice", required=True)
    ap.add_argument("--language", default="chinese", help="what the base is asked for")
    ap.add_argument("--name", default="cmn", help="the language the clips are training data for")
    ap.add_argument("--settings", type=json.loads, required=True, help="[language_row.clips] as JSON")
    ap.add_argument("--release", type=json.loads, default={}, help="the release's clips, from the profile's pins, as JSON")
    ap.add_argument("--out", type=Path, required=True, help="a folder outside this repository")
    a = ap.parse_args()
    lines = read_rows(a.lines)
    if not lines:
        raise SystemExit(f"{a.lines} has no lines: run `recipe.py row-lines` first")
    machine = Machine(a.out, a.base, a.cantonese, a.voice, a.language)
    print(json.dumps(Clips(a.out, lines, a.settings, machine, a.name).go(a.release), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

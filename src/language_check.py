#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Does a build still speak each of its languages? The build and the untouched base read the same sentences in the same
voice, and recognisers write down what they hear. src/language_rule.py turns their errors into one word for each language.

    python recipe.py languages                   the whole check, with recipe.toml's paths and numbers
    python src/test_language_check.py            the same code on made-up models: no card, no download, two to five minutes

WHAT IT RUNS, in this order:

  1. KNOWN ANSWERS. Qwen3-ASR and Whisper read the people's recordings. The base reads the first 24 sentences of every
     language, and both read that. Eight of the base's clips lose their middle fifth and are read again. SenseVoice names the
     Chinese in the people's Mandarin and Cantonese recordings. A language where one of these comes out wrong gets no answer,
     and no build is rendered in it.
  2. THE BUILDS. Each file reads the same sentences, in the same voice, from the same starting numbers.
  3. MORE, only in the languages that are still open: 24 more sentences, and a second clip of all 48.
  4. THE WORDS: pass, veto or not shown, for every language that a file lists and every one that the base speaks.

WHAT IS TESTED IS A FILE. The clips of one file lie in a folder named after the file's sha256 and the voice, so clips of an
older build are never read as the new one's. Each clip's record names the file, the voice, the language name that was sent, the
starting number and the limit.

THE NAMES. A model file lists its languages by name, and `chinese` is Mandarin in the base and Cantonese in this recipe's
voice ([languages.meant]). Mandarin is asked for by the build's own name for it. A build that has none is asked by the base's
name, `chinese`: that is what a user of the base would send, and how a lost Mandarin shows.

CANTONESE is not in the base. A build's Cantonese is compared with v0.0.1's ([paths].baseline_gguf). Without that file
Cantonese is not shown here.

A stopped run goes on where it was: give the same command again. Everything is written under --out, outside this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import language_lines as ll  # noqa: E402
import language_rule as rule_  # noqa: E402
import language_text as lt  # noqa: E402
from language_rule import NOT_SHOWN, PASS, PEOPLE, RECOGNISERS, VETO  # noqa: E402
from row_clips import read_rows, sha_file, write_whole  # noqa: E402
from verdicts import BASE, EIGHT, FIRST, baseline_name  # noqa: E402

FRAMES_PER_S = 12.5                 # of the sound codec
WHISPER = "openai/whisper-large-v3"
SILENT = "No speech codes generated"        # what the renderer says when the model ends a clip before its first sound
CHINESE = ("mandarin", "cantonese")


def sha_big(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def seed_of(line: str, take: int, word: str) -> int:
    """One starting number for a sentence and a take, the same for every model."""
    return int(ll.sha(f"{word}|{line}|{take}")[:8], 16) % 2**31


def finite(x):
    """JSON has no infinity: a bound that nothing limits becomes null."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


# --------------------------------------------------------------------------------------- from words to errors to a table
def score(lines: list[dict], clips: list[dict], heard: dict[str, dict[str, str]], cantonese: dict[str, float], limits: dict[str, float],
          rule: dict) -> tuple[rule_.Scores, dict, dict]:
    """The table that the rule reads, what came of the cut clips ({whose: {language: rows}}), and the error of the people's
    recordings when each is held against the next sentence.

    clips      {"key", "who", "line", "take", "raw_s", "speech_s", "sound"}, or for a cut clip {"key", "who", "line", "whole": key}
    heard      {recogniser: {key: what it wrote}}; a person's recording has the key people/ID
    cantonese  {key: how sure SenseVoice is that it heard Cantonese}
    limits     {language: seconds that a clip could have}

    A clip that one of the recognisers has not read is left out, so the rule finds it missing."""
    by, out, cut, neighbour = {x["id"]: x for x in lines}, [], {}, {}
    read = lambda key: all(key in heard[r] for r in RECOGNISERS)  # noqa: E731
    errors = lambda x, key: {r: lt.error(x["text"], heard[r][key], x["language"]) for r in RECOGNISERS}  # noqa: E731
    kana = lambda x, key: {r: k for r in RECOGNISERS if (k := lt.kana_alone(x["text"], heard[r][key], x["language"])) is not None}  # noqa: E731
    for x in lines:
        if read(key := f"{PEOPLE}/{x['id']}"):
            out.append({"who": PEOPLE, "line": x["id"], "take": 0, "failed": None, "error": errors(x, key), "kana_alone": kana(x, key),
                        "cantonese": cantonese.get(key)})
    for c in clips:
        x = by.get(c["line"])
        if x is None or not read(c["key"]):
            continue
        if "whole" in c:
            if read(c["whole"]):
                cut.setdefault(c["who"], {}).setdefault(x["language"], []).append({"line": x["id"], "whole": errors(x, c["whole"]), "cut": errors(x, c["key"])})
            continue
        out.append({"who": c["who"], "line": x["id"], "take": c["take"], "error": errors(x, c["key"]), "kana_alone": kana(x, c["key"]),
                    "failed": rule_.failure(c, x["person_speech_s"], limits[x["language"]], 1 / FRAMES_PER_S, rule),
                    "cantonese": cantonese.get(c["key"]), "sound": c["sound"]})
    for language in {x["language"] for x in lines}:
        mine = [x for x in lines if x["language"] == language and x["look"] == 1]
        if len(mine) > 1 and all(read(f"{PEOPLE}/{x['id']}") for x in mine):
            wrong = [errors(mine[(i + 1) % len(mine)], f"{PEOPLE}/{x['id']}") for i, x in enumerate(mine)]
            neighbour[language] = {r: sum(e[r] for e in wrong) / len(wrong) for r in RECOGNISERS}
    return rule_.Scores(lines, out, rule), cut, neighbour


# --------------------------------------------------------------------------------------------------- what a file is asked
def asked(names: dict[str, int], meant: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """({language: the name to send}, {what cannot be tested: why}) for a build. `names` is its own list, name to row.

    Names on one row are one language. A language of the base that the file has no name for is asked by the base's name when the
    file lists that name for something else, and is otherwise not shown."""
    listed = names or {n: -1 - i for i, n in enumerate(lt.BASE_NAMES.values())}         # an older file has no list: it takes the base's names
    rows: dict[int, list[str]] = {}
    for n, row in listed.items():
        rows.setdefault(row, []).append(n)
    ask, left = {}, {}
    for row, same in rows.items():
        means = {lt.which(n, meant) for n in same} - {None}
        if not means:
            left[" or ".join(same)] = "the file lists this name, and [languages.meant] does not say which language it is"
        elif len(means) > 1:
            left[" or ".join(same)] = f"the names of row {row} stand for {' and '.join(sorted(means))}: [languages.meant] has to settle it"
        elif (language := means.pop()) in ask:
            left[" or ".join(same)] = f"a second row for {language}; only {ask[language]!r} was tested"
        else:
            ask[language] = next((n for n in same if lt.which(n, meant) == language and n not in lt.BASE_NAMES.values()), same[0])
    for language, name in lt.BASE_NAMES.items():
        if language not in ask and language not in left:
            if name in listed:
                ask[language] = name                    # listed, but for another language: what a user of the base would send
            else:
                left[language] = "the base speaks it, and the file does not list it"
    return ask, left


# ------------------------------------------------------------------------------------------------------ the programs
class Machine:
    """What needs the models. Each part runs in a process of its own, so that the card is free again after it. The tests put a
    stand-in here."""
    program, floor = Path(__file__).resolve(), "[languages].min_free_mib"

    def __init__(self, out: Path, device: str = "cuda:0", min_free_mib: int = 0):
        self.out, self.device, self.min_free_mib = out, device, min_free_mib

    def folder(self, talker: Path, sha: str) -> Path:
        """The renderer takes a folder and the one model file in it, so each file gets a folder with a link to it."""
        d = self.out / "models" / sha[:12]
        link = d / f"qwen-talker-{sha[:12]}.gguf"
        if not link.exists():
            d.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)                # a link to a file that is gone
            link.symlink_to(Path(talker).resolve())
        return d

    def lists(self, talker: Path, sha: str) -> tuple[dict[str, int], list[str]]:
        """The languages and the voices that a model file lists."""
        import gguf_backend as gb
        key = "qwen3-tts.codec.speaker_names"
        return gb.model_languages(self.folder(talker, sha)), gb._gguf_values(Path(talker), {key}).get(key, [])

    def _child(self, part: str, job: dict, hidden: bool = False) -> None:
        f = self.out / "jobs" / f"{part}.json"
        write_whole(f, json.dumps(job, ensure_ascii=False))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if hidden else None
        if not hidden:                                  # only a part that uses the card asks for it: scoring again needs none
            from card_memory import check_floor
            check_floor(self.min_free_mib, self.floor)
        if rc := subprocess.run([sys.executable, str(self.program), part, str(f)], env=env).returncode:
            raise SystemExit(f"{part} stopped with exit {rc}; the same command goes on from here")

    def render(self, model: dict, jobs: list[dict]) -> None:
        self._child("render", {"folder": str(self.folder(model["talker"], model["sha256"])), "voice": model["voice"], "clips": jobs})

    def qwen(self, jobs: list[dict], to: Path) -> None:
        self._child("qwen", {"clips": jobs, "to": str(to), "device": self.device})

    def whisper(self, jobs: list[dict], to: Path) -> None:
        self._child("whisper", {"clips": jobs, "to": str(to), "device": self.device})

    def sensevoice(self, jobs: list[dict], to: Path) -> None:
        self._child("sensevoice", {"clips": jobs, "to": str(to)}, hidden=True)


def part_render(job: dict) -> None:
    """The clips of one file. The renderer takes the language and the limit when it starts, so it starts anew for each language."""
    import re

    import gguf_backend as gb
    import numpy as np
    from audio_trim import trim_edges
    from audio_uri import write_flac
    gb.require()
    folder = Path(job["folder"])
    talker, = folder.glob("qwen-talker-*.gguf")
    made_by, rows = sha_big(talker), gb.model_languages(folder)
    model, t0, last = gb.GGUFModel(folder, "languages", max_edge_s=None), time.time(), None
    try:
        for n, c in enumerate(job["clips"], 1):
            start = ["--speaker", job["voice"], "--max-tokens", str(c["limit"]), "-l", gb.language_code(c["name"], folder)]
            try:
                (sound,), rate = model._render_serve([c["text"]], start, c["seed"])
            except RuntimeError as e:
                if SILENT not in str(e):
                    raise
                # The starting number is fixed, so a run that stopped here would stop here again. It is a failed clip.
                print(f"  {Path(c['to']).stem}: the model said nothing, which counts as a failed clip", flush=True)
                model.close()
                (sound,), rate = [[]], 24000
            sound = np.asarray(sound, dtype=np.float32)
            y, cut = trim_edges(sound, rate, max_edge_s=ll.EDGE_S)
            flac = Path(c["to"])
            flac.with_suffix(".json").unlink(missing_ok=True)       # never an old record beside a new clip
            write_flac(flac, y if len(y) else np.zeros(rate // 2, dtype=np.float32), rate)
            write_whole(flac.with_suffix(".json"), json.dumps({
                "line": c["line"], "take": c["take"], "language": c["language"], "name": c["name"], "text": ll.sha(c["text"]), "seed": c["seed"],
                "limit": c["limit"], "voice": job["voice"], "made_by": made_by, "raw_s": cut["raw_s"], "speech_s": cut["trimmed_s"],
                "sound": sha_file(flac)}) + "\n")
            if c["name"] != last and model._log is not None:
                said = re.findall(r"^\s*Language: .* \(row (-?\d+)\)", Path(model._log.name).read_text(errors="replace"), re.M)
                if said and c["name"] in rows and int(said[-1]) != rows[c["name"]]:
                    raise SystemExit(f"the renderer used row {said[-1]} for {c['name']!r}; the file has it on {rows[c['name']]}")
                last = c["name"]
            if n % 50 == 0 or n == len(job["clips"]):
                print(f"  rendered {n} of {len(job['clips'])} in {time.time() - t0:.0f} s", flush=True)
    finally:
        model.close()


def _read_all(job: dict, read) -> None:
    """Eight clips of one language at a time. A row holds the words as they came: folding is done later."""
    clips = sorted(job["clips"], key=lambda c: c["language"])
    with open(job["to"], "a", encoding="utf-8") as fh:
        i = 0
        while i < len(clips):
            group = [c for c in clips[i:i + 8] if c["language"] == clips[i]["language"]]
            sound = [sha_file(c["path"]) for c in group]            # before it is read: which sound the words are of
            for c, s, words in zip(group, sound, read([c["path"] for c in group], lt.LANGUAGES[group[0]["language"]]), strict=True):
                fh.write(json.dumps({"key": c["key"], "sound": s, "heard": words}, ensure_ascii=False) + "\n")
            fh.flush()
            i += len(group)


def part_qwen(job: dict) -> None:
    import steps
    asr = steps._asr(job["device"])
    _read_all(job, lambda paths, language: [r.text for r in asr.transcribe(paths, language=language.asr)])


def part_whisper(job: dict) -> None:
    import librosa
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    import steps
    at, card = steps._snapshot(WHISPER), job["device"].startswith("cuda")
    kind = torch.float16 if card else torch.float32
    processor = WhisperProcessor.from_pretrained(at)
    model = WhisperForConditionalGeneration.from_pretrained(at, torch_dtype=kind).to(job["device"]).eval()

    def sound(path):
        y, rate = sf.read(path, dtype="float32")
        return librosa.resample(y, orig_sr=rate, target_sr=16000) if rate != 16000 else y

    def read(paths, language):
        x = processor([sound(p) for p in paths], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = model.generate(x.input_features.to(job["device"], kind), attention_mask=x.attention_mask.to(job["device"]), language=language.whisper,
                                 task="transcribe", num_beams=1, do_sample=False, max_new_tokens=300)
        return processor.batch_decode(ids, skip_special_tokens=True)
    _read_all(job, read)


def part_sensevoice(job: dict) -> None:
    import row_clips
    row_clips.part_sensevoice(job)


# ----------------------------------------------------------------------------------------------------------- the run
class Check:
    """tests: [{"file": a name for it, "talker": path, "voice", "made_from": path of its 8-bit file or None}]. base:
    {voice: the untouched base with that voice, a model file}. first_release: {"talker", "voice"} or None. `settings` is [languages]
    of recipe.toml."""

    def __init__(self, out: Path, tests: list[dict], base: dict[str, str], first_release: dict | None, settings: dict, machine=None):
        self.out, self.s, self.rule = ll.outside(out), settings, settings["rule"]
        rule_.check_rule(self.rule)                             # before anything is loaded: the rule passes its own trial, or nothing runs
        self.lines, self.about = ll.load(self.out)
        self.by = {x["id"]: x for x in self.lines}
        self.machine = machine or Machine(self.out, min_free_mib=settings["min_free_mib"])
        self.models: dict[str, dict] = {}
        self.tests = []
        for t in tests:
            who = self.model(t["talker"], t["voice"], t["file"])
            ask, left = asked(self.models[who]["names"], settings["meant"])
            eight = self.model(t["made_from"], t["voice"], f"the 8-bit file of {t['file']}") if t.get("made_from") else None
            if t["voice"] not in base:
                raise SystemExit(f"no untouched base with the voice {t['voice']!r} was given")
            self.tests.append({**t, "who": who, "ask": ask, "left": left, "eight": eight, "base": self.model(base[t["voice"]], t["voice"], BASE)})
            # One file can stand in two places, so what it is asked for is added up.
            self.models[who]["ask"].update(ask)
            self.models[self.tests[-1]["base"]]["ask"].update(lt.BASE_NAMES)
            if eight:
                self.models[eight]["ask"].update(asked(self.models[eight]["names"], settings["meant"])[0])
        self.first = self.model(first_release["talker"], first_release["voice"], FIRST) if first_release else None
        self.first_name = baseline_name(self.models[self.first]["sha256"]) if self.first else None
        if self.first:
            self.models[self.first]["ask"].setdefault("cantonese", "chinese")
        limits = {}
        for x in self.lines:
            limits[x["language"]] = max(limits.get(x["language"], 0.0), x["person_s"])
        self.limits = {k: self.rule["limit_times"] * v for k, v in limits.items()}
        self._sound: dict[tuple, str | None] = {}

    # files and clips ---------------------------------------------------------------------------------------------
    def model(self, talker: str | Path, voice: str, what: str) -> str:
        if not (p := Path(talker).expanduser()).is_file():
            raise SystemExit(f"{what}: there is no model file at {p}")
        for who, m in self.models.items():
            if m["talker"] == p and m["voice"] == voice:
                return who
        sha = next((m["sha256"] for m in self.models.values() if m["talker"] == p), None) or sha_big(p)
        names, voices = self.machine.lists(p, sha)
        if voices and voice.lower() not in [v.lower() for v in voices]:
            raise SystemExit(f"{what} ({p.name}) has no voice {voice!r}; it lists {', '.join(voices)}")
        who = f"{sha[:12]}-{voice}"
        self.models.setdefault(who, {"talker": p, "sha256": sha, "voice": voice, "names": names, "what": what, "ask": {}})
        return who

    def limit(self, language: str) -> int:
        """The most frames a clip may have: 3 times the longest recording of a person. The renderer takes it when it starts."""
        return math.ceil(self.limits[language] * FRAMES_PER_S)

    def path(self, key: str) -> Path:
        """The sound of people/ID, cut/WHO/ID or WHO/ID-TAKE."""
        p = self.out / (key if key.partition("/")[0] in (PEOPLE, "cut") else f"clips/{key}")
        return p.with_name(p.name + ".flac")

    def sound(self, key: str) -> str | None:
        p = self.path(key)
        try:
            at = p.stat()
        except OSError:
            return None
        stamp = (key, at.st_mtime_ns, at.st_size)
        if stamp not in self._sound:
            self._sound[stamp] = sha_file(p)
        return self._sound[stamp]

    def clip(self, who: str, line: str, take: int) -> dict | None:
        """What is written of a clip, or None when it is not whole, is another sound, or was asked for otherwise."""
        key, x, m = f"{who}/{line}-{take}", self.by[line], self.models[who]
        try:
            r = json.loads(self.path(key).with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        want = {"line": line, "take": take, "name": m["ask"].get(x["language"]), "seed": seed_of(line, take, self.s["seed_word"]), "text": ll.sha(x["text"]),
                "limit": self.limit(x["language"]), "voice": m["voice"], "made_by": m["sha256"], "sound": self.sound(key)}
        return {**r, "key": key, "who": who} if all(r.get(k) == v for k, v in want.items()) else None

    def wanted(self, languages, look: int) -> list[tuple[str, int]]:
        return [(x["id"], t) for x in self.lines if x["language"] in languages and x["look"] <= look for t in range(self.rule["takes"][look - 1])]

    def render(self, who: str, languages, look: int) -> None:
        m, wanted = self.models[who], self.wanted([x for x in languages if x in self.models[who]["ask"]], look)
        if todo := [(i, t) for i, t in wanted if self.clip(who, i, t) is None]:
            print(f"{m['what']}, {m['voice']}: {len(todo)} clips to render", flush=True)
            self.machine.render(m, [{"line": i, "take": t, "language": (x := self.by[i])["language"], "name": m["ask"][x["language"]], "text": x["text"],
                                     "seed": seed_of(i, t, self.s["seed_word"]), "limit": self.limit(x["language"]),
                                     "to": str(self.path(f"{who}/{i}-{t}"))} for i, t in todo])
        if left := sum(self.clip(who, i, t) is None for i, t in wanted):
            raise SystemExit(f"{left} of {len(wanted)} clips of {m['what']} were not rendered")

    def readings(self, reader: str) -> dict[str, dict]:
        """Only of the sound that is there now: a clip that was made again is read again."""
        return {r["key"]: r for r in read_rows(self.out / f"{reader}.jsonl") if self.sound(r["key"]) == r["sound"]}

    def read(self, keys: list[tuple[str, str]], readers=RECOGNISERS) -> None:
        """(key, language) of clips, for these recognisers."""
        for reader in readers:
            have, to = self.readings(reader), self.out / f"{reader}.jsonl"
            if todo := [{"key": k, "path": str(self.path(k)), "language": x} for k, x in keys if k not in have]:
                print(f"{reader}: {len(todo)} clips to read", flush=True)
                if to.is_file():                                # end a line that a stop cut short
                    write_whole(to, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in read_rows(to)))
                getattr(self.machine, reader)(todo, to)
            if left := {k for k, _ in keys} - self.readings(reader).keys():
                raise SystemExit(f"{reader} did not read {len(left)} of {len(keys)} clips")

    def hear(self, who: str, languages, look: int) -> None:
        """Both recognisers on a model's clips, and SenseVoice on its Chinese ones."""
        keys = [(f"{who}/{i}-{t}", self.by[i]["language"]) for i, t in self.wanted([x for x in languages if x in self.models[who]["ask"]], look)]
        self.read(keys)
        self.read([k for k in keys if k[1] in CHINESE], ("sensevoice",))

    # what came of it ---------------------------------------------------------------------------------------------
    def table(self) -> rule_.Scores:
        clips = []
        for who in self.models:
            for p in sorted((self.out / "clips" / who).glob("*.json")):
                line, _, take = p.stem.rpartition("-")
                if line in self.by and take.isdigit() and (c := self.clip(who, line, int(take))):
                    clips.append(c)
            for p in sorted((self.out / "cut" / who).glob("*.json")):
                clips.append({**json.loads(p.read_text(encoding="utf-8")), "who": who, "key": f"cut/{who}/{p.stem}"})
        heard = {r: {k: x["heard"] for k, x in self.readings(r).items()} for r in RECOGNISERS}
        cantonese = {k: x["cantonese"] for k, x in self.readings("sensevoice").items()}
        t, self.cut_rows, self.neighbour = score(self.lines, clips, heard, cantonese, self.limits, self.rule)
        return t

    def controls(self, t: rule_.Scores, base: str) -> dict:
        """The clips with a known answer, for the tests in this base's voice."""
        cut = {}
        for x in lt.LANGUAGES:
            if who := self.first if x == "cantonese" else base:
                try:
                    now = rule_.whole(t, x, who)[:self.rule["cut_clips"]]
                except rule_.Missing:
                    continue
                cut[x] = [r for r in self.cut_rows.get(who, {}).get(x, []) if r["line"] in now]
        return {"neighbour": self.neighbour, "cut": cut, "reader": {"base": base, "first": self.first}}

    def reference(self, language: str, test: dict) -> tuple[str, str] | None:
        """What a build is compared with in a language: (its name in words, its clips)."""
        if language == "cantonese":
            return (self.first_name, self.first) if self.first else None
        return BASE, test["base"]

    def others(self, language: str, test: dict) -> dict[str, str]:
        ref = self.reference(language, test)
        eight = {EIGHT: test["eight"]} if test["eight"] and language in self.models[test["eight"]]["ask"] else {}
        return {**eight, **({ref[0]: ref[1]} if ref else {})}

    def no_answer(self, language: str, test: dict) -> str | None:
        """Why a language cannot be asked at all, before anything is rendered."""
        have = self.about["languages"].get(language, {})
        if not have.get("looks"):
            return f"there are no sentences for it: {have.get('why', 'the list has none')}"
        if language == "cantonese" and not self.first:
            return "the base does not speak it, and there is no v0.0.1 to compare with: set BASELINE_GGUF"
        if test["eight"] and language not in self.models[test["eight"]]["ask"]:
            return "its 8-bit file does not list it"
        for name, who in self.others(language, test).items():
            if self.models[who]["sha256"] == self.models[test["who"]]["sha256"]:
                return f"{name}, which it is compared with, is this very file"
        return None

    def trial(self, t: rule_.Scores, test: dict, languages) -> dict[str, dict]:
        """The clips with a known answer, by language: what came out wrong, or None."""
        out = {}
        for x in languages:
            name, who = self.reference(x, test)
            try:
                wrong, numbers = rule_.known(t, x, who, 1, self.controls(t, test["base"]), name)
            except rule_.Missing as e:
                wrong, numbers = f"not measured: {e}", {}
            out[x] = {"wrong": wrong, **numbers}
        return out

    # the run -----------------------------------------------------------------------------------------------------
    def go(self) -> dict:
        t0, stages = time.time(), {}

        def done(name):
            stages[name] = round(time.time() - t0 - sum(stages.values()), 1)
        todo = {i: [x for x in t["ask"] if self.no_answer(x, t) is None] for i, t in enumerate(self.tests)}
        refs: dict[str, list[str]] = {}                         # the models that are compared with, and in which languages
        for i, langs in todo.items():
            for x in langs:
                name, who = self.reference(x, self.tests[i])
                refs.setdefault(who, [])
                refs[who] += [x] * (x not in refs[who])
            # Both kinds of Chinese are needed for either: they show that SenseVoice can tell them apart.
            for who, x in ((self.tests[i]["base"], "mandarin"), (self.first, "cantonese")):
                if who and set(CHINESE) & set(langs) and x not in refs.setdefault(who, []):
                    refs[who].append(x)
        every = [x for x in lt.LANGUAGES if any(x in ls for ls in refs.values())]
        print(f"STAGE known answers: {', '.join(every)}", flush=True)
        chinese = [x for x in CHINESE if set(CHINESE) & set(every)]
        self.read([(f"{PEOPLE}/{x['id']}", x["language"]) for x in self.lines if x["language"] in {*every, *chinese}])
        self.read([(f"{PEOPLE}/{x['id']}", x["language"]) for x in self.lines if x["language"] in chinese and x["look"] == 1], ("sensevoice",))
        t = self.table()
        fine = [x for x in every if t.looks(x) and all((v := t.mean(PEOPLE, x, t.looks(x), [0], r)) is not None and v <= self.rule["people_most"] for r in RECOGNISERS)]
        for who, langs in refs.items():
            self.render(who, [x for x in langs if x in fine], 1)
        for who, langs in refs.items():
            self.hear(who, [x for x in langs if x in fine], 1)
        t, cut = self.table(), []
        for who, langs in refs.items():
            for x in langs:
                if x in fine:
                    cut += [(self.cut(who, i), x) for i in rule_.whole(t, x, who)[:self.rule["cut_clips"]]]
        self.read(cut)
        t, trial, said = self.table(), {}, set()
        for i, langs in todo.items():
            trial[i] = self.trial(t, self.tests[i], langs)
            for x, r in trial[i].items():
                line = f"  {x:11s} " + (f"NO ANSWER: {r['wrong']}" if r["wrong"] else "every known answer came out right")
                print("" if line in said else line + "\n", end="", flush=True)
                said.add(line)
        done("known answers")

        alive = {i: [x for x in langs if trial[i][x]["wrong"] is None] for i, langs in todo.items()}
        print("STAGE the builds, first look", flush=True)
        for i, test in enumerate(self.tests):
            for who in filter(None, (test["eight"], test["who"])):
                self.render(who, alive[i], 1)
        for i, test in enumerate(self.tests):
            for who in filter(None, (test["eight"], test["who"])):
                self.hear(who, alive[i], 1)
        done("first look")

        t = self.table()
        more: dict[str, list[str]] = {}
        for i, test in enumerate(self.tests):
            if (count := self.count(t, test)) and count["over"] and not count["not_measured"]:
                continue                                        # a veto in every language already
            for x in alive[i]:
                if rule_.second_look(t, x, test["who"], self.others(x, test), self.controls(t, test["base"])):
                    for who in (test["who"], *self.others(x, test).values()):
                        more.setdefault(who, [])
                        more[who] += [x] * (x not in more[who])
        if more:
            print("STAGE second look: " + "; ".join(f"{self.models[w]['what']} {', '.join(ls)}" for w, ls in more.items()), flush=True)
            for who, langs in more.items():
                self.render(who, langs, 2)
            for who, langs in more.items():
                self.hear(who, langs, 2)
            done("second look")
        return self.result(stages)

    def cut(self, who: str, line: str) -> str:
        """The planted fault: a clip with its middle fifth missing. The key of the cut clip."""
        import numpy as np
        import soundfile as sf

        from audio_uri import write_flac
        whole, key = f"{who}/{line}-0", f"cut/{who}/{line}"
        rec, of = self.path(key).with_suffix(".json"), self.sound(whole)
        try:
            there = json.loads(rec.read_text(encoding="utf-8")).get("of") == of and self.sound(key) is not None
        except (OSError, ValueError):
            there = False
        if not there:
            y, rate = sf.read(str(self.path(whole)), dtype="float32")
            a, b = (int(len(y) * (0.5 + x * self.rule["cut_share"] / 2)) for x in (-1, 1))
            write_flac(self.path(key), np.concatenate([y[:a], y[b:]]), rate)
            write_whole(rec, json.dumps({"line": line, "whole": whole, "of": of}) + "\n")
        return key

    def count(self, t: rule_.Scores, test: dict) -> dict | None:
        if not test["eight"]:
            return None
        # The limit was set over the ten languages of the base, so Cantonese is not in it.
        return rule_.failed_in_all(t, [x for x in test["ask"] if x != "cantonese" and self.no_answer(x, test) is None], test["who"], test["eight"], test["base"])

    def result(self, stages: dict | None = None) -> dict:
        t, out = self.table(), []
        for test in self.tests:
            answers, controls = {}, self.controls(t, test["base"])
            for x in test["ask"]:
                if why := self.no_answer(x, test):
                    answers[x] = {"word": NOT_SHOWN, "why": why}
                    continue
                answers[x] = rule_.one_language(t, x, test["who"], self.others(x, test), controls)
                name = test["ask"][x]
                if x == "mandarin" and lt.which(name, self.s["meant"]) != x:
                    answers[x]["why"] += f". The file has no name of its own for Mandarin, so it was asked for {name!r}, as the base is"
            count = self.count(t, test)
            answers = rule_.for_the_file(answers, count, self.rule["more_failed_in_all"])
            for x, a in answers.items():
                a["name"] = test["ask"][x]
            answers.update({x: {"word": NOT_SHOWN, "why": why} for x, why in test["left"].items()})
            order = [*lt.LANGUAGES]
            answers = dict(sorted(answers.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))
            against = {EIGHT: test["eight"], BASE: test["base"], self.first_name: self.first if "cantonese" in answers else None}
            out.append({"file": test["file"], "name": Path(test["talker"]).name, "sha256": self.models[test["who"]]["sha256"], "voice": test["voice"], "languages": answers,
                        **({"failed_clips_in_all": count} if count else {}),
                        "against": [{"what": k, "name": self.models[w]["talker"].name, "sha256": self.models[w]["sha256"], "voice": self.models[w]["voice"]}
                                    for k, w in against.items() if w]})
        res = finite({"tests": out, "sentences": {"what": self.about["source"]["what"], "sha256": self.about["sha256"]}, "seconds": stages or {},
                      "limits_s": self.limits})
        write_whole(self.out / "result.json", json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        return res


def say(res: dict) -> str:
    """The words, as a table."""
    out = []
    for t in res["tests"]:
        words = Counter(a["word"] for a in t["languages"].values())
        out.append(f"{t['file']} ({t['name']}), voice {t['voice']}: " + ", ".join(f"{n} {w}" for w in (PASS, VETO, NOT_SHOWN) if (n := words[w])))
        for x, a in t["languages"].items():
            out.append(f"  {x:11s} {a['word']:10s} {a['why']}")
    return "\n".join(out)


def main() -> int:
    parts = {"render": part_render, "qwen": part_qwen, "whisper": part_whisper, "sensevoice": part_sensevoice}
    if len(sys.argv) == 3 and sys.argv[1] in parts:                 # one of the four programs, started by Machine
        parts[sys.argv[1]](json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tests", type=json.loads, required=True, help='[{"file": name, "talker": path, "voice": ..., "made_from": path or null}]')
    ap.add_argument("--base", type=json.loads, required=True, help='{voice: the untouched base with that voice, a model file}')
    ap.add_argument("--first-release", type=json.loads, default=None, help='{"talker": v0.0.1, "voice": ...}: what Cantonese is compared with')
    ap.add_argument("--settings", type=json.loads, required=True, help="[languages] of recipe.toml, as JSON")
    ap.add_argument("--out", type=Path, required=True, help="where src/language_lines.py wrote the sentences")
    a = ap.parse_args()
    res = Check(a.out, a.tests, a.base, a.first_release, a.settings).go()
    print(say(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Does a model file lose the last words of long Cantonese pieces more often than the file it is compared with?

    python recipe.py endings                     the whole test, with recipe.toml's paths and numbers
    python src/test_endings.py                   the same code on made-up models: no card, no download, seconds

WHY A TEST OF ITS OWN. A model can stop a sentence two or five characters early. The clip then sounds whole, and its length and
its share of wrong characters stay near normal. Averages do not see it, so this test counts the clips.

A LOST ENDING. Two recognisers, Qwen3-ASR and SenseVoice, write down each clip. The ending is lost when BOTH lack at least
[endings.rule].lost characters at the end of the text. One recogniser alone also leaves words out that were spoken.

THE PIECES come from your long prose ([paths].eval_prose), cut in two ways: at the ceiling ([eval].chunk_hi), and at every
sentence end as well. Both files read the same pieces from the same starting numbers.

THE UNIT IS A PASSAGE: the shortest stretch of a story that both cuts close at the same two places. One piece that loses its
ending at every reading is one finding, not eight. The test asks in how many passages the file lost more endings than the other
one, and in how many fewer (an exact one-sided sign test).

WHAT IT RUNS, in this order, and it stops at the first veto:

  look 1        three readings of both cuts by both files
  known answers 24 clips of the file that is compared with, whole and with 5 and 9 characters cut off the end. If the cuts are not
                found, or a whole clip is named, nothing is shown
  stop          far more failed clips in the first reading end the test
  look 2        the long pieces again, from eight new starting numbers. Long pieces are where endings get lost

THREE PARTS, each pass, veto or not shown:

  lost endings    as above
  failed clips    ran on to the limit, far too long or short for its text, or silent
  misread text    the recognisers' share of wrong characters, over the whole clip

A 4-BIT FILE is compared with the 8-bit file it was made from. AN 8-BIT FILE is compared with v0.0.1 ([paths].baseline_gguf).
Without v0.0.1 nothing is shown for the 8-bit file, and a pass of the 4-bit file only says that it loses no more than the 8-bit one.

A stopped run goes on where it was: give the same command again. Everything is written under --out, outside this repository.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import language_text as lt  # noqa: E402
from language_check import Machine as Programs, finite, sha_big  # noqa: E402
from language_lines import outside  # noqa: E402
from language_rule import NOT_SHOWN, PASS, VETO, interval  # noqa: E402
from row_clips import read_rows, write_whole  # noqa: E402
from verdicts import EIGHT, FIRST, baseline_name  # noqa: E402

RECOGNISERS = ("qwen", "sensevoice")
LOST, FAILED, MISREAD = PARTS = ("lost endings", "failed clips", "misread text")
FRAMES_PER_S = 12.5                 # of the sound codec
# A reading: the cut, and the word that gives it its own starting numbers.
LOOK_1 = tuple((cut, salt) for salt in ("", "d2", "d3") for cut in ("split", "whole"))
LOOK_2 = tuple(("long", f"n{n}") for n in range(1, 9))


# ------------------------------------------------------------------------------------------- the pieces and their passages
def sentences(paragraph: str) -> list[str]:
    """A paragraph closed at every sentence end. A closing quote stays with its sentence."""
    return [s for s in re.findall(r"[^。！？]*[。！？]+[」』”’）)]*|[^。！？]+$", paragraph) if s.strip()]


def pieces(texts: dict[str, list[str]], hi: int) -> dict[str, dict[str, list[dict]]]:
    """{cut: {story: pieces as render_story.py cuts them}}. `long` holds the long pieces as a story of their own: long_only fills it."""
    import render_story as rs
    return {"whole": {s: rs.plan(paras, hi) for s, paras in texts.items()},
            "split": {s: rs.plan([x for p in paras for x in sentences(p)], hi) for s, paras in texts.items()}}


def long_only(cuts: dict, chars: int, hi: int) -> dict[str, list[dict]]:
    import render_story as rs
    return {"long": rs.plan([p["text"] for ps in cuts["whole"].values() for p in ps if rs.cjk_len(p["text"]) >= chars], hi)}


def passages(cuts: dict, chars: int) -> dict[str, dict[tuple[str, int], str]]:
    """{cut: {(story, piece): its passage}}."""
    import render_story as rs
    ends = {}
    for cut in ("whole", "split"):
        for story, ps in cuts[cut].items():
            at = 0
            for i, p in enumerate(ps):
                at += len(p["text"])
                ends.setdefault((cut, story), []).append(at)
    out: dict = {"whole": {}, "split": {}, "long": {}}
    for story, ps in cuts["whole"].items():
        if "".join(p["text"] for p in ps) != "".join(p["text"] for p in cuts["split"][story]):
            raise SystemExit(f"{story}: the two cuts do not hold the same text")
        both = sorted(set(ends["whole", story]) & set(ends["split", story]))
        for cut in ("whole", "split"):
            for i, end in enumerate(ends[cut, story]):
                out[cut][story, i] = f"{story}/{bisect_left(both, end):02d}"
    n = 0
    for story, ps in cuts["whole"].items():
        for i, p in enumerate(ps):
            if rs.cjk_len(p["text"]) >= chars:
                out["long"]["long", n] = out["whole"][story, i]
                n += 1
    return out


def material(folder: Path) -> dict:
    """What is read, as a hash: every .txt of the folder. Never the text itself."""
    files = sorted(Path(folder).glob("*.txt"))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return {"what": f"{len(files)} long texts", "sha256": h.hexdigest()}


# ------------------------------------------------------------------------------------------------------------- the rule
def missing_at_end(want: list[str], got: list[str]) -> int:
    """How many units at the end of `want` were not heard: the most that can be left off without changing the distance otherwise."""
    if want and got and want[-1] == got[-1]:
        return 0
    d, k = lt.distance(want, got), 0
    while k < len(want) and lt.distance(want[:len(want) - k - 1], got) + k + 1 == d:
        k += 1
    return k


def lost(text: str, heard: dict[str, str]) -> int:
    """How many characters at the end BOTH recognisers lack: the smaller of the two counts."""
    want = lt.units(text, "cantonese")
    return min(missing_at_end(want, lt.units(heard[r], "cantonese")) for r in RECOGNISERS)


@functools.lru_cache(maxsize=None)
def sign_p(more: int, fewer: int) -> float:
    """The exact chance of at least `more` of `more + fewer` passages being worse, if each were as likely to be better."""
    n = more + fewer
    return sum(math.comb(n, k) for k in range(more, n + 1)) / 2 ** n


def by_passage(rows: list[dict]) -> dict[str, dict]:
    """rows: {"passage", "other": side, "build": side}, one for each piece and reading. side: {"lost", "failed", "error": {recogniser:
    share}}. Out: {passage: {"pairs", "lost": [other, build], "failed": [other, build], "error": {recogniser: build minus other}}}."""
    by, out = defaultdict(list), {}
    for r in rows:
        by[r["passage"]].append(r)
    for p, some in by.items():
        out[p] = {"pairs": len(some), **{k: [sum(r[a][k] for r in some) for a in ("other", "build")] for k in ("lost", "failed")},
                  "error": {x: sum(r["build"]["error"][x] - r["other"]["error"][x] for r in some) / len(some) for x in RECOGNISERS}}
    return out


def compare(table: dict[str, dict], rule: dict) -> dict:
    out = {"pairs": sum(t["pairs"] for t in table.values()), "passages": len(table)}
    for k in ("lost", "failed"):
        more, fewer = (sum(f(*t[k]) for t in table.values()) for f in (lambda a, b: b > a, lambda a, b: b < a))
        out[k] = {"other": sum(t[k][0] for t in table.values()), "build": sum(t[k][1] for t in table.values()), "passages_worse": more,
                  "passages_better": fewer, "p": round(sign_p(more, fewer), 5), "by_passage": {p: t[k] for p, t in table.items() if any(t[k])}}
    out["error"] = {x: {k: round(v, 4) for k, v in interval([t["error"][x] for t in table.values()], rule["confidence"]).items() if k in ("mean", "low", "high")}
                    for x in RECOGNISERS}
    return out


def answer(c: dict, look: int, rule: dict) -> dict[str, dict] | None:
    """The three parts, or None when the first look leaves them open. The first look can only show more lost endings or more failed clips."""
    alpha, last = rule["alpha"][look - 1], look == len(rule["alpha"])

    def counted(k: str) -> dict:
        x = c[k]
        why = (f"{x['build']} of {c['pairs']} clips against {x['other']}; {x['passages_worse']} of {c['passages']} passages worse and "
               f"{x['passages_better']} better (p {x['p']}, limit {alpha})")
        # By passages alone, a file that loses the same two endings at every reading would pass.
        even = x["passages_worse"] - x["passages_better"] <= rule["even_passages"] and x["build"] - x["other"] <= rule["even_clips"]
        return {"word": VETO if x["p"] <= alpha else PASS if last and even else NOT_SHOWN, "why": why, "numbers": x}

    e = c["error"]
    worse = last and all(x["low"] > 0 and x["mean"] >= rule["worse"] for x in e.values())
    read = {"word": VETO if worse else PASS if last and all(x["high"] < rule["margin"] for x in e.values()) else NOT_SHOWN,
            "why": "; ".join(f"{r} {x['mean']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]" for r, x in e.items()) + f", margin {rule['margin']}", "numbers": e}
    parts = {LOST: counted("lost"), FAILED: counted("failed"), MISREAD: read}
    if last or VETO in (p["word"] for p in parts.values()):
        return parts if last else {k: p if p["word"] == VETO else {**p, "why": f"the test ended at look {look}: {p['why']}"} for k, p in parts.items()}
    return None


def nothing(why: str) -> dict[str, dict]:
    return {k: {"word": NOT_SHOWN, "why": why, "numbers": {}} for k in PARTS}


def planted(got: dict[str, list[int]], rule: dict) -> str | None:
    """Why the count may not be used, from the characters found missing in the whole clips and at each cut."""
    p = rule["plants"]
    named = {k: sum(x >= rule["lost"] for x in v) for k, v in got.items()}
    if any(len(got.get(str(k), ())) != p["clips"] for k in (0, *p["cut_chars"])):
        return "a planted clip was not read"
    if named["0"] > p["whole_named"]:
        return f"{named['0']} of {p['clips']} clips that were not cut are named"
    for size, need in zip(p["cut_chars"], p["named"], strict=True):
        if named[str(size)] < need:
            return f"with {size} characters cut off the end, {named[str(size)]} of {p['clips']} are named and {need} are needed"
    return None


def check_rule(rule: dict) -> None:
    """The numbers have to pass a trial on made-up counts before anything is rendered."""
    if len(rule["alpha"]) != 2:
        raise SystemExit("[endings.rule].alpha needs two numbers, one for each look")
    zero = {x: 0.0 for x in RECOGNISERS}

    def table(lost_=(), failed=(), error=0.0):
        """48 passages of 16 clips, with (other, build) counts in the first ones."""
        at = lambda some, i: list(some[i]) if i < len(some) else [0, 0]  # noqa: E731
        return {str(i): {"pairs": 16, "lost": at(lost_, i), "failed": at(failed, i), "error": {x: error + (i % 2 - 0.5) * 0.02 for x in zero}} for i in range(48)}
    word = lambda t, look: {k: p["word"] for k, p in (answer(compare(t, rule), look, rule) or nothing("")).items()}  # noqa: E731
    more = [(0, 2)] * 12 + [(1, 0)]
    wrong = [what for what, ok in (
        ("two equal files do not pass", set(word(table(), 2).values()) == {PASS}),
        ("two equal files get an answer at the first look", answer(compare(table(), rule), 1, rule) is None),
        ("12 passages worse and 1 better is no veto for lost endings", word(table(more), 2)[LOST] == VETO),
        ("12 passages worse and 1 better is no veto for failed clips", word(table((), more), 2)[FAILED] == VETO),
        ("two endings lost at every reading pass", word(table([(0, 8)] * 2), 2)[LOST] != PASS),
        ("a file that reads 8 in 100 more characters wrong passes", word(table(error=0.08), 2)[MISREAD] == VETO),
        ("5 passages worse and 1 better is a veto", word(table([(0, 1)] * 5 + [(1, 0)]), 2)[LOST] != VETO)) if not ok]
    if wrong:
        raise SystemExit("[endings.rule] does not pass its own trial: " + "; ".join(wrong))


# ------------------------------------------------------------------------------------------------------------- the sound
@functools.lru_cache(maxsize=4)
def _pcm(flac: str, stamp: float):
    import soundfile as sf
    return sf.read(flac, dtype="float32")


def pcm(flac: str | Path):
    return _pcm(str(flac), Path(flac).stat().st_mtime)


def loudest(flac: str, at: int, end: int) -> float:
    """The loudest 10 ms of a clip, as a root mean square. render_story.py brings every story to the same loudness."""
    import numpy as np
    y, rate = pcm(flac)
    n = min(rate // 100, end - at)
    return float(np.sqrt((y[at:at + (end - at) // n * n].reshape(-1, n) ** 2).mean(axis=1).max())) if n else 0.0


def sound_sha(c: dict) -> str:
    return hashlib.sha256(pcm(c["flac"])[0][c["span"][0]:c["span"][1]].tobytes() + f"|cut {c.get('cut')}".encode()).hexdigest()


def cut_end(y, rate: int, text: str, chars: int):
    """The clip without its last `chars` characters, at the clip's own rate, and with a clean end. 0: the same clip through the same steps."""
    import numpy as np
    import render_story as rs
    from audio_trim import trim_edges
    _, e = trim_edges(y, rate, max_edge_s=0.0)
    end = e["end_sample"] - round(chars * (e["end_sample"] - e["start_sample"]) / max(1, len(lt.units(text, "cantonese"))))
    out, fade = y[:end].copy(), rate // 100
    out[-fade:] *= np.linspace(1, 0, fade, dtype="float32")
    return np.concatenate([out, np.zeros(round(rs.EDGE_S * rate), dtype="float32")])


# ------------------------------------------------------------------------------------------------------ the two programs
class Machine(Programs):
    """What needs the models, each part in a process of its own. The tests put a stand-in here."""
    program, floor = Path(__file__).resolve(), "[endings].min_free_mib"

    def render(self, model: dict, readings: list[dict]) -> None:
        self._child("render", {"folder": str(self.folder(model["talker"], model["sha256"])), "voice": model["voice"], "readings": readings})

    def read(self, clips: list[dict], to: Path) -> None:
        self._child("read", {"clips": clips, "to": str(to), "device": self.device}, hidden=self.device == "cpu")


def part_render(job: dict) -> None:
    """Whole readings of one file. A reading's folder appears only when it is whole."""
    import gguf_backend as gb
    import render_story as rs
    from audio_uri import write_flac
    gb.require()
    folder = Path(job["folder"])
    talker, = folder.glob("qwen-talker-*.gguf")
    made_by, engine = sha_big(talker), rs.engine_block()
    for r in job["readings"]:
        to = Path(r["to"])
        part = to.with_name(to.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        got = rs.render_arm(to.name, folder, job["voice"], {s: (s, ps) for s, ps in r["stories"].items()}, part, 0, r["salt"], cap=r["cap"])
        for story, x in got.items():
            write_flac(part / f"{story}.flac", x.pop("read"), x["sr"])
        write_whole(part / "manifest.json", json.dumps({"made_by": made_by, "voice": job["voice"], "salt": r["salt"], "cap": r["cap"], "engine": engine,
                                                        "stories": got}, ensure_ascii=False, indent=1) + "\n")
        shutil.rmtree(to, ignore_errors=True)
        part.rename(to)


def part_read(job: dict) -> None:
    """Both recognisers, one clip at a time."""
    import tempfile

    import steps
    from audio_uri import write_flac
    qwen, sense, t0 = steps._asr(job["device"]), steps._sensevoice(job["device"]), time.time()
    with open(job["to"], "a", encoding="utf-8") as fh, tempfile.TemporaryDirectory(prefix="endings-") as d:
        for n, c in enumerate(job["clips"], 1):
            y, rate = pcm(c["flac"])
            y, heard = y[c["span"][0]:c["span"][1]], dict.fromkeys(RECOGNISERS, "")
            if c.get("cut") is not None:
                y = cut_end(y, rate, c["text"], c["cut"])
            if len(y) >= 0.05 * rate:                                       # in a shorter clip nothing was said
                f = str(write_flac(Path(d) / "clip.flac", y, rate))
                heard = {"qwen": qwen.transcribe(f, language="Cantonese")[0].text,
                         "sensevoice": re.sub(r"<\|[^|]*\|>", "", sense.generate(input=f, language="yue", use_itn=False)[0]["text"])}
            fh.write(json.dumps({"key": c["key"], "sound": c["sound"], **heard}, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 50 == 0 or n == len(job["clips"]):
                print(f"  read {n} of {len(job['clips'])} in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------------------- the run
class Test:
    """tests: [{"file": a name for it, "talker": path, "voice", "made_from": path of its 8-bit file or None}]. first_release: {"talker",
    "voice"} or None. `settings` is [endings] of recipe.toml."""

    def __init__(self, out: Path, tests: list[dict], first_release: dict | None, prose: Path, hi: int, settings: dict, machine=None):
        import render_story as rs
        self.out, self.rule, self.hi = outside(out), settings["rule"], hi
        check_rule(self.rule)
        files = sorted(Path(prose).glob("*.txt"))
        texts = {p.stem: rs.read_text(p)[1] for p in files}
        if "long" in texts:
            raise SystemExit("a text named long.txt: rename it, this test keeps that name for the long pieces")
        self.material = material(prose)
        self.cuts = pieces(texts, hi)
        self.cuts["long"] = long_only(self.cuts, self.rule["long_chars"], hi)
        self.of = passages(self.cuts, self.rule["long_chars"])
        self.enough(prose)
        self.machine, self.models, self._plants = machine or Machine(self.out, min_free_mib=settings["min_free_mib"]), {}, {}
        self.tests = []
        for t in tests:
            against = ({"what": EIGHT, "talker": t["made_from"], "voice": t["voice"]} if t.get("made_from") else
                       {"what": FIRST, **first_release} if first_release else None)
            who, other = self.model(t["talker"], t["voice"], t["file"]), against and self.model(against["talker"], against["voice"], against["what"])
            if against and against["what"] != EIGHT:
                against["what"] = baseline_name(self.models[other]["sha256"])
            if other and self.models[who]["sha256"] == self.models[other]["sha256"]:
                raise SystemExit(f"{t['file']}: {against['what']}, which it is compared with, is this very file, and no file loses more than itself. "
                                 + ("Set BASELINE_GGUF to v0.0.1" if against["what"] != EIGHT else "Name its 8-bit file with --q8"))
            self.tests.append({**t, "who": who, "against": against and {**against, "who": other}})

    def enough(self, prose: Path) -> None:
        """Too little prose is refused before the card is used: it could show neither a loss nor its absence."""
        r, all_ = self.rule, set(self.of["whole"].values()) | set(self.of["split"].values())
        fit = {self.of["split"][s, i] for s, ps in self.cuts["split"].items() for i, p in enumerate(ps)
               if len(lt.units(p["text"], "cantonese")) >= r["plants"]["min_chars"]}
        short = [f"{have} {what}, {need} needed" for have, what, need in (
            (len(all_), "passages", r["passages_least"]), (len(self.of["long"]), f"pieces of {r['long_chars']} characters or more", r["long_least"]),
            (len(fit), f"passages with a piece of {r['plants']['min_chars']} characters or more", r["plants"]["clips"])) if have < need]
        if short:
            raise SystemExit(f"{prose} holds too little long prose for this test: {'; '.join(short)}. Add texts (<id>.txt: title, blank line, paragraphs)")

    def model(self, talker: str | Path, voice: str, what: str) -> str:
        p = Path(talker).expanduser()
        if not p.is_file():
            raise SystemExit(f"{what}: there is no model file at {p}")
        sha = next((m["sha256"] for m in self.models.values() if m["talker"] == p), None) or sha_big(p)
        _, voices = self.machine.lists(p, sha)
        if voices and voice.lower() not in [v.lower() for v in voices]:
            raise SystemExit(f"{what} ({p.name}) has no voice {voice!r}; it lists {', '.join(voices)}")
        who = f"{sha[:12]}-{voice}"
        self.models.setdefault(who, {"talker": p, "sha256": sha, "voice": voice, "what": what})
        return who

    # clips -----------------------------------------------------------------------------------------------------------
    def folder(self, who: str, reading: tuple[str, str]) -> Path:
        """Named after the file and the texts, so clips of an older file or of other texts are never taken for these."""
        cut, salt = reading
        return self.out / "clips" / who / f"{self.material['sha256'][:12]}-{self.hi}" / f"{cut}-{salt or 'd1'}"

    def there(self, who: str, reading) -> dict | None:
        """A reading that is whole, by this very file, of these pieces, from these starting numbers."""
        import render_story as rs
        cut, salt = reading
        try:
            man = json.loads((self.folder(who, reading) / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        m, stories = self.models[who], man.get("stories", {})
        want = {s: [(p["text"], rs.seed_of(s, i, p["text"], 0, salt)) for i, p in enumerate(ps)] for s, ps in self.cuts[cut].items()}
        same = (man.get("made_by"), man.get("voice"), man.get("cap")) == (m["sha256"], m["voice"], self.rule["cap_tokens"])
        return man if same and {s: [(c["text"], c["seed"]) for c in x["chunks"]] for s, x in stories.items()} == want else None

    def render(self, who: str, readings) -> None:
        m = self.models[who]
        if todo := [r for r in readings if self.there(who, r) is None]:
            print(f"{m['what']}, {m['voice']}: {len(todo)} readings of {sum(len(ps) for r in todo for ps in self.cuts[r[0]].values())} clips to render", flush=True)
            self.machine.render(m, [{"to": str(self.folder(who, r)), "stories": self.cuts[r[0]], "salt": r[1], "cap": self.rule["cap_tokens"]} for r in todo])
        if left := [r for r in readings if self.there(who, r) is None]:
            raise SystemExit(f"{m['what']}: {len(left)} readings were not rendered")

    def clips(self, who: str, reading) -> list[dict]:
        man, d, out = self.there(who, reading), self.folder(who, reading), []
        for story, x in man["stories"].items():
            for c in x["chunks"]:
                flac = str(d / f"{story}.flac")
                failed = (c["first_draw_defect"] or ("ran on to the limit" if c["raw_s"] >= self.rule["cap_tokens"] / FRAMES_PER_S - 1 else None)
                          or ("nothing to hear" if loudest(flac, *c["span"]) < self.rule["quiet"] else None))
                out.append({"key": f"{who}/{d.name}/{story}-{c['i']:03d}", "cut_as": reading[0], "story": story, "i": c["i"], "text": c["text"],
                            "flac": flac, "span": c["span"], "seconds": round((c["span"][1] - c["span"][0]) / x["sr"], 2), "failed": failed})
        return out

    def heard(self, clips: list[dict]) -> dict[str, dict]:
        """{key: {recogniser: words}}. Words count for the sound they were read from and no other."""
        to = self.out / "heard.jsonl"
        for c in clips:
            c["sound"] = sound_sha(c)
        have = {(r["key"], r["sound"]): r for r in read_rows(to)}
        if todo := [c for c in clips if (c["key"], c["sound"]) not in have]:
            print(f"both recognisers: {len(todo)} clips to read", flush=True)
            if to.is_file():                                            # end a line that a stop cut short
                write_whole(to, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have.values()))
            self.machine.read(todo, to)
            have = {(r["key"], r["sound"]): r for r in read_rows(to)}
        if left := [c["key"] for c in clips if (c["key"], c["sound"]) not in have]:
            raise SystemExit(f"{len(left)} of {len(clips)} clips were not read")
        return {c["key"]: have[c["key"], c["sound"]] for c in clips}

    # known answers ---------------------------------------------------------------------------------------------------
    def plants(self, who: str) -> tuple[str | None, dict]:
        """Whole clips of the file that is compared with, and the same clips with the end cut off. Only clips whose ending was
        heard are taken: a clip that had lost its ending already has no known answer."""
        if who not in self._plants:
            p, best = self.rule["plants"], {}
            clips = [c for r in LOOK_1 if r[0] == "split" for c in self.clips(who, r)]
            got = self.heard(clips)
            for c in clips:
                if not c["failed"] and len(lt.units(c["text"], "cantonese")) >= p["min_chars"] and not lost(c["text"], got[c["key"]]):
                    # The name without the file: the same pieces are cut for every file where they can be.
                    at, h = self.of[c["cut_as"]][c["story"], c["i"]], hashlib.sha256(c["key"].partition("/")[2].encode()).hexdigest()
                    if at not in best or h < best[at][0]:
                        best[at] = (h, c)
            some = [c for _, c in sorted(best.values(), key=lambda x: x[0])[:p["clips"]]]
            if len(some) < p["clips"]:
                self._plants[who] = (f"only {len(some)} passages have a long clip whose ending was heard, and the known answers need {p['clips']}", {})
            else:
                jobs = [{**c, "key": f"cut{n}/{c['key']}", "cut": n} for n in (0, *p["cut_chars"]) for c in some]
                words = self.heard(jobs)
                n = {str(k): [lost(c["text"], words[c["key"]]) for c in jobs if c["cut"] == k] for k in (0, *p["cut_chars"])}
                self._plants[who] = (planted(n, self.rule), {"characters_missing": n, "named": {k: sum(x >= self.rule["lost"] for x in v) for k, v in n.items()}})
        return self._plants[who]

    # the comparison --------------------------------------------------------------------------------------------------
    def rows(self, build: str, other: str, readings) -> list[dict]:
        out = []
        for r in readings:
            pair = {k: self.clips(who, r) for k, who in (("other", other), ("build", build))}
            words = {k: self.heard(v) for k, v in pair.items()}
            side = lambda k, c: {"lost": int(lost(c["text"], words[k][c["key"]]) >= self.rule["lost"]), "failed": int(bool(c["failed"])), "seconds": c["seconds"],  # noqa: E731
                                 "error": {x: lt.error(c["text"], words[k][c["key"]][x], "cantonese") for x in RECOGNISERS}}
            out += [{"reading": "-".join(r) if r[1] else f"{r[0]}-d1", "piece": f"{a['story']}-{a['i']:03d}", "passage": self.of[r[0]][a["story"], a["i"]],
                     "characters": len(lt.units(a["text"], "cantonese")), "other": side("other", a), "build": side("build", b)}
                    for a, b in zip(pair["other"], pair["build"], strict=True)]
        return out

    def one(self, t: dict) -> dict:
        if not t["against"]:
            return {"parts": nothing("there is nothing to compare this file with: BASELINE_GGUF, the v0.0.1 model, is not set")}
        build, other = t["who"], t["against"]["who"]
        self.render(other, LOOK_1)
        why, known = self.plants(other)
        if why:
            return {"parts": nothing(f"the count does not pass its known answers: {why}"), "known": known}
        self.render(build, LOOK_1[:1])
        n = {k: sum(bool(c["failed"]) for c in self.clips(who, LOOK_1[0])) for k, who in (("other", other), ("build", build))}
        if n["build"] - n["other"] >= self.rule["stop"]:
            early = f"stopped after the first reading: {n['build']} of its {len(self.clips(build, LOOK_1[0]))} clips failed, against {n['other']}"
            return {"parts": {**nothing(early), FAILED: {"word": VETO, "why": early, "numbers": n}}, "known": known}
        done = []
        for look, more in enumerate((LOOK_1, LOOK_2), 1):
            done += more
            self.render(other, more)
            self.render(build, more)
            rows = self.rows(build, other, done)
            c = compare(by_passage(rows), self.rule)
            parts = answer(c, look, self.rule)
            print(f"{t['file']}, {t['voice']}, look {look}: " + ("open, so it reads the long pieces again" if parts is None else
                  "; ".join(f"{k}: {p['word']} ({p['why']})" for k, p in parts.items())), flush=True)
            if parts:
                return {"parts": parts, "look": look, "known": known, "compared": c, "beside": beside(rows, self.rule), "rows": rows}

    def run(self) -> dict:
        t0, out = time.time(), []
        for t in self.tests:
            res, m, a = self.one(t), self.models[t["who"]], t["against"]
            out.append({"file": t["file"], "name": m["talker"].name, "sha256": m["sha256"], "voice": t["voice"],
                        "against": [{"what": a["what"], "name": (o := self.models[a["who"]])["talker"].name, "sha256": o["sha256"], "voice": o["voice"]}] if a else [], **res})
        got = {"tests": out, "rule": self.rule, "material": self.material, "seconds": round(time.time() - t0)}
        write_whole(self.out / "result.json", json.dumps(finite(got), ensure_ascii=False, indent=1) + "\n")
        return got


def beside(rows: list[dict], rule: dict) -> dict:
    """Numbers that decide nothing: lost endings by length, and which clips to listen to (clips/<file>-<voice>/...)."""
    bands = ((0, 26), (26, rule["long_chars"]), (rule["long_chars"], 10 ** 6))
    return {"by_characters": {f"{lo} and more" if hi == 10 ** 6 else f"{lo} to {hi - 1}": {"clips": len(x), **{k: sum(r[k]["lost"] for r in x) for k in ("other", "build")}}
                              for lo, hi in bands for x in [[r for r in rows if lo <= r["characters"] < hi]]},
            "listen_to": {k: [f"{r['reading']}/{r['piece']}" for r in rows if r[k]["lost"] or r[k]["failed"]] for k in ("other", "build")}}


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] in ("render", "read"):
        {"render": part_render, "read": part_read}[sys.argv[1]](json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tests", type=json.loads, required=True)
    ap.add_argument("--first-release", type=json.loads)
    ap.add_argument("--prose", type=Path, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--settings", type=json.loads, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    Test(a.out, a.tests, a.first_release, a.prose, a.hi, a.settings).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

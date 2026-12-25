#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Which step of a new language row is used, and whether any of them may be.

    python recipe.py row-choose --profile 1_7b   the whole stage, with recipe.toml's paths and numbers
    python src/test_row_choice.py                the same code on made-up models: no card and no download

A row is saved every hundred steps, and the last one is not always the best one. Each saved step reads the same sentences aloud,
which were held out of the row's training, and recognisers write down what they hear. The numbers are [language_row.choice].

A STEP IS REFUSED when one of these is so:
  1. more clips failed than `failed_most`: they ran into the length limit, or are far slower or faster than speech
  2. SenseVoice hears less than `mandarin_least` of the clips as Mandarin
  3. BOTH recognisers miss the first character of more sentences than `openings_most`. The rows of an earlier build lost it
  4. for either recogniser, the share of misread characters is over the untouched base's by more than `margin`

THE STEP THAT IS USED is the one of the others with the fewest first characters missed, then with the most clips heard as
Mandarin, then with the fewest misread characters (the share is rounded to 1 in 1,000), then the earliest. If all of them are
refused, nothing is chosen, and the stage stops with the reasons for each step. One character more or less in one clip can move
the choice between steps that all passed, so the order says little about which of them is better.

KNOWN ANSWERS, before any step is judged. The untouched base reads the same sentences in the same voice. A sentence that the base
itself fails at says nothing about the row, so it is left out, and with fewer than `lines_least` left there is no answer. Some of
the base's clips lose their first `cut_characters` characters' worth of sound, and both recognisers have to notice.

CANTONESE. The model without the row and the model with the chosen row read a few sentences in Cantonese, from the same starting
numbers. The samples have to be the same ones. A sentence that differs is read once more by both, in the same call, because clips
from before a stop may come from another card or driver. If it differs again, the stage stops.

WHAT THIS DOES NOT SAY. These are counts. A step that passes can still have an accent or a wrong tone. Nobody has listened.
A stopped run goes on where it was. Everything is written under --out, outside this repository.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import language_check as lc  # noqa: E402
import language_lines as ll  # noqa: E402
import language_text as lt  # noqa: E402
import row_clips as rc  # noqa: E402

RECOGNISERS = ("qwen", "whisper")
HUB = {"Qwen3-ASR": "Qwen/Qwen3-ASR-1.7B", "Whisper": lc.WHISPER}      # as steps.py and language_check.py load them
SENSEVOICE = "iic/SenseVoiceSmall"


def not_downloaded() -> dict[str, str]:
    """{recogniser: its name} for those that are not on this machine. Nothing is loaded."""
    hub, scope = (os.path.expanduser(f"~/.cache/{x}") for x in ("huggingface/hub/models--", "modelscope/models/"))
    out = {k: v for k, v in HUB.items() if not glob.glob(f"{hub}{v.replace('/', '--')}/snapshots/*/")}
    return out if glob.glob(f"{scope}{SENSEVOICE.replace('/', '--')}/snapshots/*/") else {**out, "SenseVoice": SENSEVOICE}


# ------------------------------------------------------------------------------------------------------------- the rule
def misses_opening(text: str, heard: str) -> bool:
    """No best way of laying what was heard over the sentence has the first character in its place. A sound added in front of
    it is not a miss: it counts as an error only."""
    want, got = lt.units(text, "mandarin"), lt.units(heard, "mandarin")
    d = lt.distance(want, got)
    return not any(c == want[0] and j + lt.distance(want[1:], got[j + 1:]) == d for j, c in enumerate(got))


def failed(text: str, clip: dict, clips: dict) -> bool:
    """`clips` is [language_row.clips]: the usual pace, and how far from it is still speech."""
    pace = clip["speech_s"] / len(text) / clips["seconds_a_character"]
    return clip["raw_s"] >= (rc.limit_frames(clips) - 1) / rc.FRAMES_PER_S or not clips["fastest"] <= pace <= clips["slowest"]


def counts(rows: list[dict]) -> dict:
    """rows: {"failed", "mandarin", "error": {recogniser: share}, "missed": {recogniser: bool}}, one a clip."""
    n = len(rows)
    return {"clips": n, "failed": sum(x["failed"] for x in rows), "mandarin": sum(x["mandarin"] for x in rows) / n,
            "error": {r: sum(x["error"][r] for x in rows) / n for r in RECOGNISERS},
            "openings": sum(all(x["missed"].values()) for x in rows),
            "openings_of_one": {r: sum(x["missed"][r] for x in rows) for r in RECOGNISERS}}


def refused(step: dict, base: dict, rule: dict) -> list[str]:
    """Why a step may not be used, or []."""
    n, out = step["clips"], []
    if step["failed"] > rule["failed_most"]:
        out.append(f"{step['failed']} of {n} clips failed ({rule['failed_most']} allowed)")
    if step["mandarin"] < rule["mandarin_least"]:
        out.append(f"{step['mandarin']:.0%} of the clips were heard as Mandarin ({rule['mandarin_least']:.0%} needed)")
    if step["openings"] > rule["openings_most"]:
        out.append(f"both recognisers missed the first character of {step['openings']} of {n} sentences ({rule['openings_most']} allowed)")
    for r in RECOGNISERS:
        if (more := step["error"][r] - base["error"][r]) > rule["margin"]:
            out.append(f"{r} misread {more:.3f} more of the text than of the untouched base's ({rule['margin']} allowed)")
    return out


def choose(steps: dict[int, dict], base: dict, rule: dict) -> tuple[int | None, dict[int, list[str]]]:
    """(the step that is used or None, {step: why it is refused})."""
    why = {n: refused(x, base, rule) for n, x in steps.items()}
    rank = lambda n: (steps[n]["openings"], -steps[n]["mandarin"], round(sum(steps[n]["error"].values()) / len(RECOGNISERS), 3), n)  # noqa: E731
    return min((n for n in steps if not why[n]), key=rank, default=None), why


# ------------------------------------------------------------------------------------------------------------- the clips
class Machine(lc.Machine):
    floor = "[language_row].min_free_mib"


class Choice:
    """files: {"base", "before", and every step as a number: a model file}. rule: [language_row.choice]. clips: [language_row.clips]."""

    def __init__(self, out: Path, texts: list[str], files: dict, voice: str, name: str, rule: dict, clips: dict, min_free_mib: int = 0, machine=None):
        self.out, self.voice, self.rule, self.clips = ll.outside(out), voice, rule, clips
        self.machine = machine or Machine(self.out, min_free_mib=min_free_mib)
        texts = list(dict.fromkeys(texts))[:rule["lines"]]
        if len(texts) < rule["lines_least"]:
            raise SystemExit(f"{len(texts)} held-out sentences, and {rule['lines_least']} are the least")
        self.texts = {ll.sha(x)[:12]: x for x in texts}
        self.files = {w: Path(f) for w, f in files.items()}
        self.sha = {w: lc.sha_big(f) for w, f in self.files.items()}
        self.steps = sorted(w for w in files if isinstance(w, int))
        self.name = {w: name if w in self.steps else "chinese" for w in files}

    def path(self, key: str) -> Path:
        return self.out / "clips" / f"{key}.flac"

    def key(self, who, line: str, language: str = "mandarin") -> str:
        """The clips lie under the model file's hash, so those of another build are never taken for this one's."""
        return f"{self.sha[who][:12]}-{self.voice}-{language}/{line}"

    def job(self, who, line: str, language: str) -> dict:
        return {"line": line, "take": 0, "language": language, "name": self.name[who] if language == "mandarin" else "chinese", "text": self.texts[line],
                "seed": lc.seed_of(line, 0, self.rule["seed_word"]), "limit": rc.limit_frames(self.clips), "to": str(self.path(self.key(who, line, language)))}

    def clip(self, who, line: str, language: str = "mandarin") -> dict | None:
        """What is written of a clip, or None when it is not whole, is another sound, or was asked for otherwise."""
        f, want = self.path(self.key(who, line, language)), self.job(who, line, language)
        want = {**{k: want[k] for k in ("line", "name", "seed", "limit")}, "text": ll.sha(want["text"]), "voice": self.voice, "made_by": self.sha[who]}
        try:
            r = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            return r if all(r.get(k) == v for k, v in want.items()) and r["sound"] == rc.sha_file(f) else None
        except (OSError, ValueError, KeyError):
            return None

    def render(self, who, lines: list[str], language: str = "mandarin") -> None:
        if todo := [i for i in lines if self.clip(who, i, language) is None]:
            print(f"{who if isinstance(who, str) else f'step {who}'}, {language}: {len(todo)} clips to render", flush=True)
            self.machine.render({"talker": self.files[who], "sha256": self.sha[who], "voice": self.voice}, [self.job(who, i, language) for i in todo])
        if left := sum(self.clip(who, i, language) is None for i in lines):
            raise SystemExit(f"{left} of {len(lines)} clips were not rendered")

    def heard(self, keys: list[str], reader: str) -> dict[str, dict]:
        """Only of the sound that is there now: a clip that was made again is read again."""
        now, to = {k: rc.sha_file(self.path(k)) for k in keys}, self.out / f"{reader}.jsonl"
        have = lambda: {x["key"]: x for x in rc.read_rows(to) if now.get(x["key"]) == x["sound"]}  # noqa: E731
        if todo := [{"key": k, "path": str(self.path(k)), "language": "mandarin"} for k in keys if k not in have()]:
            print(f"{reader}: {len(todo)} clips to read", flush=True)
            if to.is_file():                                    # end a line that a stop cut short
                rc.write_whole(to, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rc.read_rows(to)))
            getattr(self.machine, reader)(todo, to)
        if left := set(keys) - (got := have()).keys():
            raise SystemExit(f"{reader} did not read {len(left)} of {len(keys)} clips")
        return got

    def rows(self, who, lines: list[str]) -> dict[str, dict]:
        """{sentence: what `counts` takes}."""
        self.render(who, lines)
        at = {i: self.key(who, i) for i in lines}
        said = {r: self.heard([*at.values()], r) for r in (*RECOGNISERS, "sensevoice")}
        return {i: {"failed": failed(self.texts[i], self.clip(who, i), self.clips), "mandarin": said["sensevoice"][k]["cantonese"] < 0.5,
                    "error": {r: lt.error(self.texts[i], said[r][k]["heard"], "mandarin") for r in RECOGNISERS},
                    "missed": {r: misses_opening(self.texts[i], said[r][k]["heard"]) for r in RECOGNISERS}} for i, k in at.items()}

    def planted(self, lines: list[str]) -> dict:
        """The base's clips with the first characters cut off: both recognisers have to miss the opening."""
        import soundfile as sf

        from audio_uri import write_flac
        s, keys = self.rule, {}
        for i in lines[:s["cut_clips"]]:
            y, rate = sf.read(str(self.path(self.key("base", i))), dtype="float32")
            keys[i] = f"cut/{self.sha['base'][:12]}-{self.voice}/{i}"
            write_flac(self.path(keys[i]), y[int((ll.EDGE_S + s["cut_characters"] * self.clips["seconds_a_character"]) * rate):], rate)
        said = {r: self.heard([*keys.values()], r) for r in RECOGNISERS}
        named = sum(all(misses_opening(self.texts[i], said[r][k]["heard"]) for r in RECOGNISERS) for i, k in keys.items())
        if named < s["cut_caught"]:
            raise SystemExit(f"the recognisers noticed {named} of {len(keys)} openings that were cut off, and {s['cut_caught']} are needed. So "
                             "nothing can be said about the row, and no step was chosen")
        return {"openings_cut_off": len(keys), "noticed": named}

    def differ(self, step: int, lines: list[str]) -> list[str]:
        """The sentences whose Cantonese is not the same samples with the row as without it."""
        return [i for i in lines if self.clip("before", i, "cantonese")["sound"] != self.clip(step, i, "cantonese")["sound"]]

    def go(self) -> dict:
        s, note = self.rule, self.out / "choice.json"
        note.unlink(missing_ok=True)
        base = self.rows("base", list(self.texts))
        use = [i for i, x in base.items() if not x["failed"] and x["mandarin"] and not any(x["missed"].values())]
        if len(use) < s["lines_least"]:
            raise SystemExit(f"the untouched base itself read only {len(use)} of {len(base)} sentences right, and {s['lines_least']} are needed. So nothing "
                             "can be said about the row, and no step was chosen")
        planted, first = self.planted(use), counts([base[i] for i in use])
        steps = {n: counts([*self.rows(n, use).values()]) for n in self.steps}
        step, why = choose(steps, first, s)
        out = {"step": step, "sentences": len(use), "left_out": len(base) - len(use), "planted": planted, "base": first, "steps": steps, "refused": why, "rule": s,
               "files": self.sha, "cantonese": None}
        for n, x in steps.items():
            print(f"  step {n}: {x['openings']} openings missed, {x['mandarin']:.0%} heard as Mandarin, misread {x['error']['qwen']:.3f} and "
                  f"{x['error']['whisper']:.3f}, {x['failed']} failed" + (". REFUSED" if why[n] else ". Used" if n == step else ""))
        if step is not None:
            some = use[:s["cantonese_lines"]]
            for who in ("before", step):
                self.render(who, some, "cantonese")
            other = again = self.differ(step, some)
            if again:
                print(f"{len(again)} of {len(some)} Cantonese sentences differ, so both models read them once more", flush=True)
                for who in ("before", step):
                    for i in again:
                        self.path(self.key(who, i, "cantonese")).with_suffix(".json").unlink()
                    self.render(who, again, "cantonese")
                other = self.differ(step, some)
            out["cantonese"] = {"sentences": len(some), "different": len(other), "read_again": len(again)}
        rc.write_whole(note, json.dumps(out, indent=1) + "\n")
        if step is None:
            raise SystemExit("no step of the row may be used. " + ". ".join(f"Step {n}: {'; '.join(x)}" for n, x in why.items()))
        if other:
            raise SystemExit(f"{len(other)} of {len(some)} Cantonese sentences came out as other samples with the row than without it, twice")
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", type=Path, required=True, help="the held-out rows that row_clips.py wrote")
    ap.add_argument("--base", type=Path, required=True, help="the untouched base with this voice, a model file")
    ap.add_argument("--before", type=Path, required=True, help="the build without the row, a model file")
    ap.add_argument("--step", action="append", required=True, metavar="N=FILE", help="the build with the row of one saved step")
    ap.add_argument("--voice", required=True)
    ap.add_argument("--name", required=True, help="the name that asks for the row")
    ap.add_argument("--rule", type=json.loads, required=True, help="[language_row.choice] as JSON")
    ap.add_argument("--clips", type=json.loads, required=True, help="[language_row.clips] as JSON")
    ap.add_argument("--min-free-mib", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True, help="a folder outside this repository")
    a = ap.parse_args()
    steps = {int(n): Path(f) for n, _, f in (x.partition("=") for x in a.step)}
    Choice(a.out, [x["text"] for x in rc.read_rows(a.dev)], {"base": a.base, "before": a.before, **steps}, a.voice, a.name, a.rule, a.clips,
           a.min_free_mib).go()
    return 0


if __name__ == "__main__":
    sys.exit(main())

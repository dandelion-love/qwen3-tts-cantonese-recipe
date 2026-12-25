# SPDX-License-Identifier: Apache-2.0
"""What a test leaves behind: one record for each test, file and voice, all in one form, so that one program can read them all
and ask of every file that would be published: which tests were made on exactly this file, and what came of them?

    $RECIPE_WORK/records/tests/<test>--<first 12 of the file's sha256>--<voice>.json

    form          1
    test          "languages", "gate", ...
    file          {"name", "sha256"}: the model file whose clips were judged. A file with another sha256 has no test
    voice         the voice that spoke
    word          "pass", "veto" or "not shown", over the parts that nobody set aside: one veto is a veto, and a pass needs every
                  part to pass
    parts         {name: {"word", "why", "numbers"}}: a language, or one of the gate's tests
    set_aside     {name: the reason that a person gave, or null}. The part keeps its own word. It is never counted as a pass
    not_tested    what the test does not cover, in words
    languages     which languages it heard
    against       [{"what", "name", "sha256", "voice"}]: the models that it was compared with
    material      {"what", "sha256"}: what was read. Never the text itself
    rule          {"settings", "sha256"}: the numbers of the rule, and a hash over them and the code that applies them
    report        where the whole report lies
    recipe_commit, made
    earlier       what the same test said of the same file and voice before, when its word, its rule, its material or what it was
                  compared with was another

A record says "stale" of itself (`stale`) when the file, the rule or the material is no longer the one it was made with.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

FORM = 1
PASS, VETO, NOT_SHOWN = WORDS = ("pass", "veto", "not shown")
EIGHT = "its 8-bit file"            # `what` in "against" when a 4-bit file was compared with the file it was made from
BASE = "the untouched base"
FIRST, OWN = "v0.0.1", "a baseline of your own"      # what BASELINE_GGUF names. The file's hash says which, never a path or a setting
# qwen-talker-hk-cantonese-cc0-v0.0.1-q8_0.gguf of jmtl/hk-cantonese-cc0-qwen3-tts-GGUF, tag v0.0.1
FIRST_SHA256 = "33502b2035f97d7f458248d91e965a6800026549d382c5e8e300176027c70b67"
NEED = ("form", "test", "file", "voice", "word", "parts", "set_aside", "not_tested", "languages", "against", "material", "rule",
        "report", "recipe_commit", "made", "earlier")


def baseline_name(sha256: str) -> str:
    return FIRST if sha256 == FIRST_SHA256 else OWN


def rule_sha(settings: dict, *code: Path) -> str:
    """One hash over the numbers of a rule and the files that apply it. Line ends do not count: a checkout may change them."""
    h = hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for p in code:
        h.update(b"\0" + Path(p).name.encode() + b"\0" + Path(p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def word_over(parts: dict[str, dict], set_aside: dict[str, str | None]) -> str:
    """One word for a test. A part that a person set aside does not decide, and a test with nothing left shows nothing."""
    words = [p["word"] for name, p in parts.items() if name not in set_aside]
    return VETO if VETO in words else PASS if words and all(w == PASS for w in words) else NOT_SHOWN


def look_through(rec: dict, where: str = "this record") -> dict:
    """The record, or a refusal that names what is wrong with its form."""
    if not isinstance(rec, dict) or rec.get("form") != FORM:
        raise SystemExit(f"{where} is not a test record of form {FORM}")
    if gone := [k for k in NEED if k not in rec]:
        raise SystemExit(f"{where} leaves out {', '.join(gone)}")
    for what, x in (("file", rec["file"]), ("material", rec["material"]), ("rule", rec["rule"])):
        if not re.fullmatch(r"[0-9a-f]{64}", str(x.get("sha256"))):
            raise SystemExit(f"{where} has no sha256 for its {what}")
    if not rec["parts"] or any(p.get("word") not in WORDS or not isinstance(p.get("why"), str) for p in rec["parts"].values()):
        raise SystemExit(f"{where} has a part without a word ({', '.join(WORDS)}) or without a reason")
    if odd := sorted(set(rec["set_aside"]) - set(rec["parts"])):
        raise SystemExit(f"{where} sets aside what it has no part for: {', '.join(odd)}")
    if rec["word"] != word_over(rec["parts"], rec["set_aside"]):
        raise SystemExit(f"{where} says {rec['word']!r}, and its parts say {word_over(rec['parts'], rec['set_aside'])!r}")
    return rec


def path_of(records: Path, test: str, sha256: str, voice: str) -> Path:
    return Path(records) / "tests" / f"{test}--{sha256[:12]}--{re.sub(r'[^A-Za-z0-9_.-]', '_', voice)}.json"


def write(records: Path, *, test: str, file: dict, voice: str, parts: dict, languages: list[str], material: dict, rule: dict, report: str,
          recipe_commit: str, set_aside: dict | None = None, not_tested: list[str] = (), against: list[dict] = ()) -> Path:
    rec = {"form": FORM, "test": test, "file": file, "voice": voice, "word": word_over(parts, set_aside or {}), "parts": parts,
           "set_aside": set_aside or {}, "not_tested": list(not_tested), "languages": languages, "against": list(against),
           "material": material, "rule": rule, "report": report, "recipe_commit": recipe_commit,
           "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "earlier": []}
    p = path_of(records, test, file["sha256"], voice)
    if p.is_file():
        old = look_through(json.loads(p.read_text(encoding="utf-8")), str(p))
        rec["earlier"] = old["earlier"]
        with_ = lambda x: [[a["what"], a["sha256"]] for a in x["against"]]  # noqa: E731
        if any(a != b for a, b in ((old["word"], rec["word"]), (old["rule"]["sha256"], rule["sha256"]), (old["material"]["sha256"], material["sha256"]),
                                   (with_(old), with_(rec)))):
            rec["earlier"] = [*old["earlier"], {"made": old["made"], "word": old["word"], "rule": old["rule"]["sha256"], "material": old["material"]["sha256"],
                                                "against": [a["what"] for a in old["against"]]}]
    look_through(rec)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return p


def read_all(records: Path) -> list[dict]:
    """Every test record. One that is not whole is refused by its name, never passed over."""
    out = []
    for p in sorted((Path(records) / "tests").glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            raise SystemExit(f"{p} is not whole JSON ({e}): delete it and run the test again") from None
        out.append(look_through(rec, str(p)))
    return out


def stale(rec: dict, file: str | None = None, rule: str | None = None, material: str | None = None) -> list[str]:
    """Why this record no longer speaks for the file, the rule or the material that are there now (each a sha256)."""
    return [f"the {what} is another one now" for what, now in (("file", file), ("rule", rule), ("material", material))
            if now is not None and now != rec[what]["sha256"]]

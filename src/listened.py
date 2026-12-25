# SPDX-License-Identifier: Apache-2.0
"""What a person heard, as a record like every other test's. A listening page ends in a code. `recipe.py listened --code CODE` joins
it to the page's key and prints what came of every file. The owner of the release then decides: `recipe.py listened --accept ARM
--why REASON`, or --reject. No number here decides for them.

    $RECIPE_WORK/pages/<page>/answers.json    the codes that were given for a page, the last one counts
    $RECIPE_WORK/pages/decisions.json         what the owner decided, for which file, and why

THREE PARTS of the record, each pass, veto or not shown:

    the owner's decision    pass for --accept, veto for --reject, not shown until then
    the answers             whether enough of the cards were answered
    the same-clip cards     whether the listener said "same" when every side played one clip. Left out when the page has none
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import build_ab_page as bab
from verdicts import NOT_SHOWN, PASS, VETO, baseline_name

DECISION, ANSWERS, SAME = "the owner's decision", "the answers", "the same-clip cards"


def _load(p: Path, empty):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else empty


def _save(p: Path, what) -> None:
    p.write_text(json.dumps(what, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def keep(root: Path, code: str) -> str:
    """Write a code down beside the page it is from. A code that fits no page here is refused."""
    code = code.strip()
    keys = {json.loads(p.read_text(encoding="utf-8"))["bm"]: p for p in sorted(Path(root).glob("*/key.json"))}
    if not keys:
        raise SystemExit(f"no page was built under {root}: run `recipe.py pages`")
    if (at := keys.get(code.partition(":")[0])) is None:
        raise SystemExit(f"this code is from no page under {root}; the pages there are {', '.join(keys)}")
    key = json.loads(at.read_text(encoding="utf-8"))
    if not key.get("files"):
        raise SystemExit(f"{at} does not say which model files the page played. Build the page again")
    got = bab.parse_code(code, key)                     # refuses a code that the page cannot have made
    p = at.with_name("answers.json")
    _save(p, [*_load(p, []), {"code": code, "given": time.strftime("%Y-%m-%dT%H:%M:%S%z")}])
    same = got.get("same_clip")
    return (f"{key['bm']}: {got['answered']} of {got['trials']} cards answered"
            + (f"; {same['called_different']} of {same['answered']} same-clip cards called different" if same else ""))


def counted(rows: list[dict], arm: str) -> dict:
    """How one arm did on the cards that compare. Same-clip cards are not among them."""
    mine = [r for r in rows if r.get("kind") != "same" and arm in (r.get("A"), r.get("B"), r.get("C"))]
    rates = [x for r in mine if (x := (r.get("ratings_by_arm") or {}).get(arm))]
    return {"cards": sum(r.get("answer") is not None for r in mine), "read_best": sum(arm in r.get("arms", ()) for r in mine),
            "mean_rating": round(sum(rates) / len(rates), 2) if rates else None,
            "characters_marked": sum(len((r.get("marks_by_arm") or {}).get(arm, ())) for r in mine)}


def arms(root: Path, settings: dict, baseline: str) -> dict[str, dict]:
    """{arm: what a record needs} for every candidate on a page that has answers."""
    out, decided = {}, _load(Path(root) / "decisions.json", [])
    for p in sorted(Path(root).glob("*/key.json")):
        if not (codes := _load(p.with_name("answers.json"), [])):
            continue
        key = json.loads(p.read_text(encoding="utf-8"))
        got = bab.parse_code(codes[-1]["code"], key)
        share, same = got["answered"] / got["trials"], got.get("same_clip")
        parts = {ANSWERS: {"word": PASS if share >= settings["answered_least"] else NOT_SHOWN, "numbers": {"answered": got["answered"], "cards": got["trials"]},
                           "why": f"{got['answered']} of {got['trials']} cards answered, {settings['answered_least']:.0%} needed"}}
        left = ["how often the model skips words: skipped pieces were drawn again for the page"]
        if same:
            ok = same["answered"] == same["cards"] and same["called_different"] <= settings["same_clip_most"]
            parts[SAME] = {"word": PASS if ok else NOT_SHOWN, "numbers": same,
                           "why": f"{same['called_different']} of {same['cards']} called different, {settings['same_clip_most']} allowed"
                           + (f"; {same['cards'] - same['answered']} not answered" if same["answered"] < same["cards"] else "")}
        else:
            left.append("whether the listener hears a difference where there is none: the page has no same-clip cards")
        first = key["files"].get(baseline)
        for arm, f in key["files"].items():
            if arm == baseline:
                continue
            mine = next((d for d in reversed(decided) if d["arm"] == arm and d["sha256"] == f["sha256"] and d["code"] == codes[-1]["code"]), None)
            n = counted(got["rows"], arm)
            said = f"{n['cards']} cards, read best on {n['read_best']}, mean rating {n['mean_rating']}, {n['characters_marked']} characters marked"
            out[arm] = {"file": {"name": f["name"], "sha256": f["sha256"]}, "voice": f["speaker"], "report": str(p.with_name("answers.json")), "code": codes[-1]["code"],
                        "texts": key["texts_sha256"], "not_tested": left,
                        "against": [{"what": baseline_name(first["sha256"]), "name": first["name"], "sha256": first["sha256"], "voice": first["speaker"]}] if first else [],
                        "parts": {DECISION: {"word": mine["word"], "why": mine["why"], "numbers": n} if mine else
                                  {"word": NOT_SHOWN, "why": f"the owner of the release has not decided. Heard: {said}", "numbers": n}, **parts}}
    return out


def decide(root: Path, heard: dict[str, dict], accept: list[str], reject: list[str], why: str | None, now: dict[str, str]) -> None:
    """Write the owner's decision down. now: {arm: the sha256 of the file that is there now}."""
    if not (accept or reject):
        return
    if not (why or "").strip():
        raise SystemExit("--accept and --reject need --why REASON")
    if both := set(accept) & set(reject):
        raise SystemExit(f"{', '.join(sorted(both))}: accepted and rejected at once")
    p = Path(root) / "decisions.json"
    new = []
    for word, some in ((PASS, accept), (VETO, reject)):
        for arm in some:
            if arm not in heard:
                raise SystemExit(f"nobody has listened to {arm!r}: there are answers for {', '.join(heard) or 'nothing'}")
            if now.get(arm) != heard[arm]["file"]["sha256"]:
                raise SystemExit(f"{arm}: the page played another file ({heard[arm]['file']['sha256'][:12]}) than the one that is there now "
                                 f"({(now.get(arm) or 'none')[:12]}). Build a new page")
            new.append({"arm": arm, "sha256": now[arm], "word": word, "why": why.strip(), "code": heard[arm]["code"], "made": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    _save(p, [*_load(p, []), *new])

# SPDX-License-Identifier: Apache-2.0
"""May this build be published? One row for every file, voice and test, and what is left to do. Records in, table out: nothing is
tested here, and nothing here can turn an open test into a pass.

    pass        the test passed, on this very file, with the rule and the material that are there now
    set aside   the owner of the release set the test, or the part of it that did not pass, aside, and said why
    missing     nobody made the test on this file
    stale       it was made on another file, or the rule or the material has changed since, or nobody can tell because the material
                is not there. For a 4-bit file also: it was not compared with its 8-bit file
    not shown   it was made, and it could not tell
    rejected    it was made, and it refuses the file

Only the first two let a file through.
"""
from __future__ import annotations

import re
from pathlib import Path

from verdicts import EIGHT, NOT_SHOWN, PASS, VETO, stale

TESTS = ("gate", "endings", "languages", "listening")       # in the order to make them: the cheapest answer first, a person last
OWNER = "the owner of the release"
DECISION, SAME = "the owner's decision", "the same-clip cards"     # listened.py's parts
LEAST_REASON = 6                                            # letters or digits: "." and "ok" are no reasons


def decisions(entries: list[dict]) -> list[dict]:
    """[[set_aside]] of recipe.toml. One without a reason is kept, and counts for nothing: the table names it."""
    out = []
    for n, d in enumerate(entries, 1):
        where = f"[[set_aside]] entry {n}"
        tests = [d["test"]] if isinstance(d.get("test"), str) else d.get("test") or []
        if odd := sorted(set(d) - {"test", "part", "voice", "files", "reason"}):
            raise SystemExit(f"{where} has unknown keys: {', '.join(odd)}")
        if not tests or set(tests) - set(TESTS):
            raise SystemExit(f"{where} needs test = one or more of {', '.join(TESTS)}")
        for k, of in (("part", "for the whole test"), ("voice", "for every voice in the file")):
            if not d.get(k):
                raise SystemExit(f'{where} does not say which {k}. Name it, or write {k} = "*" {of}')
        files = d.get("files") or []
        if not files or not all(re.fullmatch(r"[0-9a-f]{12,64}", str(f)) for f in files):
            raise SystemExit(f"{where} needs files = the sha256 of each file it was decided for (at least the first 12 digits)")
        reason = str(d.get("reason") or "").strip()
        reason = reason if sum(c.isalnum() for c in reason) >= LEAST_REASON else ""
        out += [{"test": t, "part": d["part"], "voice": d["voice"], "files": files, "reason": reason} for t in tests]
    return out


def meant(d: dict, test: str, file: str, voice: str) -> bool:
    return d["test"] == test and d["voice"].lower() in ("*", voice.lower()) and any(file.startswith(f) for f in d["files"])


def language_names(gb, talker: Path) -> dict[str, int]:
    """{language name: row} as the file lists them, or {} when it has no list."""
    got = gb._gguf_values(Path(talker), {gb._LANG_NAMES_KEY, gb._LANG_ROWS_KEY})
    return {n.strip().lower(): row for n, row in zip(got.get(gb._LANG_NAMES_KEY, []), got.get(gb._LANG_ROWS_KEY, []))}


def own_result(rec: dict | None) -> str:
    """What a test said that was set aside whole, with every part that did not pass."""
    if not rec:
        return "nobody made this test on this file"
    bad = {w: [k for k, p in rec["parts"].items() if p["word"] == w] for w in (VETO, NOT_SHOWN)}
    return f"its own result: {rec['word']}" + "".join(f"; {'rejected' if w == VETO else w}: {', '.join(some)}" for w, some in bad.items() if some)


def one(f: dict, voice: str, test: str, recs: list[dict], now: dict, decided: list[dict]) -> dict:
    row = {"file": f["file"], "name": f["name"], "sha256": f["sha256"], "voice": voice, "test": test, "tested": None, "notes": [], "aside": [], "open": True,
           "judged": voice.lower() in [v.lower() for v in f["judged"]]}
    mine = [d for d in decided if meant(d, test, f["sha256"], voice)]
    reason = {d["part"]: d["reason"] for d in mine if d["reason"]}
    of = [r for r in recs if r["test"] == test and r["voice"].lower() == voice.lower()]
    rec = next((r for r in of if r["file"]["sha256"] == f["sha256"]), None)
    old = max((r for r in of if r["file"]["sha256"] != f["sha256"] and r["file"]["name"] == f["name"]), key=lambda r: r["made"], default=None)
    seen = rec or old
    row["tested"] = seen and seen["file"]["sha256"]
    if rec and (before := [e for e in rec["earlier"] if e["word"] == VETO]):
        last = before[-1]
        row["notes"].append(f"this test rejected this very file before, on {last['made'][:10]}"
                            + (f", compared with {' and '.join(last['against'])}" if last.get("against") else ""))
    if "*" in reason:
        return {**row, "result": "set aside", "open": False, "aside": [{"part": "the whole test", "reason": reason["*"]}], "notes": [*row["notes"], own_result(rec)]}
    if any(d["part"] == "*" and not d["reason"] for d in mine):
        row["notes"].append("[[set_aside]] names this test without a reason, so it counts for nothing")
    if rec is None:
        if old:
            return {**row, "result": "stale", "notes": [*row["notes"], f"it was made on an older {f['name']}"]}
        return {**row, "result": "missing"}
    why = stale(rec, None, now[test]["rule"], now[test]["material"])
    if f["eight"] and test in ("endings", "languages"):
        eight = [a["sha256"] for a in rec["against"] if a["what"] == EIGHT]
        if not eight:
            why.append("it was not compared with its 8-bit file: run it with --q8")
        elif eight != [f["eight"]]:
            why.append("its 8-bit file is another one now")
    if now[test]["material"] is None:
        row["unread"] = None if why else now[test]["set"]
        why.append(now[test]["unread"])
    if why:
        return {**row, "result": "stale", "notes": [*row["notes"], *why]}
    words = []
    for a in rec["against"]:
        if a["sha256"] == f["sha256"]:
            words.append(NOT_SHOWN)
            row["notes"].append(f"it was compared with itself: {a['what']} was this very file" + (". Set BASELINE_GGUF to v0.0.1" if a["what"] == "v0.0.1" else ""))
    if test == "listening" and SAME not in rec["parts"]:
        row["notes"].append("the page had no same-clip cards, so nobody knows whether the listener hears a difference where there is none")
    alone = not words
    for name, p in rec["parts"].items():
        if p["word"] == PASS:
            continue
        if name in reason:
            row["aside"].append({"part": f"{name} ({p['word']})", "reason": reason[name]})
            continue
        words.append(p["word"])
        without = name in rec["set_aside"] or any(d["part"] == name for d in mine)
        row["notes"].append(f"{name}: {'rejected' if p['word'] == VETO else p['word']}, {p['why']}"
                            + (f". It was set aside without a reason for this file, and {OWNER} has to give one" if without else ""))
    if test == "languages":
        for x in f["languages"]:
            if x not in rec["parts"] and x in reason:
                row["aside"].append({"part": f"{x} (nobody tested it)", "reason": reason[x]})
            elif x not in rec["parts"]:
                words.append("missing")
                row["notes"].append(f"{x}: the file lists it and it has no result")
    if words:
        return {**row, "result": "rejected" if VETO in words else "missing" if "missing" in words else "not shown", "only_decision": alone and test == "listening" and all(
            p["word"] == PASS for k, p in rec["parts"].items() if k != DECISION) and rec["parts"].get(DECISION, {}).get("word") not in (PASS, VETO)}
    return {**row, "result": "set aside" if row["aside"] else "pass", "open": False}


def table(files: list[dict], recs: list[dict], now: dict, decided: list[dict]) -> list[dict]:
    """files: {"file", "name", "sha256", "voices": every voice that the file lists, "judged": the voices that the tests are told to judge,
    "eight": the sha256 of the 8-bit file that it was made from, "languages": every language that it has to have a result for}.
    now: {test: {"rule", "material": hashes, and for a material that is not there None, with "unread": what to say, "set": the setting
    that names it}}."""
    if not files:
        raise SystemExit("there is no file to publish")
    return [one(f, v, t, recs, now, decided) for f in files for v in f["voices"] for t in TESTS]


def show(rows: list[dict]) -> str:
    head = ("file", "voice", "test", "result", "file now", "file tested")
    body = [(r["file"], r["voice"], r["test"], r["result"].upper() if r["open"] else r["result"], r["sha256"][:12], (r["tested"] or "-")[:12]) for r in rows]
    wide = [max(len(x[i]) for x in (head, *body)) for i in range(len(head))]
    line = lambda x: "  ".join(c.ljust(w) for c, w in zip(x, wide)).rstrip()  # noqa: E731
    out = [line(head), line(["-" * w for w in wide])]
    for r, b in zip(rows, body):
        out.append(line(b))
        out += [f"    {n}" for n in r["notes"]]
        out += [f"    set aside by {OWNER}, not passed: {a['part']}. Reason: {a['reason']}" for a in r["aside"]]
    return "\n".join(out)


def to_do(rows: list[dict], rendered: set, paged: set, command) -> list[str]:
    """What is left, in the order to do it. rendered, paged: the sha256 of the files whose short clips, or whose page, are there."""
    out, left = [], [r for r in rows if r["open"]]
    for name in dict.fromkeys(r["unread"] for r in left if r.get("unread")):
        out.append(f"Set {name} to what the tests read. The table cannot say whether it changed")
    which = lambda some: ", ".join(dict.fromkeys(f"{r['file']} with {r['voice']}" for r in some))  # noqa: E731
    refused = lambda r: r["judged"] and r["result"] in ("rejected", "not shown") and not r.get("only_decision")  # noqa: E731
    for r in sorted(filter(refused, left), key=lambda r: r["result"] != "rejected"):
        what = ("refuses this file. Do not publish it: build another one" if r["result"] == "rejected" else
                "could not tell. The table says why: put that right and run it again (docs/commands.md, \"When a test cannot tell\")")
        out.append(f"{r['test']}, {r['file']} with {r['voice']}: the test {what}, or {OWNER} sets it aside with a reason ([[set_aside]] in recipe.toml)")
    if silent := [r for r in left if not r["judged"]]:
        for v in dict.fromkeys(r["voice"] for r in silent):
            out.append(f"The file lists the voice {v}, and the tests are not told to judge it. Add it to [eval].voices, or take it out of [bake].voices and build "
                       f"again, or {OWNER} sets its tests aside with a reason ([[set_aside]] in recipe.toml)")
    run = [r for r in left if r["judged"] and r["result"] in ("missing", "stale") and not r.get("unread")]
    by = {t: [r for r in run if r["test"] == t] for t in TESTS}
    older = any(r["result"] == "stale" for r in run)
    if need := [r for r in (*by["gate"], *by["listening"]) if r["sha256"] not in rendered]:
        out.append(f"{command('render')}    the clips of {which(need)}" + (". It refuses to mix files: move the old eval folder in RECIPE_WORK away first" if older else ""))
    for t in ("gate", "endings", "languages"):
        if by[t]:
            out.append(f"{command(t)}    for {which(by[t])}")
    if some := by["listening"]:
        if need := [r for r in some if r["sha256"] not in paged]:
            out.append(f"{command('pages')}    a listening page for {which(need)}" + (". Move the old pages folder in RECIPE_WORK away first" if older else ""))
        out.append(f"A person listens to every page (page.html in RECIPE_WORK/pages) and copies the code at its end: {command('listened')} --code 'CODE'")
    waits = [r for r in left if r["judged"] and r.get("only_decision")]
    if some or waits:
        out.append(f"{OWNER[0].upper()}{OWNER[1:]} decides on each: {command('listened')} --accept ARM --why 'REASON', or --reject ARM    for {which([*some, *waits])}")
    return [*out, f"{command('ready')}    again"] if left else []

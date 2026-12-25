# SPDX-License-Identifier: Apache-2.0
"""From the recognisers' errors to one word for each language: pass, veto or not shown. Numbers in, words out: no sound, no
model and no file. The numbers of the rule are [languages.rule] in recipe.toml, and `try_rule` refuses numbers that let a
planted loss through.

    pass        on these sentences two recognisers read the build back no worse than the other model by more than the margin
    veto        they read it back worse by more than the margin, or far more of its clips failed, or Mandarin text came back
                spoken as Cantonese (or the other way round)
    not shown   nobody tested it, or a clip with a known answer came out wrong, or the clips differ too much to say

WHAT IS COMPARED. The build and another model read the same sentences in the same voice, from the same starting number. For
each sentence the two errors are subtracted. The mean of these differences has an interval around it (a t interval over the
sentences, one-sided at `confidence`). A pass needs the whole interval under the margin on BOTH recognisers. A veto needs it
over the margin on ONE. So an open result is never a pass.

TWO LOOKS. The first look is 24 sentences with one clip each. Only a language that it leaves open gets 24 more sentences and
a second clip of all 48. At the second look the other model is also compared with itself, first clips against second clips.

A FAILED CLIP has no useful error: it ran on to the limit, or lasts over 2.5 times or under 0.4 times as long as a person's
recording. Failed clips leave the error and are counted instead.

THE KNOWN ANSWERS come first (`known`). They are asked for each language, and if one comes out wrong the language is not
shown, whatever the build did. That also takes a veto away: a check that fails its own trial says nothing.

A 4-BIT FILE is compared twice, with the 8-bit file it was made from and with the untouched base (`two`).
"""
from __future__ import annotations

import functools
import math

RECOGNISERS = ("qwen", "whisper")
PASS, VETO, NOT_SHOWN = "pass", "veto", "not shown"
PEOPLE = "people"                           # whose clips a person's recordings are
READER = "the recogniser that says which Chinese is spoken"


class Missing(Exception):
    """Something that the rule needs was not measured. Never a pass and never a veto."""


# ------------------------------------------------------------------------------------------------------- the statistics
def _continued(a: float, b: float, x: float) -> float:
    tiny, c, d = 1e-30, 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-12:
            break
    return h


def t_below(t: float, df: float) -> float:
    """The share of Student's t distribution under t."""
    x, a, b = df / (df + t * t), df / 2, 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)) \
        if 0 < x < 1 else 0.0
    ib = front * _continued(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _continued(b, a, 1 - x) / b
    return 1 - ib / 2 if t >= 0 else ib / 2


@functools.lru_cache(maxsize=None)
def t_at(share: float, df: float) -> float:
    low, high = 0.0, 1e3
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if t_below(mid, df) < share else (low, mid)
    return (low + high) / 2


def interval(d: list[float], confidence: float) -> dict:
    """The mean of paired differences, and its one-sided lower and upper bounds."""
    n = len(d)
    if n < 2:
        return {"n": n, "mean": d[0] if d else None, "low": -math.inf, "high": math.inf, "half": math.inf}
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = t_at(confidence, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "low": m - h, "high": m + h, "half": h}


# --------------------------------------------------------------------------------------------------------- the clips
class Scores:
    """The clips by model, sentence and take. Asking for a clip that is not there raises Missing, so nothing that was left out
    can average itself away.

    lines   {"id", "language", "look"}
    clips   {"who", "line", "take", "error": {recogniser: share}, "failed": bool, "kana_alone": {recogniser: share or None},
             "cantonese": how sure the third recogniser is that it heard Cantonese, "sound": a hash of the samples}"""

    def __init__(self, lines: list[dict], clips: list[dict], rule: dict):
        self.rule, self.by_language, self.clip_of = rule, {}, {}
        for i in lines:
            self.by_language.setdefault(i["language"], []).append(i)
        for c in clips:
            k = (c["who"], c["line"], c["take"])
            if k in self.clip_of:
                raise ValueError(f"two clips for {k}")
            if set(RECOGNISERS) - set(c["error"]):
                raise Missing(f"{k} was not read by both recognisers")
            self.clip_of[k] = c

    def lines(self, language: str, look: int) -> list[str]:
        out = [i["id"] for i in self.by_language.get(language, []) if i["look"] <= look]
        if not out:
            raise Missing(f"no sentences for {language}")
        return out

    def looks(self, language: str) -> int:
        return max((i["look"] for i in self.by_language.get(language, [])), default=0)

    def takes(self, look: int) -> range:
        return range(self.rule["takes"][look - 1])

    def get(self, who: str, line: str, take: int) -> dict:
        try:
            return self.clip_of[(who, line, take)]
        except KeyError:
            raise Missing(f"{who} {line} clip {take + 1} was not measured") from None

    def failed(self, who: str, language: str, look: int, takes=None) -> int:
        return sum(bool(self.get(who, i, t)["failed"]) for i in self.lines(language, look) for t in takes or self.takes(look))

    def line_error(self, who: str, line: str, takes, recogniser: str) -> float | None:
        """The mean error of a sentence's clips, without the failed ones and the readings that say nothing (`left_out`)."""
        v = [c["error"][recogniser] for c in (self.get(who, line, t) for t in takes)
             if not c["failed"] and not left_out(c, recogniser, self.rule)]
        return sum(v) / len(v) if v else None

    def mean(self, who: str, language: str, look: int, takes, recogniser: str) -> float | None:
        v = [e for i in self.lines(language, look) if (e := self.line_error(who, i, takes, recogniser)) is not None]
        return sum(v) / len(v) if v else None


def left_out(clip: dict, recogniser: str, rule: dict) -> bool:
    """A Japanese sentence that one recogniser wrote in kana alone, with the sentence's own kana in their place, while the other
    read the same clip nearly without error: the spelling differs and not the speech. Every other reading counts, however odd."""
    missing, k = (clip.get("kana_alone") or {}).get(recogniser), rule["kana"]
    return missing is not None and missing <= k["own_missing"] and all(
        clip["error"][r] <= k["other_error"] for r in RECOGNISERS if r != recogniser)


def failure(clip: dict, person_s: float, limit_s: float, frame_s: float, rule: dict) -> str | None:
    """Why a clip failed, or None: the speech against a person's recording of the sentence, and the whole clip against the limit."""
    ratio = clip["speech_s"] / person_s
    if clip["raw_s"] >= limit_s - frame_s:
        return "it ran on to the limit"
    if ratio > rule["too_long"]:
        return f"it lasts {ratio:.1f} times as long as a person's recording"
    if ratio < rule["too_short"]:
        return f"it lasts {ratio:.2f} times as long as a person's recording"
    return None


# --------------------------------------------------------------------------------------------- the known answers
def heard_as(cantonese: float, language: str) -> bool:
    """Was this clip heard as `language`? 0.5 stands for neither, and that is never a yes."""
    return cantonese > 0.5 if language == "cantonese" else cantonese < 0.5


def spoken(t: Scores, language: str, look: int, who: str) -> dict:
    """How many clips are heard as the Chinese that was asked for. Failed clips count too: silence is neither."""
    p = [t.get(who, i, k).get("cantonese") for i in t.lines(language, look) for k in t.takes(look)]
    if None in p:
        raise Missing(f"{who}: {p.count(None)} of {len(p)} {language} clips were not checked for which Chinese is spoken")
    n = sum(heard_as(x, language) for x in p)
    return {"heard": n, "of": len(p), "share": n / len(p)}


def try_reader(t: Scores, base: str, first: str | None) -> tuple[str | None, dict]:
    """May the third recogniser be believed? It has to name the Chinese in people's recordings of both kinds, in the untouched
    base's Mandarin and, when there is a baseline (`first`, v0.0.1), in that one's Cantonese. One answer for every first-look sentence."""
    got, missed = {}, []
    for who, language, need in ((PEOPLE, "mandarin", "reader_people"), (PEOPLE, "cantonese", "reader_people"),
                                (base, "mandarin", "reader_built"), (first, "cantonese", "reader_built")):
        if who is None:
            continue
        p = [t.get(who, i, 0).get("cantonese") for i in t.lines(language, 1)]
        what = f"recordings of people who speak {language}" if who == PEOPLE else f"{language} clips of {'the untouched base' if who == base else 'the baseline'}"
        if None in p:
            raise Missing(f"{READER} did not read {p.count(None)} of {len(p)} {what}")
        n = sum(heard_as(x, language) for x in p)
        got[what] = [n, len(p)]
        if n < t.rule[need] * len(p):
            missed.append(f"{n} of {len(p)} {what}")
    return (f"{READER} named only {' and '.join(missed)}" if missed else None), got


def whole(t: Scores, language: str, who: str) -> list[str]:
    """First-look sentences whose first clip did not fail: what the cut clips are made from."""
    return [i for i in t.lines(language, 1) if not t.get(who, i, 0)["failed"]]


def reads(t: Scores, language: str, who: str, look: int) -> tuple[str | None, dict]:
    """Does the model that the build is compared with read this language itself? If not, being no worse than it means nothing."""
    takes = t.takes(look)
    failed, of = t.failed(who, language, look), len(t.lines(language, look)) * len(takes)
    over = {}
    for r in RECOGNISERS:
        a, b = t.mean(who, language, look, takes, r), t.mean(PEOPLE, language, look, [0], r)
        over[r] = None if None in (a, b) else a - b
    ok = failed <= t.rule["other_failed_most"][look - 1] and all(v is not None and v <= t.rule["other_over_people"]
                                                                for v in over.values())
    return (None if ok else f"it does not read {language} well itself: {failed} of {of} clips failed, error over people's recordings "
            + " and ".join("not scored" if v is None else f"{v:+.3f}" for v in over.values())), {"failed": failed, "of": of, "over_people": over}


def known(t: Scores, language: str, other: str, look: int, controls: dict, name: str) -> tuple[str | None, dict]:
    """The clips with a known answer, in one language. (What came out wrong or None, the numbers.) `controls`:
    "neighbour" {language: {recogniser: mean error of people's recordings held against the next sentence}},
    "cut" {language: [{"whole": errors, "cut": errors}]}, "reader" {"base": whose Mandarin, "first": whose Cantonese or None}."""
    rule, got = t.rule, {}
    # Must pass: a person's recordings. Must fail: the same recordings held against another sentence.
    got["people"] = {r: t.mean(PEOPLE, language, t.looks(language), [0], r) for r in RECOGNISERS}
    if any(v is None or v > rule["people_most"] for v in got["people"].values()):
        return "the recognisers misread people's own recordings, so they cannot score this language", got
    got["neighbour"] = (controls.get("neighbour") or {}).get(language)
    if got["neighbour"] is None:
        raise Missing(f"people's {language} recordings were not held against another sentence")
    if any(v <= rule["people_most"] for v in got["neighbour"].values()):
        return "people's recordings are read as right against another sentence too, so the comparison of the text is broken", got
    # Must pass: the other model's whole clips. Must fail: the same clips with their middle cut out.
    for k in range(1, look + 1):
        why, got["other"] = reads(t, language, other, k)
        if why:
            return f"nothing can be compared with {name}: {why}", got
    if len(whole(t, language, other)) < rule["cut_clips"]:
        return f"{name} has too few whole clips to try the recognisers on", got
    rows = (controls.get("cut") or {}).get(language) or []
    if len(rows) < rule["cut_clips"]:
        raise Missing(f"{len(rows)} of {rule['cut_clips']} cut {language} clips were read")
    got["cut_caught"] = {r: sum(x["cut"][r] > x["whole"][r] for x in rows) for r in RECOGNISERS}
    if any(v < rule["cut_caught"] for v in got["cut_caught"].values()):
        return (f"a recogniser did not hear what was cut out ({' and '.join(map(str, got['cut_caught'].values()))} of "
                f"{len(rows)} caught, {rule['cut_caught']} needed)"), got
    if language in ("mandarin", "cantonese"):
        why, got["which_chinese"] = try_reader(t, controls["reader"]["base"], controls["reader"].get("first"))
        if why:
            return why, got
    return None, got


# -------------------------------------------------------------------------------------------------- one comparison
def differences(t: Scores, language: str, look: int, who: str, other: str, takes=None, other_takes=None) -> dict:
    """`who` against `other` on the same sentences: "no loss", "loss" or "open"."""
    rule = t.rule
    a, b = takes or t.takes(look), other_takes or t.takes(look)
    lines = t.lines(language, look)
    more = t.failed(who, language, look, a) - t.failed(other, language, look, b)
    out = {"lines": len(lines), "more_failed": more}
    good, bad = more <= rule["more_failed_most"][look - 1], more >= rule["more_failed_veto"] * len(lines) * len(a)
    for r in RECOGNISERS:
        pairs = [(t.line_error(who, i, a, r), t.line_error(other, i, b, r)) for i in lines]
        out[r] = i = interval([x - y for x, y in pairs if x is not None and y is not None], rule["confidence"])
        good &= i["high"] < rule["margin"] and i["n"] >= rule["least_scored"] * len(lines)
        bad |= i["low"] > rule["margin"]
    return {**out, "found": "loss" if bad else "no loss" if good else "open"}


def drift(t: Scores, language: str, look: int, other: str) -> dict:
    """The other model against itself, first clips against second clips. One clip a sentence has nothing to compare."""
    if len(t.takes(look)) < 2:
        return {"found": None, "wide": False}
    d = differences(t, language, look, other, other, takes=[0], other_takes=[1])
    # Single clips differ twice as much as the means of two, which the verdict compares.
    half = max(d[r]["half"] for r in RECOGNISERS) / math.sqrt(2)
    return {"found": d["found"], "half": half, "wide": half > t.rule["margin"]}


def compare(t: Scores, language: str, who: str, other: str, look: int, controls: dict, name: str) -> dict:
    """The word that one comparison gives at one look. "more": would more sentences help? "spread_only": is the spread of the
    clips all that keeps it open?"""
    out = {"look": look, "more": False, "spread_only": False}
    wrong, out["known"] = known(t, language, other, look, controls, name)
    if wrong:
        return {**out, "word": NOT_SHOWN, "why": wrong}
    rule, d, own = t.rule, differences(t, language, look, who, other), drift(t, language, look, other)
    out.update(numbers=d, itself=own)
    if own["found"] == "loss":
        return {**out, "word": NOT_SHOWN, "why": f"{name} reads as changed against itself"}
    if who == other:
        return {**out, "word": NOT_SHOWN, "why": f"{name} was compared with itself"}
    # Another file can make the same sound: a build that only got a row for one more language does, in all its other languages.
    same = all(t.get(who, i, k).get("sound") is not None and t.get(who, i, k)["sound"] == t.get(other, i, k).get("sound")
               for i in t.lines(language, look) for k in t.takes(look))
    s = spoken(t, language, look, who) if language in ("mandarin", "cantonese") else None
    if s:
        out["spoken"] = s
        if s["share"] <= rule["spoken_veto"]:
            return {**out, "word": VETO, "why": f"{language} text is not spoken as {language}: {s['heard']} of {s['of']} clips are heard as it"}
    if d["found"] == "loss":
        worse = [f"it is read back worse than {name} by more than {rule['margin']}"] if any(d[r]["low"] > rule["margin"] for r in RECOGNISERS) else []
        return {**out, "word": VETO, "why": " and ".join(worse + ([f"{d['more_failed']} more of its clips failed than of {name}'s"]
                                                                  if d["more_failed"] > 0 or not worse else []))}
    few = [f"only {d[r]['n']} of {d['lines']} sentences could be scored with {r}" for r in RECOGNISERS
           if d[r]["n"] < rule["least_scored"] * d["lines"]]
    failed = [f"{d['more_failed']} more of its clips failed than of {name}'s, and {rule['more_failed_most'][look - 1]} are allowed"] \
        if d["more_failed"] > rule["more_failed_most"][look - 1] else []
    if d["found"] == "open" or own["wide"]:
        spread = [f"the loss may be under or over {rule['margin']}"] if any(d[r]["high"] >= rule["margin"] for r in RECOGNISERS) else \
            [f"{name} differs too much from itself"] if own["wide"] else []
        return {**out, "word": NOT_SHOWN, "why": ", and ".join(few + spread + failed), "more": True, "spread_only": not few and not failed}
    if s and s["share"] < rule["spoken_pass"]:
        return {**out, "word": NOT_SHOWN, "why": f"only {s['heard']} of {s['of']} clips are heard as {language}"}
    if same:
        return {**out, "word": PASS, "why": f"the same sound as {name}, sample for sample"}
    return {**out, "word": PASS, "why": f"read back no worse than {name} by more than {rule['margin']}"}


# ------------------------------------------------------------------------------------------- one language of a file
def second_look(t: Scores, language: str, who: str, others: dict[str, str], controls: dict) -> bool:
    """Does the first look leave this language open, and would more sentences help? `others` {its name in words: its clips}."""
    if t.looks(language) < 2:
        return False
    rows = [compare(t, language, who, other, 1, controls, name) for name, other in others.items()]
    return any(r["more"] for r in rows) and all(r["word"] != VETO for r in rows)


def two(eight: dict, base: dict) -> str:
    """The word for a 4-bit file, from its two comparisons."""
    if VETO in (eight["word"], base["word"]):
        return VETO
    return PASS if eight["word"] == PASS and (base["word"] == PASS or base["spread_only"]) else NOT_SHOWN


def one_language(t: Scores, language: str, who: str, others: dict[str, str], controls: dict) -> dict:
    """The answer for one language of one file. `others`: one model, or, for a 4-bit file, first the 8-bit file that it was made
    from and then the model that this one is compared with."""
    try:
        look = 2 if second_look(t, language, who, others, controls) else 1
        rows = {name: compare(t, language, who, other, look, controls, name) for name, other in others.items()}
    except Missing as e:
        return {"word": NOT_SHOWN, "why": f"not measured: {e}", "unmeasured": True}
    if len(rows) == 1:
        (r,) = rows.values()
        return {"word": r["word"], "why": r["why"], "look": look, "against": rows}
    word = two(*rows.values())
    return {"word": word, "why": "; ".join(f"against {n}: {r['word']}, {r['why']}" for n, r in rows.items()), "look": look, "against": rows}


def failed_in_all(t: Scores, languages: list[str], who: str, eight: str, base: str) -> dict:
    """A 4-bit file as a whole: how many of its first clips failed, and how many of its 8-bit file's, over the languages that
    the base reads. A few failed clips in every language are under each language's own limit."""
    a = b = of = 0
    left = []
    for x in languages:
        try:
            if reads(t, x, base, 1)[0] is None:
                a, b, of = a + t.failed(who, x, 1), b + t.failed(eight, x, 1), of + len(t.lines(x, 1))
        except Missing:
            left.append(x)
    return {"its_own": a, "its_8_bit_file": b, "of": of, "not_measured": left, "over": a - b > t.rule["more_failed_in_all"]}


def for_the_file(answers: dict[str, dict], count: dict | None, most: int) -> dict[str, dict]:
    """The answers of a 4-bit file after `failed_in_all`: over the limit every language is a veto, and while a language is not
    measured no language passes."""
    if not count:
        return answers
    if count["over"] and not count["not_measured"]:
        why = f"{count['its_own'] - count['its_8_bit_file']} more of its first clips failed than of its 8-bit file's over all languages, and {most} are allowed"
        return {k: {**v, "word": VETO, "why": f"{why}. {v['why']}"} for k, v in answers.items()}
    if count["not_measured"]:
        why = f"the failed clips over all languages are not counted yet: {', '.join(count['not_measured'])} not measured"
        return {k: {**v, "word": NOT_SHOWN, "why": f"{why}. {v['why']}"} if v["word"] == PASS else v for k, v in answers.items()}
    return answers


# ----------------------------------------------------------------------------------------------- the rule on trial
def _made_up(rule: dict, *, loss: float = 0.0, spread: float = 0.0, failed: int = 0, as_asked: float = 1.0, people: float = 0.03,
             cut: int = 8, reader: float = 1.0, language: str = "mandarin") -> tuple[Scores, dict]:
    """A first look with made-up errors. The build has the other model's errors in another order, plus `loss` (more on one half
    of the sentences and less on the other by `spread`). `as_asked` of its clips are heard as the Chinese that was asked for,
    and `reader` of the clips whose Chinese is known are named right."""
    n, k = rule["lines"], rule["cut_clips"]
    usual = [(0.0, 0.05, 0.0, 0.1)[i % 4] for i in range(n)]
    lines, clips = [], []

    def clip(who, x, i, error, right, failed=False):
        clips.append({"who": who, "line": f"{x}-{i}", "take": 0, "failed": failed, "error": dict.fromkeys(RECOGNISERS, error),
                      "cantonese": float((x == "cantonese") == right), "sound": f"{who} {x} {i}"})
    for x in ("mandarin", "cantonese"):
        for i in range(n):
            lines.append({"id": f"{x}-{i}", "language": x, "look": 1})
            clip(PEOPLE, x, i, people, i < round(reader * n))
            clip("other", x, i, usual[i], True)
            if x == language:
                clip("build", x, i, usual[(i + 1) % n] + loss + (spread if i % 2 else -spread), i < round(as_asked * n), i < failed)
    controls = {"neighbour": {language: dict.fromkeys(RECOGNISERS, 0.95)}, "reader": {"base": "other", "first": "other"},
                "cut": {language: [{"whole": dict.fromkeys(RECOGNISERS, 0.0), "cut": dict.fromkeys(RECOGNISERS, 0.2 if i < cut * k / 8 else 0.0)}
                                   for i in range(k)]}}
    return Scores(lines, clips, rule), controls


TRIALS = (  # what is made up, the settings of _made_up, and the word that must come out
    ("a build that lost nothing", {}, (PASS,)),
    ("a build that lost 0.12 of every sentence", {"loss": 0.12}, (VETO,)),
    ("a build that lost exactly the margin", {"loss": 0.05}, (NOT_SHOWN, VETO)),
    ("a build that lost 0.04, with much spread", {"loss": 0.04, "spread": 0.1}, (NOT_SHOWN,)),
    ("a build that lost 0.06, with much spread", {"loss": 0.06, "spread": 0.1}, (NOT_SHOWN,)),
    ("one clip in three failed", {"failed": 8}, (VETO,)),
    ("one clip in six failed", {"failed": 4}, (NOT_SHOWN,)),
    ("Mandarin spoken as Cantonese, every word right", {"as_asked": 0.0}, (VETO,)),
    ("one Mandarin clip in four spoken as Cantonese", {"as_asked": 0.75}, (NOT_SHOWN,)),
    ("Cantonese spoken as Mandarin, every word right", {"as_asked": 0.0, "language": "cantonese"}, (VETO,)),
    ("people's recordings misread, and a build that lost 0.12", {"people": 0.3, "loss": 0.12}, (NOT_SHOWN,)),
    ("half the cut clips not heard as cut, and a build that lost 0.12", {"cut": 4, "loss": 0.12}, (NOT_SHOWN,)),
    (f"one answer in four wrong from {READER}", {"reader": 0.75}, (NOT_SHOWN,)),
)


def try_rule(rule: dict) -> list[str]:
    """The rule, with the numbers it was given, on made-up errors whose answer is known. What came out wrong, in words."""
    wrong = []
    for what, settings, want in TRIALS:
        t, controls = _made_up(rule, **settings)
        got = one_language(t, settings.get("language", "mandarin"), "build", {"the other model": "other"}, controls)["word"]
        if got not in want:
            wrong.append(f"{what}: {got}, and it must be {' or '.join(want)}")
    return wrong


def check_rule(rule: dict) -> None:
    """Refuse settings that are not whole, or that let a planted fault through."""
    need = {"margin", "confidence", "lines", "takes", "people_most", "other_over_people", "other_failed_most", "more_failed_most",
            "more_failed_veto", "more_failed_in_all", "least_scored", "cut_clips", "cut_caught", "cut_share", "spoken_pass",
            "spoken_veto", "reader_people", "reader_built", "too_long", "too_short", "limit_times", "kana"}
    if gone := sorted(need - set(rule)):
        raise SystemExit(f"[languages.rule] in recipe.toml leaves out {', '.join(gone)}")
    if wrong := try_rule(rule):
        raise SystemExit("[languages.rule] in recipe.toml does not pass its own trial, so nothing is judged by it:\n  " + "\n  ".join(wrong))

# SPDX-License-Identifier: Apache-2.0
"""Every language before a release: `recipe.py languages` from the sentences to the records, on made-up models.

    python src/test_language_check.py                 all of it, two to five minutes
    python src/test_language_check.py Rule Names      only those classes

No card, no download and nobody's sentences: every one here was made up for this test. The models and the recognisers are
stand-ins, and the rest is the real code. A stand-in model writes sound in which every word or character is a tone of its own
loudness, and a stand-in recogniser reads the words back from the sound. So a word that is not in the sound is not heard, and
cutting a clip really takes words out of it.

Every rule has a planted fault that it has to catch.
"""
from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import math
import shutil
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import language_check as lc  # noqa: E402
import language_lines as ll  # noqa: E402
import language_rule as lr  # noqa: E402
import language_text as lt  # noqa: E402
import recipe  # noqa: E402
import row_clips  # noqa: E402
import verdicts  # noqa: E402

CONFIG = recipe.tomllib.loads((ROOT / "recipe.toml").read_text(encoding="utf-8"))
SETTINGS = {**CONFIG["languages"], "min_free_mib": 0}
RULE = SETTINGS["rule"]
VOICE, FIRST_VOICE = "my_voice", CONFIG["eval"]["baseline_speaker"]
BASE_LIST = {n: 2050 + i for i, n in enumerate(lt.BASE_NAMES.values())}
RATE, UNIT_S = 8000, 0.4

SAYINGS = {
    "english": ("{} {} {}", ["the old captain", "my patient neighbour", "a young painter", "the quiet baker", "her clever sister", "our tall teacher"],
                ["often walks along the river", "slowly repairs broken wooden chairs", "happily waters the garden flowers"], ["before breakfast", "after the rain", "with great care"]),
    "mandarin": ("{}{}{}。", ["我的老师", "他们的朋友", "这位医生", "那个孩子", "年轻的画家", "很老的船长"],
                 ["在安静的公园里", "在图书馆门口", "在雨后的花园"], ["慢慢地散步", "认真地看书", "画着远方的云"]),
    "cantonese": ("{}{}{}。", ["我嘅老師", "佢哋嘅朋友", "呢位醫生", "嗰個細路", "後生嘅畫家", "好老嘅船長"],
                  ["喺安靜嘅公園度", "喺圖書館門口", "喺落完雨嘅花園"], ["慢慢咁散步", "好認真咁睇書", "畫緊遠處嘅雲"]),
    "japanese": ("{}{}{}。", ["私の先生は", "近所の友達は", "若い画家は", "年老いた船長は", "静かな医者は", "隣の子供は"],
                 ["静かな公園で", "図書館の前で", "雨の後の庭で"], ["ゆっくり歩きます", "本を読んでいます", "遠くの雲を描きます"]),
}


def sentences(language: str, n: int = 48) -> list[str]:
    form, *parts = SAYINGS[language]
    return [form.format(*x) for x in itertools.product(*parts)][:n]


# ---------------------------------------------------------------------------------------------------- the stand-ins
def speak(n_units: int, drop=(), cantonese: bool = False, tail: int = 0, unit_s: float = UNIT_S) -> np.ndarray:
    """Tone i of a sentence stands for its word i. Mandarin and Cantonese have another pitch."""
    n, out = int(RATE * unit_s), []
    for i in range(n_units):
        if i not in drop:
            wave = np.where((np.arange(n) // (4 if cantonese else 8)) % 2, 1.0, -1.0)
            out.append(wave * (0.2 + 0.01 * i))
    y = np.concatenate(out) if out else np.zeros(0)
    return np.concatenate([y, y[-tail:]]).astype(np.float32) if tail and len(y) else y.astype(np.float32)


def listen(path: str, unit_s: float = UNIT_S) -> tuple[list[int], float]:
    """Which words are in the sound, and how sure one is that it is Cantonese."""
    y, _ = sf.read(path, dtype="float32")
    if not len(y) or np.abs(y).max() < 0.1:
        return [], 0.5
    step = np.rint((np.abs(y) - 0.2) / 0.01).astype(int)
    n = int(RATE * unit_s)
    said = [i for i in range(step.max() + 1) if (step == i).sum() >= 0.6 * n]
    turns = np.mean(np.diff(np.sign(y)) != 0)
    return said, 1.0 if turns > 3 / 16 else 0.0


class World:
    """What each made-up model does. `models`: file name -> {"names": its list, "drops": f(language, line number, take) -> the
    words that it leaves out, "spoken": f(name) -> the Chinese it speaks, "silent": f(language, line number, take)}."""

    def __init__(self):
        self.models, self.deaf, self.namer, self.calls, self.stop_after = {}, {}, None, [], None


def usual(language, i, take):
    """Any model leaves out a word now and then."""
    return (3,) if (i + 2 * take) % 6 == 0 else ()


class StandIn(lc.Machine):
    """The real Machine and the real parts, with made-up models behind them."""

    def __init__(self, out: Path, world: World):
        super().__init__(out)
        self.world = world

    def lists(self, talker, sha):
        m = self.world.models[Path(talker).name]
        return m["names"], m.get("voices", [VOICE])

    def _child(self, part, job, hidden=False):
        world, lines = self.world, {json.loads(x)["id"]: json.loads(x) for x in (self.out / "lines.jsonl").read_text(encoding="utf-8").splitlines()}
        job = json.loads(json.dumps(job))
        world.calls.append((part, len(job["clips"])))
        number = {k: i for i, k in enumerate(lines)}

        def words(path, recogniser=None):
            x = lines[Path(path).stem.rpartition("-")[0] if Path(path).stem not in lines else Path(path).stem]
            said, _ = listen(path)
            if world.deaf.get(recogniser) == "cuts" and "cut" in Path(path).parts:
                said, _ = listen(str(self.out / "clips" / Path(path).parent.name / f"{x['id']}-0.flac"))
            unit = lt.units(x["text"], x["language"])
            if world.deaf.get(recogniser) == x["language"] and "people" in Path(path).parts:
                said = said[: len(said) // 2]
            return (" " if lt.LANGUAGES[x["language"]].words else "").join(unit[i] for i in said if i < len(unit))

        if part == "render":
            talker, = Path(job["folder"]).glob("*.gguf")
            real = Path(talker.read_text(encoding="utf-8").split()[0])
            m = world.models[real.name]

            class Model:
                _log = None

                def __init__(self, *a, **k):
                    pass

                def _render_serve(self, texts, start, seed):
                    x = next(v for v in lines.values() if v["text"] == texts[0])
                    take = next(t for t in range(2) if lc.seed_of(x["id"], t, SETTINGS["seed_word"]) == seed)
                    world.calls.append(("clip", real.name, x["id"], take, start[start.index("-l") + 1]))
                    if world.stop_after is not None:
                        world.stop_after -= 1
                        if world.stop_after < 0:
                            raise KeyboardInterrupt
                    if m.get("silent", lambda *a: False)(x["language"], number[x["id"]], take):
                        raise RuntimeError(lc.SILENT)
                    spoken = m.get("spoken", lambda name, language: language)(start[start.index("-l") + 1], x["language"])
                    tail = 1 + int(ll.sha(f"{real.name}{seed}")[:4], 16) % 700
                    return [speak(len(lt.units(x["text"], x["language"])), m.get("drops", usual)(x["language"], number[x["id"]], take),
                                  spoken == "cantonese", tail)], RATE

                def close(self):
                    pass
            gb = types.ModuleType("gguf_backend")
            gb.require, gb.GGUFModel = lambda: None, Model
            gb.model_languages, gb.language_code = lambda folder: m["names"], lambda name, folder: name
            with mock.patch.dict(sys.modules, {"gguf_backend": gb}):
                lc.part_render(job)
        elif part == "qwen":
            asr = types.SimpleNamespace(transcribe=lambda paths, language: [types.SimpleNamespace(text=words(p, "qwen")) for p in paths])
            steps = types.ModuleType("steps")
            steps._asr = lambda device: asr
            with mock.patch.dict(sys.modules, {"steps": steps}):
                lc.part_qwen(job)
        elif part == "whisper":
            lc._read_all(job, lambda paths, language: [words(p, "whisper") for p in paths])
        else:
            assert hidden, "SenseVoice has to run without the card"
            with open(job["to"], "a", encoding="utf-8") as fh:
                for c in job["clips"]:
                    sure = listen(c["path"])[1]
                    fh.write(json.dumps({"key": c["key"], "sound": row_clips.sha_file(c["path"]), "heard": "",
                                         "cantonese": world.namer(c["key"], sure) if world.namer else sure}) + "\n")


def silent(fn, *a, **k):
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            return fn(*a, **k), said.getvalue()
        except SystemExit as e:
            raise SystemExit(f"{said.getvalue()}\n{e}") from None


class Case(unittest.TestCase):
    def refused(self, words: str, fn, *a, **k) -> str:
        with self.assertRaises(SystemExit) as e:
            silent(fn, *a, **k)
        self.assertIn(words, str(e.exception))
        return str(e.exception)


# ------------------------------------------------------------------------------------------------------- the comparison
class Text(Case):
    def test_what_cannot_be_heard_is_no_error(self):
        for language, a, b in (("english", "Don't wait, please!", "dont wait please"), ("french", "l’eau est là", "L'eau est là."),
                               ("mandarin", "她在圖書館。", "他在图书馆"), ("japanese", "カメラを買う。", "かめらを 買う"),
                               ("korean", "오늘 날씨가 좋다.", "오늘날씨가좋다"), ("russian", "Её ёлка", "ее елка"), ("cantonese", "俾佢啊", "畀佢呀")):
            self.assertEqual(lt.error(a, b, language), 0.0, language)

    def test_what_can_be_heard_is_one(self):
        for language, a, b, want in (("english", "the old man sat down", "the old man sat", 0.2), ("french", "il a bu", "il a bû", 1 / 3),
                                     ("japanese", "本を読む", "本を飲む", 0.25), ("mandarin", "他看书", "他看", 1 / 3), ("english", "yes", "no no no no", 1.0)):
            self.assertAlmostEqual(lt.error(a, b, language), want, msg=language)

    def test_a_sentence_with_a_number_or_a_foreign_name_stays_out(self):
        for language, text in (("english", "She is 20 years old"), ("english", "twenty people came"), ("german", "Es sind zwanzig Leute"),
                               ("japanese", "Parisへ行く"), ("mandarin", "三个人来了"), ("korean", "세 명이 왔다"), ("english", "half (or more) of it"), ("english", "...")):
            self.assertIsNotNone(lt.refuse(text, language), text)
        for language in SAYINGS:
            self.assertEqual([lt.refuse(x, language) for x in sentences(language)], [None] * 48)

    def test_kana_alone_is_left_out_only_when_the_other_recogniser_heard_the_sentence(self):
        text, kana = "本を読んでいます", "ほんをよんでいます"
        self.assertEqual(lt.kana_alone(text, kana, "japanese"), 0.0)
        self.assertIsNone(lt.kana_alone(text, text, "japanese"))
        self.assertIsNone(lt.kana_alone("他看书", "たた", "mandarin"))
        self.assertGreater(lt.kana_alone(text, "さかなをたべましたか", "japanese"), RULE["kana"]["own_missing"])
        self.assertEqual(lt.kana_alone(text, kana * 3, "japanese"), 1.0, "its own kana are all there, and so is much that nobody wrote")
        clip = {"kana_alone": {"whisper": 0.0}, "error": {"qwen": 0.0, "whisper": 0.4}}
        self.assertTrue(lr.left_out(clip, "whisper", RULE))
        self.assertFalse(lr.left_out(clip, "qwen", RULE))
        self.assertFalse(lr.left_out({**clip, "error": {"qwen": 0.3, "whisper": 0.4}}, "whisper", RULE), "the other one misread it too")
        self.assertFalse(lr.left_out({**clip, "kana_alone": {"whisper": 0.5}}, "whisper", RULE), "half of its own kana are gone")


# --------------------------------------------------------------------------------------------------------------- the rule
class Rule(Case):
    def test_the_numbers_of_recipe_toml_pass_their_own_trial(self):
        self.assertEqual(lr.try_rule(RULE), [])

    def test_a_number_that_lets_a_planted_fault_through_is_refused(self):
        for change in ({"margin": 0.2}, {"margin": 0.01}, {"confidence": 0.5}, {"spoken_veto": -1.0, "spoken_pass": 0.0}, {"people_most": 0.5}, {"cut_caught": 0},
                       {"reader_people": 0.5, "reader_built": 0.5}, {"more_failed_veto": 0.9}, {"more_failed_most": [8, 8], "more_failed_veto": 0.9}):
            self.refused("does not pass its own trial", lr.check_rule, {**RULE, **change})
        self.refused("leaves out margin", lr.check_rule, {k: v for k, v in RULE.items() if k != "margin"})

    def test_the_interval_is_students(self):
        # From printed tables of the t distribution: 97.5 % at 23 and at 47 degrees of freedom.
        self.assertAlmostEqual(lr.t_at(0.975, 23), 2.0687, 4)
        self.assertAlmostEqual(lr.t_at(0.975, 47), 2.0117, 4)
        got = lr.interval([0.0, 0.1, 0.2, 0.3], 0.975)
        self.assertAlmostEqual(got["mean"], 0.15)
        self.assertAlmostEqual(got["half"], 3.1824 * 0.129099 / 2, 4)
        self.assertEqual(lr.interval([0.1], 0.975)["high"], math.inf)

    def answer(self, controls=None, **made_up):
        t, c = lr._made_up(RULE, **made_up)
        return lr.one_language(t, made_up.get("language", "mandarin"), "build", {"the base": "other"}, controls or c)

    def test_a_missing_clip_is_never_a_pass(self):
        t, c = lr._made_up(RULE)
        self.assertEqual(lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)["word"], lr.PASS)
        for who, line in (("build", "mandarin-7"), ("other", "mandarin-7"), (lr.PEOPLE, "mandarin-7"), (lr.PEOPLE, "cantonese-3")):
            some = copy.copy(t)
            some.clip_of = {k: v for k, v in t.clip_of.items() if k[:2] != (who, line)}
            got = lr.one_language(some, "mandarin", "build", {"the base": "other"}, c)
            self.assertEqual((got["word"], got.get("unmeasured")), (lr.NOT_SHOWN, True), who)
        self.assertEqual(lr.one_language(t, "german", "build", {"the base": "other"}, c)["word"], lr.NOT_SHOWN)

    def test_a_clip_that_nobody_asked_about_its_chinese_is_never_a_pass(self):
        t, c = lr._made_up(RULE)
        t.clip_of[("build", "mandarin-7", 0)]["cantonese"] = None
        got = lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)
        self.assertEqual((got["word"], got.get("unmeasured")), (lr.NOT_SHOWN, True))
        self.assertIn("1 of 24 mandarin clips were not checked", got["why"])
        t, c = lr._made_up(RULE)
        t.clip_of[(lr.PEOPLE, "cantonese-7", 0)]["cantonese"] = None
        got = lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)
        self.assertEqual((got["word"], got.get("unmeasured")), (lr.NOT_SHOWN, True))
        self.assertIn("did not read 1 of 24 recordings of people who speak cantonese", got["why"])

    def test_sentences_that_could_not_be_scored(self):
        t, c = lr._made_up(RULE)
        for i in range(8):                              # what one recogniser wrote of them says nothing, and the other heard them well
            t.clip_of[("build", f"mandarin-{i}", 0)].update(error={"qwen": 0.0, "whisper": 0.4}, kana_alone={"whisper": 0.0})
        got = lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)
        self.assertEqual((got["word"], got["against"]["the base"]["numbers"]["whisper"]["n"]), (lr.NOT_SHOWN, 16))
        self.assertIn("only 16 of 24 sentences could be scored with whisper", got["why"])

    def test_a_base_whose_own_clips_fail(self):
        t, c = lr._made_up(RULE, loss=0.12)
        for i in range(4):
            t.clip_of[("other", f"mandarin-{i}", 0)]["failed"] = True
        got = lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)
        self.assertEqual(got["word"], lr.NOT_SHOWN)
        self.assertIn("it does not read mandarin well itself: 4 of 24 clips failed", got["why"])

    def test_a_base_that_differs_from_itself(self):
        """Two clips of 48 sentences. The build's errors are the base's own, so only the base can be what is wrong."""
        def word(first, second):
            lines = [{"id": str(i), "language": "english", "look": 1 + i // 24} for i in range(48)]
            both = lambda e: dict.fromkeys(lr.RECOGNISERS, e)  # noqa: E731
            clips = [{"who": lr.PEOPLE, "line": x["id"], "take": 0, "failed": False, "error": both(0.0)} for x in lines]
            clips += [{"who": who, "line": x["id"], "take": k, "failed": False, "sound": f"{who}{x['id']}{k}", "error": both((first, second)[k](int(x["id"])))}
                      for who in ("build", "other") for x in lines for k in (0, 1)]
            c = {"neighbour": {"english": both(0.9)}, "cut": {"english": [{"whole": both(0.0), "cut": both(0.2)}] * 8}, "reader": {"base": "other", "first": None}}
            r = lr.compare(lr.Scores(lines, clips, RULE), "english", "build", "other", 2, c, "the base")
            return r["word"], r["why"]
        never = lambda i: 0.0  # noqa: E731
        self.assertEqual(word(never, never)[0], lr.PASS)
        self.assertEqual(word(lambda i: 0.04 if i < 24 else 0.14, never), (lr.NOT_SHOWN, "the base reads as changed against itself"))
        self.assertEqual(word(lambda i: float(i in (0, 26, 34, 42)), never), (lr.NOT_SHOWN, "the base differs too much from itself"))

    def test_a_failed_clip_counts_as_failed_and_not_as_an_error_too(self):
        t, c = lr._made_up(RULE, failed=1)
        t.clip_of[("build", "mandarin-0", 0)]["error"] = dict.fromkeys(lr.RECOGNISERS, 1.0)
        got = lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)
        n = got["against"]["the base"]["numbers"]
        self.assertEqual((got["word"], n["more_failed"], n["qwen"]["n"]), (lr.PASS, 1, 23))

    def test_a_check_that_fails_its_trial_gives_no_veto_either(self):
        self.assertEqual(self.answer(loss=0.12)["word"], lr.VETO)
        _, c = lr._made_up(RULE)
        for broken in ({**c, "neighbour": {"mandarin": {"qwen": 0.9, "whisper": 0.1}}}, {**c, "neighbour": {}}, {**c, "cut": {}}):
            self.assertEqual(self.answer(controls=broken, loss=0.12)["word"], lr.NOT_SHOWN)

    def test_a_build_that_is_the_base_itself_shows_nothing(self):
        t, c = lr._made_up(RULE)
        got = lr.one_language(t, "mandarin", "other", {"the base": "other"}, c)
        self.assertEqual((got["word"], got["why"]), (lr.NOT_SHOWN, "the base was compared with itself"))

    def test_another_file_with_the_same_sound_passes_and_says_so(self):
        t, c = lr._made_up(RULE)
        for i in t.lines("mandarin", 1):
            t.clip_of[("build", i, 0)] = dict(t.clip_of[("other", i, 0)])
        got = lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)
        self.assertEqual((got["word"], got["why"]), (lr.PASS, "the same sound as the base, sample for sample"))
        t.clip_of[("build", t.lines("mandarin", 1)[0], 0)]["sound"] = "another"
        self.assertIn("read back no worse", lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)["why"])
        # the same sound does not help where the known answers come out wrong
        self.assertEqual(lr.one_language(t, "mandarin", "build", {"the base": "other"}, {**c, "cut": {}})["word"], lr.NOT_SHOWN)

    def test_one_recogniser_is_enough_for_a_veto_and_not_for_a_pass(self):
        t, c = lr._made_up(RULE)
        for i in t.lines("mandarin", 1):
            t.clip_of[("build", i, 0)]["error"]["whisper"] += 0.12
        self.assertEqual(lr.one_language(t, "mandarin", "build", {"the base": "other"}, c)["word"], lr.VETO)

    def test_the_two_comparisons_of_a_4_bit_file(self):
        yes, no, open_ = ({"word": w, "spread_only": s} for w, s in ((lr.PASS, False), (lr.VETO, False), (lr.NOT_SHOWN, True)))
        shut = {"word": lr.NOT_SHOWN, "spread_only": False}
        self.assertEqual([lr.two(*x) for x in ((yes, yes), (yes, open_), (yes, shut), (open_, yes), (yes, no), (no, yes))],
                         [lr.PASS, lr.PASS, lr.NOT_SHOWN, lr.NOT_SHOWN, lr.VETO, lr.VETO])

    def test_failed_clips_are_also_counted_over_all_languages(self):
        fine = {"english": {"word": lr.PASS, "why": "x"}, "german": {"word": lr.NOT_SHOWN, "why": "y"}}
        count = {"its_own": 8, "its_8_bit_file": 1, "of": 240, "not_measured": [], "over": True}
        self.assertEqual({a["word"] for a in lr.for_the_file(fine, count, 5).values()}, {lr.VETO})
        self.assertEqual(lr.for_the_file(fine, {**count, "over": False}, 5), fine)
        held = lr.for_the_file(fine, {**count, "not_measured": ["german"]}, 5)
        self.assertEqual({a["word"] for a in held.values()}, {lr.NOT_SHOWN})

    def test_a_clip_that_one_recogniser_has_not_read_is_missing(self):
        lines = [{"id": "a", "language": "english", "look": 1, "text": "the old man sat", "person_speech_s": 2.0}]
        clips = [{"key": "w/a-0", "who": "w", "line": "a", "take": 0, "raw_s": 2.2, "speech_s": 2.0, "sound": "x"}]
        both = {r: {"people/a": "the old man sat", "w/a-0": "the old man"} for r in lr.RECOGNISERS}
        t, _, _ = lc.score(lines, clips, both, {}, {"english": 9.0}, RULE)
        self.assertEqual(t.get("w", "a", 0)["error"], {"qwen": 0.25, "whisper": 0.25})
        t, _, _ = lc.score(lines, clips, {**both, "whisper": {}}, {}, {"english": 9.0}, RULE)
        self.assertRaises(lr.Missing, t.get, "w", "a", 0)
        self.assertRaises(lr.Missing, t.get, lr.PEOPLE, "a", 0)

    def test_when_a_clip_failed(self):
        clip = lambda raw, speech: lr.failure({"raw_s": raw, "speech_s": speech}, 4.0, 30.0, 0.08, RULE)  # noqa: E731
        self.assertIsNone(clip(5.0, 4.4))
        self.assertIn("limit", clip(29.95, 5.0))
        self.assertIn("times as long", clip(12.0, 10.4))
        self.assertIn("times as long", clip(2.0, 1.5))


# ------------------------------------------------------------------------------------------------------------- the names
class Names(Case):
    MEANT = SETTINGS["meant"]

    def test_a_build_with_its_own_mandarin_is_asked_by_that_name(self):
        ask, left = lc.asked({**BASE_LIST, "cmn": 2087, "mandarin": 2087}, self.MEANT)
        self.assertEqual((ask["mandarin"], ask["cantonese"], ask["german"], left), ("cmn", "chinese", "german", {}))

    def test_a_build_without_one_is_asked_as_the_base_is(self):
        ask, left = lc.asked(BASE_LIST, self.MEANT)
        self.assertEqual((ask["mandarin"], ask["cantonese"], left), ("chinese", "chinese", {}))
        ask, _ = lc.asked(BASE_LIST, {})                                # where `chinese` still is Mandarin
        self.assertEqual((ask["mandarin"], "cantonese" in ask), ("chinese", False))

    def test_a_language_that_nobody_can_test_is_named(self):
        ask, left = lc.asked({k: v for k, v in BASE_LIST.items() if k != "russian"} | {"thai": 2099, "yue": 2098, "wu": 2050 + 2}, self.MEANT)
        self.assertIn("does not say which language", left["thai"])
        self.assertIn("does not list it", left["russian"])
        self.assertIn("second row for cantonese", left["yue"])
        self.assertEqual(ask["japanese"], "japanese")                   # `wu` lies on japanese's row here
        _, left = lc.asked({"chinese": 1, "english": 1}, {})
        self.assertIn("has to settle it", left["chinese or english"])

    def test_a_file_without_a_list_takes_the_bases(self):
        self.assertEqual(set(lc.asked({}, {})[0]), set(lt.BASE_NAMES))

    def test_a_meaning_that_is_no_language_is_refused(self):
        self.refused("use one of", lc.asked, {"chinese": 1}, {"chinese": "klingon"})


# --------------------------------------------------------------------------------------------------------- the sentences
def person(text: str, language: str) -> bytes:
    f = io.BytesIO()
    y = speak(len(lt.units(text, language)), (), language == "cantonese")
    sf.write(f, y, RATE, format="WAV", subtype="PCM_16")
    return f.getvalue()


def fleurs(root: Path, languages=SAYINGS, n: int = 48) -> Path:
    """A folder in the layout of google/fleurs. Its samples count at 16,000 a second."""
    for x in languages:
        d = root / "data" / lt.LANGUAGES[x].fleurs
        (d / "audio").mkdir(parents=True)
        rows, extra = [], ["It has 20 words"] if x == "english" else []
        with tarfile.open(d / "audio" / "dev.tar.gz", "w:gz") as tar:
            for i, text in enumerate(sentences(x, n) + extra):
                wav = person(text, x)
                info = tarfile.TarInfo(f"dev/{x}{i}.wav")
                info.size = len(wav)
                tar.addfile(info, io.BytesIO(wav))
                samples = round(sf.info(io.BytesIO(wav)).duration * ll.RATE)
                rows.append("\t".join([str(i), f"{x}{i}.wav", text, text.lower(), "-", str(samples), "FEMALE"]))
        (d / "dev.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


WINDOWS = {**SETTINGS["sentences"], "person_s": [[2.0, 12.0]], "lines": RULE["lines"]}


class Lines(Case):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()) if hasattr(self, "enterContext") else self._tmp())

    def _tmp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        return t.name

    def test_the_same_download_gives_the_same_list(self):
        got = [silent(ll.prepare, self.tmp / out, WINDOWS, fleurs(self.tmp / src, ["english", "mandarin"]))[0] for out, src in (("a", "x"), ("b", "y"))]
        self.assertEqual(got[0]["sha256"], got[1]["sha256"])
        self.assertEqual((got[0]["languages"]["english"]["looks"], got[0]["languages"]["german"]["looks"]), (2, 0))
        self.assertIn("no data/de_de/dev.tsv", got[0]["languages"]["german"]["why"])
        self.assertEqual(got[0]["languages"]["english"]["left_out"], {"it has a number": 1})
        again, _ = silent(ll.prepare, self.tmp / "a", WINDOWS, self.tmp / "x")
        self.assertEqual(again, got[0])
        other, _ = silent(ll.prepare, self.tmp / "a", {**WINDOWS, "order_word": "another"}, self.tmp / "x")
        self.assertNotEqual(other["sha256"], got[0]["sha256"], "another word, another list, in the same folder too")

    def test_one_look_and_none(self):
        got, _ = silent(ll.prepare, self.tmp / "a", WINDOWS, fleurs(self.tmp / "x", ["english"], 30))
        self.assertEqual((got["languages"]["english"]["chosen"], got["languages"]["english"]["looks"]), (24, 1))
        chosen = {x["text"] for x in ll.load(self.tmp / "a")[0]}
        self.assertTrue(chosen - set(sentences("english", 24)), "not simply the first ones of the file")
        got, _ = silent(ll.prepare, self.tmp / "b", WINDOWS, fleurs(self.tmp / "y", ["english"], 20))
        self.assertEqual((got["languages"]["english"]["looks"], got["languages"]["english"]["why"]), (0, "20 fitting sentences, and 24 are needed"))

    def test_your_own_file(self):
        rows = []
        for i, text in enumerate(sentences("japanese", 30) + ["Parisへ行く"]):
            (self.tmp / f"{i}.wav").write_bytes(person(text, "japanese"))
            rows.append({"language": "japanese", "text": text, "audio": f"{i}.wav"})
        rows.append({"language": "japanese", "text": "公園で本を読みます", "audio": "gone.wav"})
        f = self.tmp / "own.jsonl"
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        got, said = silent(ll.prepare, self.tmp / "a", WINDOWS, None, f)
        self.assertEqual((got["languages"]["japanese"]["looks"], got["source"]["what"]), (1, "your own sentences"))
        self.assertIn("line 31 (japanese) stays out: it has letters of another script", said)
        self.assertIn("line 32 (japanese) stays out: no recording at", said)
        f.write_text('{"language": "klingon", "text": "x", "audio": "0.wav"}\n', encoding="utf-8")
        self.refused("'klingon' is not a language", ll.prepare, self.tmp / "b", WINDOWS, None, f)
        f.write_text('{"text": "x"}\n', encoding="utf-8")
        self.refused("own.jsonl:1", ll.prepare, self.tmp / "b", WINDOWS, None, f)

    def test_what_is_refused(self):
        self.refused("inside this repository", ll.prepare, ROOT / "languages", WINDOWS, self.tmp)
        self.refused("none of FLEURS' languages", ll.prepare, self.tmp / "a", WINDOWS, self.tmp)
        d = fleurs(self.tmp / "x", ["english"])
        silent(ll.prepare, self.tmp / "a", WINDOWS, d)
        f = self.tmp / "a" / "lines.jsonl"
        f.write_text(f.read_text(encoding="utf-8").replace("captain", "sailor"), encoding="utf-8")
        self.refused("is not the list that lines.json names", ll.load, self.tmp / "a")
        self.refused("has no whole list", ll.load, self.tmp / "nothing")
        (d / "data/en_us/audio/dev.tar.gz").unlink()
        self.refused("is the download whole?", ll.prepare, self.tmp / "b", WINDOWS, d)


# --------------------------------------------------------------------------------------------------------- the whole run
def lost(language, *others, words=3):
    """A model that leaves words out of every sentence of a language."""
    return lambda x, i, take: tuple(range(2, 2 + words)) if x in (language, *others) else usual(x, i + 1, take)


def fine(x, i, take):
    return usual(x, i + 1, take)


def says(name, language):
    """What this recipe's voice speaks for a name: `chinese` is Cantonese."""
    return {"chinese": "cantonese", "cmn": "mandarin"}.get(name, language)


class Whole(Case):
    @classmethod
    def setUpClass(cls):
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.root = Path(t.name)
        cls.fleurs = fleurs(cls.root / "fleurs")
        silent(ll.prepare, cls.root / "ready", WINDOWS, cls.fleurs)
        try:
            (cls.root / "a link").symlink_to(cls.fleurs)
            cls.can_link = True
        except OSError:
            cls.can_link = False

    def setUp(self):
        self.tmp = self.root / self.id().rsplit(".", 1)[1]
        self.tmp.mkdir()
        self.out, self.world = self.tmp / "work" / "languages", World()
        shutil.copytree(self.root / "ready", self.out)
        self.file("base.gguf", BASE_LIST, drops=usual)
        self.file("first.gguf", BASE_LIST, drops=usual, spoken=says, voices=[FIRST_VOICE])
        self.file("good.gguf", {**BASE_LIST, "cmn": 2087}, drops=fine, spoken=says)
        self.file("small.gguf", {**BASE_LIST, "cmn": 2087}, drops=lambda x, i, t: usual(x, i + 2, t), spoken=says)

    def file(self, name, names, content="", **does):
        """A model file that a link can stand for: its text names the made-up model."""
        p = self.tmp / name
        p.write_text(f"{p.as_posix()} {content}", encoding="utf-8")
        self.world.models[name] = {"names": names, **does}

    def check(self, *files, first=True, **settings):
        tests = [{"file": f, "talker": str(self.tmp / f), "voice": VOICE, "made_from": str(self.tmp / m) if m else None}
                 for f, m in (x if isinstance(x, tuple) else (x, None) for x in files)]
        with self.links():
            c = lc.Check(self.out, tests, {VOICE: str(self.tmp / "base.gguf")}, {"talker": str(self.tmp / "first.gguf"), "voice": FIRST_VOICE} if first else None,
                         {**SETTINGS, **settings}, StandIn(self.out, self.world))
            return c.go()

    def links(self):
        """The real folder of links, or copies on a system that does not let this user make a link."""
        def copies(machine, talker, sha):
            d = machine.out / "models" / sha[:12]
            d.mkdir(parents=True, exist_ok=True)
            (d / "qwen-talker-x.gguf").write_bytes(Path(talker).read_bytes())
            return d
        return contextlib.nullcontext() if self.can_link else mock.patch.object(lc.Machine, "folder", copies)

    def words(self, *files, **k):
        res, said = silent(self.check, *files, **k)
        self.said = said
        return [{x: a["word"] for x, a in t["languages"].items()} for t in res["tests"]], res

    ALL = ("mandarin", "english", "japanese", "cantonese")

    def test_a_good_build_passes_where_there_are_sentences_and_nowhere_else(self):
        (got,), res = self.words("good.gguf")
        self.assertEqual({x for x, w in got.items() if w == lr.PASS}, set(self.ALL))
        self.assertEqual({w for x, w in got.items() if x not in self.ALL}, {lr.NOT_SHOWN})
        self.assertEqual(set(got), set(lt.LANGUAGES), "every language of the file has a word")
        self.assertIn("no sentences", res["tests"][0]["languages"]["german"]["why"])
        text = (self.out / "result.json").read_text(encoding="utf-8")
        self.assertFalse(any(s in text for x in self.ALL for s in sentences(x)), "a result holds no sentence")

    def test_a_name_that_nobody_explained_has_a_word_too(self):
        self.file("more.gguf", {**BASE_LIST, "cmn": 2087, "thai": 2099}, drops=fine, spoken=says)
        (got,), res = self.words("more.gguf")
        self.assertEqual((got["thai"], got["english"]), (lr.NOT_SHOWN, lr.PASS))
        self.assertIn("does not say which language", res["tests"][0]["languages"]["thai"]["why"])

    def test_a_build_that_lost_its_mandarin_is_rejected_for_it_and_only_there(self):
        self.file("lost.gguf", BASE_LIST, drops=fine, spoken=says)      # `chinese` is Cantonese, and it has no name for Mandarin
        (got,), res = self.words("lost.gguf")
        self.assertEqual((got["mandarin"], got["english"], got["cantonese"]), (lr.VETO, lr.PASS, lr.PASS))
        why = res["tests"][0]["languages"]["mandarin"]["why"]
        self.assertIn("not spoken as mandarin: 0 of 24", why)
        self.assertIn("no name of its own for Mandarin", why)

    def test_a_build_that_lost_words_is_rejected_for_that_language(self):
        self.file("lost.gguf", {**BASE_LIST, "cmn": 2087}, drops=lost("japanese"), spoken=says)
        (got,), _ = self.words("lost.gguf")
        self.assertEqual({x: got[x] for x in self.ALL}, {"mandarin": lr.PASS, "english": lr.PASS, "japanese": lr.VETO, "cantonese": lr.PASS})

    def test_an_open_language_gets_more_sentences(self):
        self.file("near.gguf", {**BASE_LIST, "cmn": 2087}, spoken=says, drops=lambda x, i, t: (1, 2) if x == "japanese" and i % 3 == 0 else usual(x, i + 1, t))
        (got,), res = self.words("near.gguf")
        self.assertEqual(res["tests"][0]["languages"]["japanese"]["look"], 2)
        self.assertEqual(res["tests"][0]["languages"]["english"]["look"], 1)
        n = res["tests"][0]["languages"]["japanese"]["against"][lc.BASE]["numbers"]
        self.assertEqual((n["lines"], n["qwen"]["n"]), (48, 48))

    def test_clips_that_failed(self):
        self.file("mute.gguf", {**BASE_LIST, "cmn": 2087}, drops=fine, spoken=says, silent=lambda x, i, t: x == "english" and i % 3 == 0)
        (got,), res = self.words("mute.gguf")
        self.assertEqual((got["english"], got["japanese"]), (lr.VETO, lr.PASS))
        self.assertIn("8 more of its clips failed", res["tests"][0]["languages"]["english"]["why"])

    def test_a_4_bit_file_that_fails_a_little_everywhere(self):
        # Two clips of each language: every language alone allows that.
        self.file("small.gguf", {**BASE_LIST, "cmn": 2087}, drops=fine, spoken=says, silent=lambda x, i, t: x != "cantonese" and i % 48 in (3, 9))
        (eight, four), res = self.words("good.gguf", ("small.gguf", "good.gguf"))
        self.assertEqual(({eight[x] for x in self.ALL}, {four[x] for x in self.ALL}), ({lr.PASS}, {lr.VETO}))
        self.assertIn("6 more of its first clips failed", res["tests"][1]["languages"]["english"]["why"])
        (alone,), _ = self.words("small.gguf")
        self.assertEqual({alone[x] for x in self.ALL}, {lr.PASS}, "without its 8-bit file each language stands alone")

    def test_the_4_bit_file_is_held_against_its_8_bit_file_too(self):
        self.file("small.gguf", {**BASE_LIST, "cmn": 2087}, drops=lost("english", words=2), spoken=says)
        (eight, four), res = self.words("good.gguf", ("small.gguf", "good.gguf"))
        self.assertEqual((eight["english"], four["english"], four["japanese"]), (lr.PASS, lr.VETO, lr.PASS))
        self.assertEqual(list(res["tests"][1]["languages"]["japanese"]["against"]), [lc.EIGHT, lc.BASE])
        self.assertEqual([a["name"] for a in res["tests"][1]["against"]], ["good.gguf", "base.gguf", "first.gguf"])

    def test_a_file_that_is_compared_with_itself_shows_nothing(self):
        both = {"names": BASE_LIST, "voices": [VOICE, FIRST_VOICE], "drops": usual, "spoken": says}
        self.world.models.update({"good.gguf": both, "first.gguf": both})
        for n in ("good.gguf", "first.gguf"):               # one file in two places, in two of its voices
            (self.tmp / n).write_text(f"{(self.tmp / 'good.gguf').as_posix()} same", encoding="utf-8")
        (got,), res = self.words("good.gguf")
        self.assertEqual((got["cantonese"], got["english"]), (lr.NOT_SHOWN, lr.PASS))
        self.assertIn(f"{verdicts.OWN}, which it is compared with, is this very file", res["tests"][0]["languages"]["cantonese"]["why"])

    def test_without_the_first_release_cantonese_is_not_shown(self):
        (got,), res = self.words("good.gguf", first=False)
        self.assertEqual((got["cantonese"], got["mandarin"]), (lr.NOT_SHOWN, lr.PASS))
        self.assertIn("BASELINE_GGUF", res["tests"][0]["languages"]["cantonese"]["why"])
        self.assertFalse(any(c[0] == "clip" and c[4] == "chinese" and c[1] == "good.gguf" for c in self.world.calls))

    # The clips with a known answer. Each fault is planted beside a build that is bad: no verdict, so no veto either.
    def test_a_recogniser_that_does_not_hear_the_cut(self):
        self.file("lost.gguf", {**BASE_LIST, "cmn": 2087}, drops=lost("english"), spoken=says)
        self.world.deaf = {"whisper": "cuts"}
        (got,), _ = self.words("lost.gguf")
        self.assertEqual({got[x] for x in self.ALL}, {lr.NOT_SHOWN})
        self.assertIn("did not hear what was cut out", self.said)
        self.assertFalse(any(c[:2] == ("clip", "lost.gguf") for c in self.world.calls), "nothing is rendered that cannot be judged")

    def test_a_recogniser_that_cannot_read_people(self):
        self.world.deaf = {"qwen": "japanese"}
        (got,), res = self.words("good.gguf")
        self.assertEqual((got["japanese"], got["english"]), (lr.NOT_SHOWN, lr.PASS))
        self.assertIn("misread people's own recordings", res["tests"][0]["languages"]["japanese"]["why"])

    def test_a_third_recogniser_that_hears_mandarin_everywhere(self):
        self.file("lost.gguf", BASE_LIST, drops=fine, spoken=says)
        self.world.namer = lambda key, sure: 0.0
        (got,), res = self.words("lost.gguf")
        self.assertEqual((got["mandarin"], got["cantonese"], got["english"]), (lr.NOT_SHOWN, lr.NOT_SHOWN, lr.PASS))
        self.assertIn("named only 0 of 24 recordings of people who speak cantonese", res["tests"][0]["languages"]["mandarin"]["why"])

    def test_a_base_that_does_not_speak_the_language(self):
        self.file("base.gguf", BASE_LIST, drops=lost("english"))
        (got,), res = self.words("good.gguf")
        self.assertEqual((got["english"], got["japanese"]), (lr.NOT_SHOWN, lr.PASS))
        self.assertIn("does not read english well itself", res["tests"][0]["languages"]["english"]["why"])

    # What belongs to what.
    def test_a_stopped_run_goes_on_where_it_was(self):
        self.world.stop_after = 40
        with self.assertRaises(KeyboardInterrupt):
            silent(self.check, "good.gguf")
        self.world.stop_after, before = None, sum(c[0] == "clip" for c in self.world.calls)
        (got,), _ = self.words("good.gguf")
        clips = [c[1:4] for c in self.world.calls if c[0] == "clip"]
        self.assertEqual(len(clips), len(set(clips)) + 1, "only the clip that was cut off is made twice")
        self.assertEqual((before, got["english"]), (41, lr.PASS))
        self.world.calls.clear()
        self.words("good.gguf")
        self.assertEqual(self.world.calls, [], "a finished run is only scored again")

    def test_another_file_under_the_same_name_is_rendered_again(self):
        self.words("good.gguf")
        self.file("good.gguf", BASE_LIST, "retrained", drops=lost("english"), spoken=says)
        self.world.calls.clear()
        (got,), _ = self.words("good.gguf")
        self.assertEqual(got["english"], lr.VETO)
        self.assertEqual({c[1] for c in self.world.calls if c[0] == "clip"}, {"good.gguf"}, "the base's clips are still the base's")

    def test_a_clip_that_was_swapped_is_made_and_read_again(self):
        self.words("good.gguf")
        who, = [d for d in (self.out / "clips").iterdir() if d.name.startswith(lc.sha_big(self.tmp / "good.gguf")[:12])]
        a, b = sorted(who.glob("en-*.flac"))[:2]
        a.write_bytes(b.read_bytes())
        self.world.calls.clear()
        self.words("good.gguf")
        self.assertEqual([c[2] for c in self.world.calls if c[0] == "clip"], [a.stem.rpartition("-")[0]])
        self.assertEqual([c for c in self.world.calls if c[0] in lr.RECOGNISERS], [], "the clip is the same as before, and so is what was read of it")

    def test_another_sound_is_read_again(self):
        self.words("good.gguf")
        who, = [d for d in (self.out / "clips").iterdir() if d.name.startswith(lc.sha_big(self.tmp / "good.gguf")[:12])]
        a, b = sorted(who.glob("en-*.flac"))[:2]
        a.write_bytes(b.read_bytes())
        rec = json.loads(a.with_suffix(".json").read_text(encoding="utf-8"))
        a.with_suffix(".json").write_text(json.dumps({**rec, "sound": row_clips.sha_file(a)}), encoding="utf-8")
        self.world.calls.clear()
        self.words("good.gguf")
        self.assertEqual(self.world.calls, [("qwen", 1), ("whisper", 1)], "what was heard belongs to the sound that it was heard in")

    def test_a_part_gets_the_card_only_when_it_needs_it(self):
        import card_memory
        started, asked, m = [], [], lc.Machine(self.out, min_free_mib=8000)
        run = lambda cmd, env: started.append((cmd[2], (env or {}).get("CUDA_VISIBLE_DEVICES", "the card"))) or types.SimpleNamespace(returncode=len(started) // 3)  # noqa: E731
        with mock.patch.object(lc.subprocess, "run", run), mock.patch.object(card_memory, "check_floor", lambda mib, name: asked.append((mib, name))):
            m.qwen([], self.out / "x.jsonl")
            m.sensevoice([], self.out / "x.jsonl")
            self.refused("whisper stopped with exit 1", m.whisper, [], self.out / "x.jsonl")
        self.assertEqual(started, [("qwen", "the card"), ("sensevoice", ""), ("whisper", "the card")])
        self.assertEqual(asked, [(8000, "[languages].min_free_mib")] * 2)

    def test_a_clip_that_was_asked_for_otherwise_is_made_again(self):
        self.words("good.gguf")
        made = sum(c[0] == "clip" for c in self.world.calls)
        self.world.calls.clear()
        self.words("good.gguf", rule={**RULE, "limit_times": 4})
        self.assertEqual(sum(c[0] == "clip" for c in self.world.calls), made, "another limit, other clips")

    def test_a_file_that_changes_during_the_run(self):
        real = StandIn.render

        def late(machine, model, jobs):
            if model["what"] == "good.gguf":
                self.file("good.gguf", {**BASE_LIST, "cmn": 2087}, "retrained", drops=fine, spoken=says)
            real(machine, model, jobs)
        with mock.patch.object(StandIn, "render", late):
            self.refused("clips of good.gguf were not rendered", self.check, "good.gguf")

    def test_what_is_refused(self):
        self.refused("there is no model file", self.check, "nothing.gguf")
        self.world.models["good.gguf"]["voices"] = ["another"]
        self.refused("has no voice 'my_voice'", self.check, "good.gguf")
        self.refused("does not pass its own trial", self.check, "good.gguf", rule={**RULE, "margin": 0.2})


# ----------------------------------------------------------------------------------------------- the stage and the records
class Stage(Whole):
    """recipe.py languages itself. Only the last program that it starts runs in this process, with the stand-in in it."""

    def recipe(self, **paths):
        r = recipe.Recipe(ROOT / "recipe.toml", False)
        r.paths = {"work": str(self.tmp / "work"), "store": str(self.tmp / "store"), "fleurs": str(self.fleurs), "base_voice_gguf": str(self.tmp / "base.gguf"),
                   "baseline_gguf": str(self.tmp / "first.gguf"), **paths}
        r.cfg["languages"] = {**SETTINGS, "sentences": {k: v for k, v in WINDOWS.items() if k != "lines"}}
        r.cfg["eval"] = {**r.cfg["eval"], "voices": [VOICE]}
        r.run = lambda stage, cmd: self.program(r, [str(c) for c in cmd])
        return r

    def program(self, r, cmd):
        world, main = self.world, {"language_lines.py": ll.main, "language_check.py": lc.main}[Path(cmd[1]).name]
        with mock.patch.object(sys, "argv", cmd[1:]), mock.patch.object(lc, "Machine", lambda out, **k: StandIn(out, world)), \
                self.links():
            self.assertEqual(main(), 0)

    def stage(self, *files, q8=None, **paths):
        r = self.recipe(**paths)
        with mock.patch.object(verdicts, "FIRST_SHA256", lc.sha_big(self.tmp / "first.gguf")), \
                mock.patch.object(recipe, "tensor_types", lambda p: {8, 2} if p.name == "small.gguf" else {8}):      # these are no real files
            return silent(recipe.stage_languages, r, [self.tmp / f for f in files] or None, self.tmp / q8 if q8 else None)[1]

    def records(self):
        return {(x["file"]["name"], x["voice"]): x for x in verdicts.read_all(self.tmp / "work" / "records")}

    def test_the_records(self):
        said = self.stage("good.gguf", "small.gguf", q8="good.gguf")
        self.assertIn("NOT SHOWN, which is not a pass", said)
        got = self.records()
        self.assertEqual(set(got), {("good.gguf", VOICE), ("small.gguf", VOICE)})
        x, four = got["good.gguf", VOICE], got["small.gguf", VOICE]
        self.assertEqual((x["test"], x["word"], x["file"]["sha256"]), ("languages", verdicts.NOT_SHOWN, lc.sha_big(self.tmp / "good.gguf")))
        self.assertEqual(set(x["parts"]), set(lt.LANGUAGES))
        self.assertEqual(x["languages"], [n for n in lt.LANGUAGES if n in self.ALL])
        self.assertEqual([a["what"] for a in four["against"]], [lc.EIGHT, lc.BASE, verdicts.FIRST])
        r = self.recipe()
        self.assertEqual(verdicts.stale(x, lc.sha_big(self.tmp / "good.gguf"), recipe.rule_of(r, "languages")["sha256"], recipe.material_of(r, "languages")["sha256"]), [])
        r.cfg["languages"]["rule"] = {**RULE, "margin": 0.04}
        self.assertEqual(verdicts.stale(x, "0" * 64, recipe.rule_of(r, "languages")["sha256"]), ["the file is another one now", "the rule is another one now"])
        text = "".join(p.read_text(encoding="utf-8") for p in (self.tmp / "work/records").rglob("*.json"))
        self.assertFalse(any(s in text for n in self.ALL for s in sentences(n)), "a record holds no sentence")

    def test_a_veto_is_written_down_and_then_ends_in_an_error(self):
        self.file("lost.gguf", BASE_LIST, drops=fine, spoken=says)
        self.refused("languages rejects lost.gguf, my_voice: mandarin. ", self.stage, "lost.gguf")
        x = self.records()["lost.gguf", VOICE]
        self.assertEqual((x["word"], x["parts"]["mandarin"]["word"], x["parts"]["english"]["word"]), (verdicts.VETO, verdicts.VETO, verdicts.PASS))

    def test_a_rejection_says_what_is_left(self):
        def file(name, **words):
            return {"file": name, "voice": "v", "languages": {x: {"word": words.get(x, verdicts.PASS)} for x in lt.LANGUAGES}}
        veto, open_ = verdicts.VETO, verdicts.NOT_SHOWN
        small = file("the 4-bit file", japanese=veto, portuguese=veto, italian=open_)
        said = recipe.rejection([file("the 8-bit file"), small])
        for x in ("languages rejects the 4-bit file, v: japanese, portuguese. ", "Not rejected: the 8-bit file, v. It passed in every language. ",
                  "For japanese use the 8-bit file, v. ", "For portuguese use the 8-bit file, v. ", "Mandarin and Cantonese are not affected: every file passed. ",
                  "docs/other-languages.md"):
            self.assertIn(x, said)
        page = (ROOT / "docs" / "other-languages.md").read_text(encoding="utf-8")
        self.assertIn("### " + said.split('"')[1] + "\n", page)
        # Nothing is called safe that was not shown, or that is lost too.
        said = recipe.rejection([file("the 8-bit file", cantonese=open_, japanese=veto), small])
        self.assertIn("rejects the 8-bit file, v: japanese; the 4-bit file, v: japanese, portuguese. For portuguese use the 8-bit file, v. Mandarin is not affected", said)
        self.assertNotIn("Not rejected", said)
        said = recipe.rejection([file("the 8-bit file", italian=open_), file("the 4-bit file", mandarin=veto, cantonese=veto)])
        self.assertNotIn("not affected", said)
        self.assertRegex(said, "It passed in mandarin, english, .*, and this is not shown: italian")

    def test_what_is_missing_is_named(self):
        self.refused("set FLEURS_ROOT", self.stage, "good.gguf", fleurs="")
        self.refused("no model file at", self.stage, "gone.gguf")
        self.refused("no model file at", self.stage)
        self.assertIn("BASELINE_GGUF is not set", self.stage("good.gguf", baseline_gguf=""))
        r = self.recipe()
        r.cfg["languages"]["rule"] = {**RULE, "spoken_veto": -1.0, "spoken_pass": 0.0}
        r.run = lambda *a: self.fail("nothing may start before the rule has passed its own trial")
        self.refused("does not pass its own trial", recipe.stage_languages, r, [self.tmp / "good.gguf"])


for _name in [n for n in dir(Whole) if n.startswith("test_") and n not in vars(Stage)]:
    setattr(Stage, _name, None)                         # Stage only borrows Whole's models


class Records(Case):
    PART = {"word": "pass", "why": "x", "numbers": {}}

    def write(self, tmp, **k):
        a = {"test": "gate", "file": {"name": "a.gguf", "sha256": "a" * 64}, "voice": "v", "parts": {"one": self.PART}, "languages": ["cantonese"],
             "material": {"what": "lines", "sha256": "b" * 64}, "rule": {"settings": {}, "sha256": "c" * 64}, "report": "r", "recipe_commit": "d", **k}
        return json.loads(verdicts.write(tmp, **a).read_text(encoding="utf-8"))

    def test_one_word(self):
        p, v, n = ({**self.PART, "word": w} for w in verdicts.WORDS)
        for parts, aside, want in (({"a": p, "b": p}, {}, "pass"), ({"a": p, "b": n}, {}, "not shown"), ({"a": n, "b": v}, {}, "veto"),
                                   ({"a": p, "b": v}, {"b": "I heard it"}, "pass"), ({"b": v}, {"b": "I heard it"}, "not shown"), ({}, {}, "not shown")):
            self.assertEqual(verdicts.word_over(parts, aside), want)

    def test_a_record_that_is_not_whole_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as t:
            rec = self.write(Path(t), set_aside={"one": None})
            self.assertEqual((rec["word"], rec["parts"]["one"]["word"]), ("not shown", "pass"))
            p = verdicts.path_of(Path(t), "gate", "a" * 64, "v")
            for change, words in (({"word": "pass"}, "says 'pass'"), ({"form": 2}, "form 1"), ({"material": {}}, "no sha256 for its material"),
                                  ({"parts": {"one": {"word": "fine", "why": ""}}}, "part without a word"), ({"set_aside": {"two": "x"}}, "no part for: two")):
                p.write_text(json.dumps({**rec, **change}), encoding="utf-8")
                self.assertIn(p.name, self.refused(words, verdicts.read_all, Path(t)))
            p.write_text(json.dumps({k: v for k, v in rec.items() if k != "earlier"}), encoding="utf-8")
            self.refused("leaves out earlier", verdicts.read_all, Path(t))
            p.write_text("{", encoding="utf-8")
            self.refused("not whole JSON", verdicts.read_all, Path(t))

    def test_a_test_that_was_made_again_until_it_passed_says_so(self):
        with tempfile.TemporaryDirectory() as t:
            self.write(Path(t), parts={"one": {**self.PART, "word": "veto"}})
            self.write(Path(t), parts={"one": {**self.PART, "word": "veto"}})
            rec = self.write(Path(t), rule={"settings": {}, "sha256": "e" * 64})
            self.assertEqual([(x["word"], x["rule"]) for x in rec["earlier"]], [("veto", "c" * 64)])
            rec = self.write(Path(t), rule={"settings": {}, "sha256": "e" * 64}, against=[{"what": "v0.0.1", "name": "f", "sha256": "f" * 64, "voice": "v"}])
            self.assertEqual([x["word"] for x in rec["earlier"]], ["veto", "pass"], "compared with another file is another test")

    def test_the_rules_hash_does_not_change_with_the_line_ends(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "x.py").write_bytes(b"a\nb\n")
            one = verdicts.rule_sha({"m": 1}, Path(t) / "x.py")
            (Path(t) / "x.py").write_bytes(b"a\r\nb\r\n")
            self.assertEqual(one, verdicts.rule_sha({"m": 1}, Path(t) / "x.py"))
            self.assertNotEqual(one, verdicts.rule_sha({"m": 2}, Path(t) / "x.py"))
            (Path(t) / "x.py").write_bytes(b"a\nc\n")
            self.assertNotEqual(one, verdicts.rule_sha({"m": 1}, Path(t) / "x.py"))

    def test_the_gate_writes_the_same_form(self):
        with tempfile.TemporaryDirectory() as t:
            r = recipe.Recipe(ROOT / "recipe.toml", False)
            r.paths = {"work": t, "store": t}
            voice, first = r.cfg["eval"]["voices"][0], r.cfg["eval"]["baseline_name"]
            for arm, c in ((voice, "a"), (first, "f")):
                p = Path(t) / "eval/short" / arm / "run.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"talker": f"{c}.gguf", "talker_md5": "x", "lines_sha256": "b" * 64}), encoding="utf-8")
            for x in (mock.patch.object(recipe, "baseline", lambda r: {"name": "f.gguf", "sha256": "f" * 64}), mock.patch.object(verdicts, "FIRST_SHA256", "f" * 64)):
                x.start()
                self.addCleanup(x.stop)
            dest = Path(t) / "gate.json"
            tests = {"A1_edges": {"lead": {}}, "A2_length_bars": {"run": False}, "A4_cer": {"vetoed": False}, "A7_liveliness": {"vetoed": True}, "A8_skipped": {"vetoed": False}}
            dest.write_text(json.dumps({"tests": tests}), encoding="utf-8")
            self.refused("run `recipe.py render` again", recipe.record_gate, r, voice, dest)
            for arm, c in ((voice, "a"), (first, "f")):
                p = Path(t) / "eval/short" / arm / "run.json"
                p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "talker_sha256": c * 64}), encoding="utf-8")
            recipe.record_gate(r, voice, dest)
            x, = verdicts.read_all(Path(t) / "records")
            self.assertEqual((x["test"], x["word"], x["parts"]["A7_liveliness"]["word"], x["set_aside"]), ("gate", "pass", "veto", {"A7_liveliness": None}))
            self.assertEqual([a["what"] for a in x["against"]], [verdicts.FIRST])
            self.assertEqual((x["file"]["sha256"], sorted(x["parts"])), ("a" * 64, ["A4_cer", "A7_liveliness", "A8_skipped"]))
            tests["A8_skipped"]["vetoed"] = True
            dest.write_text(json.dumps({"tests": tests}), encoding="utf-8")
            recipe.record_gate(r, voice, dest)
            x, = verdicts.read_all(Path(t) / "records")
            self.assertEqual((x["word"], [e["word"] for e in x["earlier"]]), ("veto", ["pass"]))


class BaseVoice(Case):
    def test_only_the_voice_is_written_and_only_into_the_copy(self):
        try:
            import torch
            from safetensors.torch import load_file, save_file
        except ImportError:
            self.skipTest("torch and safetensors are not here")
        import base_voice as bv
        with tempfile.TemporaryDirectory() as t:
            base, mine, seen = Path(t) / "base", Path(t) / "mine", {}
            for d, fill in ((base, 2.0), (mine, 1.0)):
                (d / "speech_tokenizer").mkdir(parents=True)
                save_file({"other.weight": torch.full((2,), fill), bv.KEY: torch.full((3072, 8), fill, dtype=torch.bfloat16)}, str(d / "model.safetensors"))
                (d / "config.json").write_text(json.dumps({"tts_model_size": "1b7", "tts_model_type": "base", "talker_config": {}}), encoding="utf-8")
            before = lc.sha_big(base / "model.safetensors")

            def convert(folder, key):
                seen["weights"], seen["config"] = load_file(str(folder / "model.safetensors")), json.loads((folder / "config.json").read_text(encoding="utf-8"))
                out = Path(t) / key
                out.mkdir(exist_ok=True)
                (out / f"qwen-talker-{key}.gguf").write_text("x", encoding="utf-8")
                seen["n"] = seen.get("n", 0) + 1
                return out
            go = lambda voices: silent(bv.make, base, mine, voices, "1b7", "k", Path(t) / "work", convert)[0]  # noqa: E731
            (Path(t) / "work").mkdir()
            try:
                go({VOICE: 3000})
            except OSError as e:                        # Windows without the right to make links
                self.skipTest(f"no links here: {e}")
            table = seen["weights"][bv.KEY]
            self.assertTrue((table[3000] == 1).all() and (table[2999] == 2).all() and (seen["weights"]["other.weight"] == 2).all())
            self.assertEqual((seen["config"]["tts_model_type"], seen["config"]["talker_config"]["spk_id"]), ("custom_voice", {VOICE: 3000}))
            self.assertEqual(lc.sha_big(base / "model.safetensors"), before)
            self.assertFalse((Path(t) / "work" / "base-voice").exists(), "the copy is gone")
            go({VOICE: 3000})
            self.assertEqual(seen["n"], 1, "it is there already")
            (made := Path(t) / "k" / "qwen-talker-k.gguf").write_text("another build's", encoding="utf-8")
            go({VOICE: 3000})
            self.assertEqual((seen.pop("n"), made.read_text(encoding="utf-8")), (2, "x"), "another build wrote to the same place")
            seen["n"] = 1
            save_file({bv.KEY: torch.full((3072, 8), 3.0, dtype=torch.bfloat16)}, str(mine / "model.safetensors"))
            go({VOICE: 3000})
            self.assertEqual(seen["n"], 2, "the build has another voice now")


if __name__ == "__main__":
    unittest.main(verbosity=1)

# SPDX-License-Identifier: Apache-2.0
"""Which step of a language row is used: the rule on numbers, the whole choice on made-up models, and what recipe.py asks for first.

    python src/test_row_choice.py                on the processor, nothing to download, under a minute

A made-up model says word i of a sentence as a tone of loudness i, so what the stand-in recognisers write down is what is in the
sound, and a clip that was cut really lacks its first words. Every sentence was made up for this test. The stages in recipe.py on
a small made-up Qwen3-TTS are in src/test_added_row.py (class OwnRow).
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import numpy as np  # noqa: E402

import gguf_backend as gb  # noqa: E402
import language_check as lc  # noqa: E402
import language_lines as ll  # noqa: E402
import language_text as lt  # noqa: E402
import recipe  # noqa: E402
import row_choice as ch  # noqa: E402
from test_language_check import RATE, listen, speak  # noqa: E402

CONFIG = recipe.tomllib.loads((ROOT / "recipe.toml").read_text(encoding="utf-8"))
RULE, CLIPS = CONFIG["language_row"]["choice"], CONFIG["language_row"]["clips"]
UNIT = CLIPS["seconds_a_character"]
WORD = UNIT * 24000 / RATE                   # for speak and listen, which count at another rate
TEXTS = [f"{a}{b}{c}。" for a in ("我的老師", "他們的朋友", "這位醫生", "那個孩子", "很老的船長", "這家店的主人")
         for b in ("在安靜的公園裡", "在圖書館門口", "在雨後的花園") for c in ("慢慢地散步", "認真地看書", "畫著遠方的雲")]


def step(openings=0, mandarin=1.0, qwen=0.01, whisper=0.01, failed=0, n=40) -> dict:
    return {"clips": n, "failed": failed, "mandarin": mandarin, "error": {"qwen": qwen, "whisper": whisper}, "openings": openings, "openings_of_one": {}}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def refused(self, words, fn, *a, **k):
        said = io.StringIO()
        with self.assertRaises(SystemExit) as got, contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            fn(*a, **k)
        self.assertIn(words, str(got.exception))
        return str(got.exception)


class Rule(Case):
    def pick(self, **steps):
        return ch.choose({int(k[1:]): x for k, x in steps.items()}, step(), RULE)

    def test_the_order(self):
        for what, steps, want in (
                ("the most Mandarin", dict(s100=step(mandarin=0.975), s200=step(mandarin=1.0, qwen=0.03)), 200),
                ("then the fewest errors", dict(s100=step(qwen=0.02), s200=step(qwen=0.01), s300=step(qwen=0.015)), 200),
                ("then the earliest", dict(s300=step(), s200=step(), s100=step(qwen=0.02)), 200),
                ("rounded to 1 in 1,000, these are level", dict(s100=step(qwen=0.0104), s200=step(qwen=0.01)), 100),
                ("and these are not", dict(s100=step(qwen=0.0111), s200=step(qwen=0.0109)), 200)):
            with self.subTest(what):
                self.assertEqual(self.pick(**steps)[0], want)
        some = {**RULE, "openings_most": 1}         # with the shipped number a step with a missed opening is refused, not ranked
        self.assertEqual(ch.choose({100: step(1), 200: step(0, qwen=0.03)}, step(), some)[0], 200)

    def test_each_reason_refuses_alone(self):
        for what, bad, at_the_limit in (
                ("missed the first character", step(1), step(0)),
                ("heard as Mandarin", step(mandarin=0.925), step(mandarin=0.95)),
                ("clips failed", step(failed=2), step(failed=1)),
                ("qwen misread", step(qwen=0.0601), step(qwen=0.0599)),
                ("whisper misread", step(whisper=0.0601), step(whisper=0.0599))):
            with self.subTest(what):
                got, why = self.pick(s100=bad)
                self.assertIsNone(got)
                self.assertEqual(len(why[100]), 1)
                self.assertIn(what, why[100][0])
                self.assertEqual(self.pick(s100=at_the_limit), (100, {100: []}))

    def test_numbers_of_earlier_rows(self):
        """24 sentences a step, one clip each, counted from the clips of three rows that were trained while this was worked out."""
        rows = {
            "the released row": ({100: (0, 24, .0052, .0110), 200: (0, 24, .0052, .0067), 300: (0, 24, .0052, .0067)}, 200),
            "the other candidate": ({100: (0, 24, .0065, .0143), 200: (1, 24, .0083, .0129), 300: (0, 24, .0052, .0113)}, 300),
            "a row on clips that were cut": ({100: (4, 24, .0087, .0245), 200: (4, 23, .0965, .1052), 300: (7, 24, .0581, .0656)}, None)}
        base = step(qwen=0.0083, whisper=0.0082)
        for what, (steps, want) in rows.items():
            with self.subTest(what):
                got, why = ch.choose({n: step(o, m / 24, q, w, n=24) for n, (o, m, q, w) in steps.items()}, base, RULE)
                self.assertEqual(got, want, why)

    def test_the_first_character(self):
        for heard, missed in (("我的老師在公園裡", False), ("我的老师在公园里。", False), ("的老師在公園裡", True), ("你的老師在公園裡", True), ("老師在公園裡", True),
                              ("嗯我的老師在公園裡", False), ("", True), ("的老師在我公園裡", True)):
            with self.subTest(heard):
                self.assertEqual(ch.misses_opening("我的老師在公園裡。", heard), missed)

    def test_only_what_both_recognisers_miss_is_counted(self):
        """One recogniser alone writes another first character now and then, for the base too."""
        row = lambda q, w: {"failed": False, "mandarin": True, "error": {"qwen": 0.0, "whisper": 0.2}, "missed": {"qwen": q, "whisper": w}}  # noqa: E731
        got = ch.counts([row(True, True), row(True, False), row(False, True), row(False, False)])
        self.assertEqual((got["openings"], got["openings_of_one"], got["error"]), (1, {"qwen": 2, "whisper": 2}, {"qwen": 0.0, "whisper": 0.2}))

    def test_the_trainer_refuses_clips_that_were_cut(self):
        s = CONFIG["language_row"]["train"]
        self.assertEqual((s["opening_frames"], s["max_opening_loss"], RULE["openings_most"]), (2, 3.0, 0))

    def test_a_failed_clip(self):
        text = "我" * 10
        clip = lambda speech, raw=5.0: {"speech_s": speech, "raw_s": raw}  # noqa: E731
        usual = 10 * UNIT
        self.assertEqual([ch.failed(text, clip(usual * x), CLIPS) for x in (1, 0.51, 1.99, 0.49, 2.01, 0)], [False] * 3 + [True] * 3)
        self.assertTrue(ch.failed(text, clip(usual, ch.rc.limit_frames(CLIPS) / 12.5), CLIPS))

    def test_the_names_of_the_recognisers_are_those_that_are_loaded(self):
        src = (ROOT / "src" / "steps.py").read_text(encoding="utf-8")
        for name in (ch.HUB["Qwen3-ASR"], ch.SENSEVOICE):
            self.assertIn(f'"{name}"', src)
        with mock.patch.dict(os.environ, {"HOME": str(self.dir), "USERPROFILE": str(self.dir)}):
            self.assertEqual(set(ch.not_downloaded()), {"Qwen3-ASR", "Whisper", "SenseVoice"})
            (self.dir / ".cache" / "huggingface" / "hub" / "models--openai--whisper-large-v3" / "snapshots" / "x").mkdir(parents=True)
            self.assertEqual(set(ch.not_downloaded()), {"Qwen3-ASR", "SenseVoice"})


# ------------------------------------------------------------------------------------------------------------- the choice
class Fake(ch.Machine):
    """The real parts with made-up models behind them. how: {model file name: {"drops": f(number of the sentence) -> the words
    that it leaves out, "spoken": what it speaks for the name cmn, "yue": f(number) -> spoken as Cantonese, "other": one sample of
    its Cantonese is another one, or a list with the number of clips for which it is so}}. deaf: the recognisers that write the
    whole text whatever they hear. mishears: {recogniser: f(number) -> it does not hear the first word}."""
    how: dict = {}
    texts: list = TEXTS
    deaf: tuple = ()
    mishears: dict = {}
    calls: list = []
    stop = None

    def _child(self, part, job, hidden=False):
        me, by = type(self), {ll.sha(x)[:12]: (i, x) for i, x in enumerate(self.texts)}
        me.calls.append((part, len(job["clips"])))
        if part == "render":
            talker = Path(next(Path(job["folder"]).glob("*.gguf"))).resolve()
            m = me.how.get(talker.name, {})

            class Model:
                _log = None

                def __init__(self, *a, **k):
                    pass

                def _render_serve(self, texts, start, seed):
                    if me.stop is not None:
                        me.stop -= 1
                        if me.stop < 0:
                            raise SystemExit("stopped")
                    i, text = by[ll.sha(texts[0])[:12]]
                    name = start[start.index("-l") + 1]
                    yue = m.get("spoken") == "cantonese" if name == "cmn" else name == "chinese" and not m.get("base")
                    yue = yue or m.get("yue", lambda i: False)(i)
                    y = speak(len(lt.units(text, "mandarin")), m.get("drops", lambda i: ())(i) if name == "cmn" or m.get("base") else (), yue, unit_s=WORD)
                    if name == "chinese" and (left := m.get("other")) and (left is True or left[0] > 0):
                        y[-1] *= 0.5
                        if left is not True:
                            left[0] -= 1
                    return [np.concatenate([np.zeros(4800, np.float32), y, np.zeros(4800, np.float32)])], 24000

                def close(self):
                    pass
            with mock.patch.multiple(gb, GGUFModel=Model, require=lambda: None, language_code=lambda name, folder: name, model_languages=lambda d: {}):
                return lc.part_render(job)
        with open(job["to"], "a", encoding="utf-8") as fh:
            for c in job["clips"]:
                n, text = by[Path(c["path"]).stem]
                said, yue = listen(c["path"], WORD)
                unit = lt.units(text, "mandarin")
                said = [i for i in said if i] if self.mishears.get(part, lambda n: False)(n) else said
                words = "".join(unit) if part in self.deaf else "".join(unit[i] for i in said if i < len(unit))
                fh.write(json.dumps({"key": c["key"], "sound": ch.rc.sha_file(c["path"]), "heard": words, "cantonese": yue}, ensure_ascii=False) + "\n")


class Whole(Case):
    def choice(self, texts=TEXTS, deaf=(), mishears={}, out="out", build="", **how):  # noqa: B006
        files = {"base": self.dir / "base.gguf", "before": self.dir / "before.gguf", **{n: self.dir / f"s{n}.gguf" for n in (100, 200, 300)}}
        for w, f in files.items():
            f.write_text(f"{w}{build if w == 200 else ''}")
        self.machine = type("Mine", (Fake,), {"how": {"base.gguf": {"base": True, **how.pop("base", {})}, **{f"{k}.gguf": v for k, v in how.items()}},
                                              "deaf": deaf, "mishears": mishears, "calls": []})
        return ch.Choice(self.dir / out, texts, files, "v", "cmn", RULE, CLIPS, machine=self.machine(self.dir / out))

    def go(self, *a, **k):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.choice(*a, **k).go()

    def note(self):
        return json.loads((self.dir / "out" / "choice.json").read_text(encoding="utf-8"))

    def test_the_step_that_loses_its_openings_is_not_used(self):
        got = self.go(s100={"drops": lambda i: (0, 1) if i % 5 == 0 else ()}, s200={"drops": lambda i: (5,) if i % 4 == 0 else ()})
        self.assertEqual(got["step"], 300)
        self.assertEqual([got["steps"][n]["openings"] for n in (100, 200, 300)], [8, 0, 0])
        self.assertIn("both recognisers missed the first character of 8 of 40", got["refused"][100][0])
        self.assertEqual((got["refused"][200], got["planted"]), ([], {"openings_cut_off": 16, "noticed": 16}))
        self.assertEqual((got["sentences"], got["left_out"], got["cantonese"]), (40, 0, {"sentences": 6, "different": 0, "read_again": 0}))

    def test_none_may_be_used(self):
        lost = {"drops": lambda i: (0,) if i % 5 == 0 else ()}
        said = self.refused("no step of the row may be used", self.go, s100=lost, s200={"spoken": "cantonese"}, s300={"drops": lambda i: (6, 7, 8)})
        self.assertRegex(said, "Step 100: both recognisers missed .* Step 200: 0% of the clips were heard as Mandarin .* Step 300: qwen misread")
        self.assertIsNone(self.note()["step"])

    def test_the_known_answers_come_first(self):
        for one in ("qwen", "whisper"):                 # both have to notice, not one of them
            self.refused("noticed 0 of 16 openings that were cut off", self.go, deaf=(one,), out="deaf")
            self.assertFalse((self.dir / "deaf" / "choice.json").exists())
            shutil.rmtree(self.dir / "deaf")
        self.refused("the untouched base itself read only 20 of 40 sentences right", self.go, base={"drops": lambda i: (0,) if i % 2 else ()}, out="half")
        got = self.go(base={"drops": lambda i: (0,) if i < 4 else ()}, s100={"drops": lambda i: (0,) if i < 4 else ()})
        self.assertEqual((got["sentences"], got["left_out"], got["step"]), (36, 4, 100))     # those four say nothing about the row
        self.refused("31 held-out sentences, and 32 are the least", self.choice, texts=TEXTS[:31])

    def test_a_sentence_that_the_base_fails_at_is_left_out(self):
        for what, how in (("the base speaks it as Cantonese", {"base": {"yue": lambda i: i < 4}}),
                          ("one recogniser does not hear its first word", {"mishears": {"whisper": lambda i: i < 4}})):
            with self.subTest(what):
                got = self.go(out=what, **how)
                self.assertEqual((got["sentences"], got["left_out"]), (36, 4))

    def test_cantonese_that_changed_stops_it(self):
        for _ in range(2):
            self.refused("6 of 6 Cantonese sentences came out as other samples with the row than without it, twice", self.go, s100={"other": True})
            self.assertEqual(self.note()["cantonese"], {"sentences": 6, "different": 6, "read_again": 6})

    def test_a_cantonese_sentence_that_differs_once_is_read_again_by_both(self):
        got = self.go(s100={"other": [1]})
        self.assertEqual((got["step"], got["cantonese"]), (100, {"sentences": 6, "different": 0, "read_again": 1}))
        self.assertEqual([n for part, n in self.machine.calls if part == "render"][-4:], [6, 6, 1, 1])
        # Refused once, and then nothing is wrong with the renderer any more: the kept clips do not refuse the build for ever.
        self.refused("twice", self.go, out="b", s100={"other": True})
        self.assertEqual(self.go(out="b")["cantonese"], {"sentences": 6, "different": 0, "read_again": 6})

    def test_a_reading_of_another_sound_does_not_count(self):
        first = self.go()
        for r in ("qwen", "whisper"):
            f = self.dir / "out" / f"{r}.jsonl"
            f.write_text("".join(json.dumps({**x, "sound": "0" * 64, "heard": "x"}) + "\n" for x in ch.rc.read_rows(f)), encoding="utf-8")
        got = self.go()
        self.assertEqual((got["base"], got["steps"]), (first["base"], first["steps"]))
        self.assertNotIn("render", [part for part, _ in self.machine.calls])

    def test_a_stopped_run_goes_on_and_another_build_is_another_sound(self):
        c = self.choice()
        self.machine.stop = 65
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertRaisesRegex(SystemExit, "stopped", c.go)
        self.go()
        self.assertEqual(sum(n for part, n in self.machine.calls if part == "render"), 160 + 12 - 65)
        self.go()
        self.assertEqual(self.machine.calls, [])
        self.go(build="another build under the same name")
        self.assertEqual([n for part, n in self.machine.calls if part == "render"], [40])


# ------------------------------------------------------------------------------------------------------ recipe.py
class Asked(Case):
    """What `run` names before anything is trained, how it ends, and what one setting changes."""

    def setUp(self):
        super().setUp()
        fleurs = self.dir / "fleurs"
        for x in lt.LANGUAGES.values():
            (fleurs / "data" / x.fleurs).mkdir(parents=True)
            (fleurs / "data" / x.fleurs / "dev.tsv").write_text("")
        for f in ("archive", "model", "sidon", "voice", "cv", "donor"):
            (self.dir / f).mkdir()
        self.paths = {"work": self.dir / "work", "store": self.dir / "work" / "store", "base_model": self.dir / "model", "sidon_models": self.dir / "sidon",
                      "voice_source": self.dir / "voice", "zhhk_mdc_archive": self.dir / "archive", "fleurs": fleurs, "cv_root": self.dir / "cv", "donor_ids": self.dir / "donor"}
        self.usable, self.away, self.made = True, {}, []
        self.availability = gb.availability
        for p in (mock.patch.object(gb, "availability", lambda: {"usable": self.usable, "cli_present": self.usable, "converter_present": True}), mock.patch.object(ch, "not_downloaded", lambda: self.away),
                  mock.patch.object(shutil, "disk_usage", lambda p: SimpleNamespace(free=100e9)), mock.patch.object(recipe, "check_selection", lambda r: None),
                  mock.patch.dict(os.environ, {"QWEN_TTS_GGUF_CACHE": str(self.dir / "gguf")})):
            p.start()
            self.addCleanup(p.stop)

    def recipe(self, change=lambda cfg: None, profile="1_7b", **paths):
        cfg = copy.deepcopy(CONFIG)
        change(cfg)
        (self.dir / "c.json").write_text(json.dumps(cfg), encoding="utf-8")
        with mock.patch.object(recipe.tomllib, "loads", json.loads):
            r = recipe.Recipe(self.dir / "c.json", False, profile)
        r.paths = {k: str(v) for k, v in {**self.paths, **paths}.items() if v}
        return r

    def run_all(self, r, languages=lambda r: {"not_shown": []}, stop_at=None):
        """Every stage made up: it is written down, and leaves the record that the next ones look at."""
        def stage(name):
            def f(r):
                self.made.append(name)
                if name == stop_at:
                    raise SystemExit("no")
                rec = languages(r) if name == "languages" else {"model_sha256": {"m": json.dumps(recipe.made_of(r, name))}} if name == "row-choose" else {}
                of = recipe.made_of(r, name)
                if name == "train-spk" and not recipe.model_id(recipe.export_dir(r)):
                    self.model()
                files = {"row-start": [recipe.row_file(r, x) for x in ("start", "base")], "convert": [Path(t["talker"]) for t in recipe.made_files(r)]}.get(
                    name, [r.work / "row" / f"{name}.made"] if name in recipe.ROW_STAGES else [])
                for f in files:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(f.name if name == "row-start" else json.dumps([f.name, of]))
                if files:
                    rec = {**rec, "base_voice": str(files[-1]), **({"sha256": {f.name: recipe.file_id(f) for f in files}, **r.cfg["convert"]}
                                                                   if name == "convert" else {"files": recipe.hashes(r, *files)})}
                of = recipe.made_of(r, name)
                r.record_quiet(name, {**rec, **({"made_of": of} if of is not None else {})})
                if rec.get("vetoed"):
                    raise SystemExit(f"languages rejects {rec['vetoed']}")
            return f
        self.made, said = [], io.StringIO()
        with mock.patch.dict(recipe.STAGES, {s: stage(s) for s in recipe.RUN_ORDER}), contextlib.redirect_stdout(said):
            try:
                recipe.run_all(r)
                self.error = ""
            except SystemExit as e:
                self.error = str(e)
        self.said = said.getvalue()
        return self.made

    ALONE = staticmethod(lambda cfg: cfg["language_row"].update(add=False))

    def test_the_stages_of_each_profile(self):
        old = ("check", "select", "cleanup", "sets", "train-lang", "train-spk", "bake", "convert", "verify")
        row = ("row-start", "row-lines", "row-clips", "row-train", "row-choose")
        self.assertEqual(recipe.run_order(self.recipe()), (*old[:7], *row, *old[7:], "languages"))
        self.assertEqual(recipe.run_order(self.recipe(self.ALONE)), (*old, "languages"))
        for change in (lambda cfg: None, self.ALONE):       # the setting does not reach the released build
            r = self.recipe(change, "v0_0_6")
            self.assertEqual(recipe.run_order(r), ("check", "row-start", "row-lines", "row-clips", "row-train", "row-package", "row-convert", "row-verify"))
            t = recipe.row_table(r)
            self.assertEqual((t["voice"], t["key"], recipe.row_seeds(r)), ("hk_voice_343", "v0.0.6", {"a": 1}))
            self.assertEqual(recipe.lacks(r), ([], []))

    def test_a_whole_run_says_what_it_made(self):
        self.assertEqual(self.run_all(self.recipe()), list(recipe.run_order(self.recipe())))
        self.assertEqual(self.error, "")
        for words in ("Mandarin by cmn or mandarin", "No person has listened to this build's Mandarin", "Every language was tested, and none is lost"):
            self.assertIn(words, self.said)
        self.assertNotIn("most likely lost", self.said)
        # Again: nothing is made again, and the last checks are made again.
        self.assertEqual(self.run_all(self.recipe()), ["check", "verify", "languages"])
        self.run_all(self.recipe(), lambda r: {"not_shown": ["the 4-bit file, v: korean"]})
        self.assertIn("NOT SHOWN, which is not a pass: the 4-bit file, v: korean", self.said)
        self.assertNotIn("none is lost", self.said)

    def test_cantonese_alone_is_one_setting_and_says_what_is_lost(self):
        self.run_all(self.recipe(self.ALONE))
        self.assertEqual((self.error, self.said.count("its Mandarin is most likely lost")), ("", 2))
        self.assertNotIn("Mandarin by", self.said)
        self.assertEqual([s for s in self.made if s.startswith("row-")], [])
        # The files without the row are not the ones with it, in either direction.
        self.assertEqual(self.run_all(self.recipe()), ["check", *recipe.ROW_STAGES, "convert", "verify", "languages"])
        self.assertEqual(self.run_all(self.recipe(self.ALONE)), ["check", "convert", "verify", "languages"])

    def test_a_training_with_other_languages_is_not_called_cantonese_alone(self):
        def plan(cfg):
            cfg["language_row"]["add"] = False
            cfg["train"]["languages"] = {"names": {"cantonese": 2055, "cmn": 2087}}
        said = recipe.without_row(self.recipe(plan))
        self.assertIn("a plan for cantonese, cmn ([train.languages])", said)
        self.assertNotIn("nothing but Cantonese", said)

    def test_another_seed_trains_chooses_and_converts_again(self):
        self.run_all(self.recipe())
        other = self.recipe(lambda cfg: cfg["language_row"]["train"].update(seed=2))
        self.assertEqual(self.run_all(other, stop_at="convert"), ["check", "row-train", "row-choose", "convert"])
        self.assertEqual(self.run_all(other), ["check", "convert", "verify", "languages"])

    def model(self, what="a", config="{}"):
        d = self.dir / "work" / "train" / "spk" / "final_merged"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(config)
        (d / "model.safetensors").write_text(what)

    def test_another_model_or_setting_makes_again_what_depends_on_it(self):
        self.model()
        self.run_all(self.recipe())
        self.assertEqual(self.run_all(self.recipe()), ["check", "verify", "languages"])
        own = ["row-start", "row-lines", "row-clips", "row-train", "row-choose"]
        table = lambda name, **k: lambda cfg: (cfg["language_row"][name] if name else cfg["language_row"]).update(**k)  # noqa: E731
        for what, change, made in (
                ("the step's rule", table("choice", margin=0.04), own[4:]), ("the training", table("train", lr=0.001), own[3:]),
                ("the clips", table("clips", seed_word="x"), own[2:]), ("the sentences", table("lines", order_word="x"), own[1:]),
                ("the voice", lambda cfg: (table("", voice="hk_voice_777")(cfg), cfg["eval"].update(voices=["hk_voice_343", "hk_voice_777"])), [own[0], *own[2:]])):
            with self.subTest(what):
                self.assertEqual(self.run_all(self.recipe(change)), ["check", *made, "convert", "verify", "languages"])
                self.assertNotRegex(self.said, r"=== row-\S+: finished already.*\n  NOTE")
                self.run_all(self.recipe())
                self.assertEqual(self.error, "")
        for what, change in (("another bake", lambda: self.model("b")), ("other names in its config.json", lambda: self.model("b", "{ }"))):
            with self.subTest(what):
                change()
                r = self.recipe()
                self.refused("row-choose was made for something else than what is there and what recipe.toml says now (different: model)", recipe.stage_convert, r)
                for s, needs in (("row-clips", "row-start"), ("row-train", "row-clips"), ("row-choose", "row-train")):
                    self.refused(f"{needs} was made for something else", recipe.STAGES[s], r)
                self.assertEqual(self.run_all(r), ["check", own[0], *own[2:], "convert", "verify", "languages"])
        self.run_all(self.recipe(self.ALONE))
        self.assertEqual(self.run_all(self.recipe(self.ALONE)), ["check", "verify", "languages"])
        self.model("c")                                     # without the row, a second bake reaches the files too
        self.assertEqual(self.run_all(self.recipe(self.ALONE)), ["check", "convert", "verify", "languages"])

    def test_convert_by_hand_does_not_take_another_seed_s_row(self):
        self.run_all(self.recipe())
        self.refused("(different: train)", recipe.stage_convert, self.recipe(lambda cfg: cfg["language_row"]["train"].update(seed=2)))

    def test_the_files_of_row_start_are_made_again_when_they_are_needed(self):
        self.run_all(self.recipe())
        both = [recipe.row_file(self.recipe(), x) for x in ("start", "base")]
        seed = lambda n: lambda cfg: cfg["language_row"]["train"].update(seed=n)  # noqa: E731
        for n, gone in enumerate((both, both[:1], both[1:]), 2):
            for f in gone:
                f.unlink()
            r = self.recipe(seed(n - 1)) if n > 2 else self.recipe()
            self.assertEqual(self.run_all(r), ["check", "verify", "languages"])             # nothing needs them
            self.assertEqual(self.run_all(self.recipe(seed(n))), ["check", "row-start", "row-train", "row-choose", "convert", "verify", "languages"])
        r = self.recipe(seed(4))
        both[0].unlink()
        self.refused("the files of row-start are gone", recipe.stage_convert, r)
        for s in ("row-clips", "row-choose"):
            self.refused("the files of row-start are gone, or are no longer the ones that it made: run `recipe.py row-start", recipe.STAGES[s], r)

    def test_files_that_are_gone_or_changed_are_made_again_if_something_needs_them(self):
        r, last = self.recipe(), ["verify", "languages"]
        self.run_all(r)
        for s in recipe.ROW_STAGES:                         # nothing needs them after the end
            for f in json.loads((r.work / "records" / f"{s}.json").read_text(encoding="utf-8"))["files"]:
                Path(f).unlink()
        self.assertEqual(self.run_all(self.recipe()), ["check", *last])
        table = lambda name, **k: lambda cfg: cfg["language_row"][name].update(**k)  # noqa: E731
        self.assertEqual(self.run_all(self.recipe(table("choice", margin=0.04))), ["check", *recipe.ROW_STAGES, "convert", *last])
        q8, q4 = (Path(t["talker"]) for t in recipe.made_files(r))
        same = self.recipe(table("choice", margin=0.04))
        for f in (q8, q4):
            for change in (f.unlink, lambda f=f: f.write_text("another build's")):
                change()
                self.assertFalse(recipe.done(same, "convert"))
                self.assertEqual(self.run_all(same), ["check", "convert", *last])
        with mock.patch.object(recipe, "sha256", side_effect=recipe.sha256) as reads:       # each file is read once in a run
            recipe._READ.clear()
            self.run_all(same)
        read = [str(c.args[0]) for c in reads.call_args_list if str(c.args[0]).endswith((".gguf", ".safetensors"))]
        self.assertEqual((len(read), len(set(read))), (5, 5))         # the trained model and four converted files

    def test_convert_s_own_settings_are_compared(self):
        for add in (True, False):
            base = lambda cfg, **k: (cfg["language_row"].update(add=add), cfg["convert"].update(**k))  # noqa: E731
            self.run_all(self.recipe(base))
            for change in ({"q4_0": False}, {"key": "mine"}):
                with self.subTest(add=add, **change):
                    self.assertFalse(recipe.done(self.recipe(lambda cfg: base(cfg, **change)), "convert"))
            self.assertTrue(recipe.done(self.recipe(base), "convert"))

    def test_a_note_only_when_something_else_than_the_row_and_the_conversion_changed(self):
        self.run_all(self.recipe())
        for what, change, n in (("the row's seed", lambda cfg: cfg["language_row"]["train"].update(seed=2), 0), ("the key", lambda cfg: cfg["convert"].update(key="mine"), 0),
                                ("a decision to publish", lambda cfg: cfg["set_aside"].append({"test": "languages", "part": "japanese"}), 0),
                                ("the training", lambda cfg: cfg["train"].update(seed=99), 6)):
            with self.subTest(what):
                self.run_all(self.recipe(change))
                self.assertEqual((self.error, self.said.count("NOTE c.json has changed since")), ("", n))
        self.assertIn("give a new RECIPE_WORK, and another `key` under [convert], or the new build overwrites this one's converted files", self.said)
        f = self.dir / "work" / "records" / "sets.json"             # one that an earlier version wrote
        f.write_text(json.dumps({k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if k != "settings_sha256"}), encoding="utf-8")
        self.run_all(self.recipe(lambda cfg: cfg["language_row"]["train"].update(seed=3)))
        self.assertEqual(self.said.count("If it is only under [language_row] or [convert], you have nothing to do"), 1)

    def test_a_trained_model_that_is_gone_is_named_in_a_sentence(self):
        for change in (lambda cfg: None, self.ALONE):
            r = self.recipe(change)
            self.run_all(r)
            shutil.rmtree(recipe.export_dir(r))
            self.assertEqual(self.run_all(self.recipe(change)), [])
            self.assertIn(f"nothing was started, because the run would stop later: the trained model is gone: {recipe.export_dir(r)} has no model.safetensors and no config.json", self.error)
            self.refused("the trained model is gone", recipe.stage_convert, r)
            shutil.rmtree(self.dir / "work")
        self.refused("the trained model is gone", recipe.STAGES["row-start"], self.recipe())

    def test_a_base_voice_that_names_nothing_is_one_of_the_missing_things(self):
        r = self.recipe(base_voice_gguf=self.dir / "nowhere", sidon_models="")
        self.assertEqual(self.run_all(r), [])
        for x in ("BASE_VOICE_GGUF (the untouched base with your voice) names no file that can be used", "SIDON_MODELS"):
            self.assertIn(x, self.error)
        self.run_all(self.recipe(self.ALONE))                       # without the row, only the check at the end needs it
        files, check = recipe.lacks(self.recipe(self.ALONE, base_voice_gguf=self.dir / "nowhere"))
        self.assertEqual((files, "BASE_VOICE_GGUF" in check[0]), ([], True))

    def test_a_stop_of_the_row_s_stages_names_the_ways_on(self):
        mine = self.recipe()
        for stage, word in (("row-start", ""), ("row-lines", ""), ("row-clips", "seed_word under [language_row.clips]"), ("row-train", "seed_word under [language_row.clips]"),
                            ("row-choose", "seed_word under [language_row.choice]")):
            self.run_all(self.recipe(), stop_at=stage)
            for x in (f"run stopped at {stage}: no", "Your Cantonese model is as it was, in ", word, "set [language_row].add = false and finish without Mandarin"):
                self.assertIn(x, self.error)
            with mock.patch.dict(recipe.STAGES, {stage: lambda r: (_ for _ in ()).throw(SystemExit("no"))}), \
                 mock.patch.object(sys, "argv", ["recipe.py", stage, "--profile", "1_7b"]), \
                 mock.patch.object(recipe, "Recipe", lambda *a: mine):
                self.refused("Your Cantonese model is as it was", recipe.main)              # and by hand
        self.run_all(self.recipe(), stop_at="convert")
        self.assertNotIn("Your Cantonese model", self.error)

    def test_a_build_from_before_the_row_gets_it(self):
        self.run_all(self.recipe(self.ALONE))
        f = self.dir / "work" / "records" / "convert.json"
        rec = json.loads(f.read_text(encoding="utf-8"))
        del rec["made_of"]
        f.write_text(json.dumps(rec), encoding="utf-8")
        self.assertTrue(recipe.done(self.recipe(self.ALONE), "convert"))
        self.assertFalse(recipe.done(self.recipe(), "convert"))

    def test_what_the_files_need_is_asked_for_before_anything_starts(self):
        def voice(cfg):
            cfg["train"]["speaker_name"] = "me"

        def not_judged(cfg):
            cfg["train"]["speaker_name"] = "hk_voice_777"           # it is baked, and [eval].voices has 343 alone

        def audio(*clips):
            return lambda cfg: cfg["bake"].update(voice_audio={"hk_voice_343": list(clips)})
        (self.dir / "a.flac").write_text("")
        here = str(self.dir / "a.flac")

        def twice(cfg):
            cfg["train"]["languages"] = {"names": {"cmn": 2087}}
        for words, r, away in (
                ("CV_ZHHK_MDC_ARCHIVE (the Common Voice zh-HK archive, which has the row's sentences) is not set", self.recipe(zhhk_mdc_archive=""), {}),
                ("CV_ZHHK_MDC_ARCHIVE (the Common Voice zh-HK archive, which has the row's sentences) names", self.recipe(zhhk_mdc_archive=self.dir / "gone"), {}),
                ("the voices hk_voice_343 and hk_voice_777 ([bake].voices) come from nowhere. For your own voice, name clips of it in [bake].voice_audio",
                 self.recipe(voice_source=""), {}), ("VOICE_SOURCE (a finished model whose voices are copied) names", self.recipe(voice_source=self.dir / "gone"), {}),
                ("the voice hk_voice_777 ([bake].voices) comes from nowhere", self.recipe(audio(here), voice_source=""), {}),
                (f"[bake].voice_audio.hk_voice_343 names {here}.gone, which is not there", self.recipe(audio(here, f"{here}.gone")), {}),
                ("[bake].voice_audio.hk_voice_343 names an unset variable", self.recipe(audio("${NOT_SET_ANYWHERE}/x.flac")), {}),
                ("CV_ROOT or CV_MDC_ARCHIVE (Common Voice yue, for the language set) is not set", self.recipe(cv_root=""), {}),
                ("CV_ROOT or CV_MDC_ARCHIVE (Common Voice yue, for the speaker set) is not set", self.recipe(cv_root="", lang_selected_dir=self.dir), {}),
                ("CV_ROOT (Common Voice yue, for the language set) names", self.recipe(cv_root=self.dir / "gone"), {}),
                ("SPEAKER_MDC_ARCHIVE (Common Voice yue, for the speaker set) names", self.recipe(cv_root="", mdc_archive=self.dir / "archive",
                                                                                                  speaker_mdc_archive=self.dir / "gone"), {}),
                ("LANG_SELECTED_DIR (the language set, already selected) names", self.recipe(lang_selected_dir=self.dir / "gone"), {}),
                ("DONOR_IDS (the file that names the contributor whose voice is trained) is not set", self.recipe(donor_ids=""), {}),
                ("RECIPE_WORK (the folder that everything is written to) is not set", self.recipe(work=""), {}), ("SIDON_MODELS", self.recipe(sidon_models=""), {}), ("TTS_BASE_MODEL", self.recipe(base_model=""), {}),
                ("Qwen3-ASR (x) is not on this machine", self.recipe(), {"Qwen3-ASR": "x"}), ("SenseVoice (x) is not", self.recipe(), {"SenseVoice": "x"}),
                ("Whisper (x) is not", self.recipe(), {"Whisper": "x"}), ("the row's voice 'me'", self.recipe(voice), {}),
                ("the row's voice 'hk_voice_777'", self.recipe(not_judged), {}),
                ("[train.languages] trains cmn already", self.recipe(twice), {})):
            with self.subTest(words):
                self.away = away
                self.assertEqual(self.run_all(r), [])
                self.assertIn("nothing was started", self.error)
                self.assertIn(words, self.error)
        self.away = {}
        with mock.patch.object(shutil, "disk_usage", lambda p: SimpleNamespace(free=19e9)):
            self.assertEqual(self.run_all(self.recipe()), [])
            self.assertIn("19 GB are free under RECIPE_WORK, and the row needs 20 (", self.error)
        self.usable = False
        self.assertEqual(self.run_all(self.recipe()), [])
        self.assertIn("bash scripts/build_gguf_runtime.sh", self.error)
        # Without the row, its own needs are not asked for.
        self.usable, self.away = True, {"Whisper": "x"}
        self.assertEqual(recipe.lacks(self.recipe(self.ALONE))[0], [])
        self.assertIn("CV_ZHHK_MDC_ARCHIVE (the Common Voice zh-HK archive) is not set", recipe.lacks(self.recipe(self.ALONE, zhhk_mdc_archive=""))[0])
        self.away = {}
        self.run_all(self.recipe(self.ALONE), stop_at="convert")
        self.assertIn("languages", self.run_all(self.recipe(self.ALONE, zhhk_mdc_archive="")))

    def test_sets_that_are_there_already_need_no_selector_s_paths(self):
        some = {"lang_selected_dir": self.dir / "cv", "speaker_selected_dir": self.dir / "cv", "cv_root": "", "donor_ids": ""}
        self.assertEqual(recipe.lacks(self.recipe(**some)), ([], []))
        self.assertEqual(recipe.lacks(self.recipe(cv_root="", mdc_archive=self.dir / "archive")), ([], []))
        both = lambda cfg: cfg["bake"].update(voice_audio=dict.fromkeys(cfg["bake"]["voices"], str(self.dir / "c.json")))  # noqa: E731
        self.assertEqual(recipe.lacks(self.recipe(both, voice_source="")), ([], []))

    def test_a_stopped_run_asks_only_for_the_disk_that_is_still_to_be_used(self):
        self.run_all(self.recipe(), stop_at="row-choose")
        r = self.recipe()
        with open(recipe.row_file(r, "start"), "r+b") as f:          # 4 GB that take no room
            f.truncate(4 * 10**9)
        (old := self.dir / "work" / "row" / "model").mkdir(parents=True)
        with open(old / "model.safetensors", "wb") as f:            # it stays while the new one is made, so it is no help
            f.truncate(4 * 10**9)
        with mock.patch.object(shutil, "disk_usage", lambda p: SimpleNamespace(free=17e9)):
            self.assertEqual(recipe.lacks(r), ([], []))
        with mock.patch.object(shutil, "disk_usage", lambda p: SimpleNamespace(free=15e9)):
            self.assertIn("15 GB are free under RECIPE_WORK, and the row needs 16 more (", recipe.lacks(r)[0][0])

    def test_the_base_model_named_in_recipe_toml_is_enough(self):
        """The stages get it from there, so the question before the first stage does too."""
        cpp, tools = self.dir / "cpp", self.dir / "cpp" / "scripts"
        tools.mkdir(parents=True)
        for f in (cpp / "cli", tools / "convert_tts_to_gguf.py", tools / "convert_tokenizer_to_gguf.py"):
            f.write_text("")
        env = {k: v for k, v in os.environ.items() if k not in ("TTS_BASE_MODEL", "QWEN_TTS_CODEC", "QWEN_TTS_TOKENIZER")}
        with mock.patch.object(gb, "availability", self.availability), mock.patch.object(gb, "CPP_ROOT", cpp), mock.patch.object(gb, "CLI_BIN", cpp / "cli"), \
             mock.patch.object(gb, "GGUF_CACHE", self.dir / "empty"), mock.patch.dict(os.environ, env, clear=True):
            said = recipe.lacks(self.recipe())[0]
            self.assertEqual(len(said), 1)
            self.assertIn(f"the sound codec is not converted yet. It is made from the folder speech_tokenizer of the base model, and TTS_BASE_MODEL ({self.dir / 'model'}) has none", said[0])
            (self.dir / "model" / "speech_tokenizer").mkdir()
            self.assertEqual(recipe.lacks(self.recipe()), ([], []))
            self.assertNotIn("TTS_BASE_MODEL", os.environ)
            for was in (None, ""):                          # what a stage gets
                with mock.patch.dict(os.environ, {} if was is None else {"TTS_BASE_MODEL": was}):
                    self.assertEqual(self.recipe().env()["TTS_BASE_MODEL"], str(self.dir / "model"))
            (cpp / "cli").unlink()
            self.assertEqual(recipe.lacks(self.recipe())[0], ["the converter and renderer are not built: bash scripts/build_gguf_runtime.sh"])

    def test_a_finished_stage_needs_nothing(self):
        self.run_all(self.recipe())
        self.assertEqual(self.run_all(self.recipe(voice_source="", zhhk_mdc_archive="", sidon_models="")), ["check", "verify", "languages"])

    def test_without_the_sentences_the_files_are_made_and_the_run_ends_with_an_error(self):
        for r in (self.recipe(fleurs=""), self.recipe(fleurs=self.dir / "archive")):
            for made in (list(recipe.RUN_ORDER[:-1]), ["check", "verify"]):         # the second time, nothing is made again
                self.assertEqual(self.run_all(r), made)
                self.assertIn("NOBODY HAS CHECKED THE LANGUAGES OF THESE FILES", self.error)
                self.assertIn("FLEURS_ROOT", self.error)
                self.assertIn("qwen-talker-recipe-h1-q8_0.gguf", self.error)
                self.assertLess(self.said.index("for the language check at the end alone"), self.said.index("=== check"))
                self.assertNotIn("every stage finished", self.said)
            shutil.rmtree(self.dir / "work")
        self.run_all(self.recipe(fleurs=""))
        self.assertEqual(self.run_all(self.recipe()), ["check", "verify", "languages"])      # added, and only the check is run
        self.assertEqual(self.error, "")

    def test_a_wrong_baseline_is_named_at_the_start(self):
        (self.dir / "qwen-talker-x.gguf").write_text("not v0.0.1")
        self.run_all(self.recipe(baseline_gguf=self.dir / "qwen-talker-x.gguf"))
        self.assertLess(self.said.index("which is not v0.0.1 as it was published"), self.said.index("=== check"))
        self.assertIn("run stopped at languages", self.error)

    def test_a_lost_language_ends_the_run_with_an_error_every_time(self):
        for _ in range(2):
            self.run_all(self.recipe(), lambda r: {"not_shown": [], "vetoed": ["the 8-bit file, v: mandarin"]})
            self.assertIn("run stopped at languages: languages rejects ['the 8-bit file, v: mandarin']", self.error)
            self.assertIn("The files are finished and stay where they are", self.error)
            self.assertNotIn("every stage finished", self.said)

    def test_the_row_s_stages_need_the_setting(self):
        r = self.recipe(self.ALONE)
        for s in recipe.ROW_STAGES:
            self.refused("[language_row].add is false", recipe.STAGES[s], r)
        for s in ("row-package", "row-convert", "row-verify"):
            r = self.recipe()
            r.dry = True
            self.refused("needs --profile v0_0_6", recipe.STAGES[s], r)
        r = self.recipe(profile="v0_0_6")
        self.refused("nothing to choose", recipe.STAGES["row-choose"], r)

    def test_the_choice_asks_for_free_card_memory(self):
        r, said = self.recipe(), []
        r.dry = True
        with mock.patch.object(recipe.Recipe, "run", lambda self, stage, cmd, **k: said.append([str(x) for x in cmd])):
            recipe.stage_row_choose(r)
        cmd, = [x for x in said if x[1].endswith("row_choice.py")]
        self.assertEqual(cmd[cmd.index("--min-free-mib") + 1], str(CONFIG["language_row"]["min_free_mib"]))
        self.assertGreater(CONFIG["language_row"]["min_free_mib"], 7300)
        with mock.patch.object(sys, "argv", ["x", *cmd[2:cmd.index("--out")], "--out", str(self.dir / "o")]), mock.patch.object(ch.rc, "read_rows", lambda p: []), \
             mock.patch.object(ch, "Choice") as made:
            ch.main()
        self.assertEqual(made.call_args.args[7], CONFIG["language_row"]["min_free_mib"])

    def test_bake_does_not_write_into_a_model_that_is_linked(self):
        (at := self.dir / "work" / "train" / "spk").mkdir(parents=True)
        (at / "final_merged").symlink_to(self.dir / "model", target_is_directory=True)
        r = self.recipe()
        with mock.patch.object(recipe.Recipe, "run", lambda *a, **k: self.fail("bake ran")):
            self.refused("is a link to a model from somewhere else", recipe.stage_bake, r)

    def test_convert_alone_waits_for_the_row(self):
        self.refused("or set [language_row].add = false for Cantonese alone", recipe.stage_convert, self.recipe())

    def test_the_voice_is_the_one_that_was_trained(self):
        def mine(cfg):
            cfg["train"]["speaker_name"], cfg["bake"]["voices"], cfg["eval"]["voices"], cfg["convert"]["key"] = "me", {"me": 3000}, ["me"], "k"
        r = self.recipe(mine)
        self.assertEqual((recipe.row_table(r)["voice"], recipe.row_gguf(r, "start").name), ("me", "k-row-start"))
        self.assertEqual(recipe.lacks(r), ([], []))
        self.assertEqual(recipe.row_steps(r.cfg["language_row"]), [100, 200, 300])
        self.assertEqual(recipe.row_steps({"train": {"checkpoint_every": 100, "steps": 250}}), [100, 200, 250])


if __name__ == "__main__":
    unittest.main()

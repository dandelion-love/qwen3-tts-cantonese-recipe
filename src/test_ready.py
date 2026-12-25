"""The way to a release on made-up files, on the CPU: convert's folders, one arm for every file, the listening page, the listener's
answers and the table of `recipe.py ready`. Each fault that `ready` has to refuse is planted here.

    python src/test_ready.py
"""
import contextlib
import copy
import io
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import build_ab_page as bab  # noqa: E402
import build_story_page as story  # noqa: E402
import listened  # noqa: E402
import ready  # noqa: E402
import recipe  # noqa: E402
import render_short  # noqa: E402
import render_story as rs  # noqa: E402
import verdicts  # noqa: E402

VOICE, RATE = "hk_voice_343", 8000
NAMES = {"chinese": 1, "english": 2, "mandarin": 3}


def talker(path: Path, voices=(VOICE,), names=NAMES, word: str = "", types=(8,)) -> Path:
    """The head of a model file, with its voices, its languages and the ggml type of each tensor (8 is 8-bit, 2 is 4-bit)."""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()  # noqa: E731
    kv = [("general.name", 8, text(word)),
          ("qwen3-tts.codec.speaker_names", 9, struct.pack("<IQ", 8, len(voices)) + b"".join(map(text, voices))),
          (recipe.module("gguf_backend")._LANG_NAMES_KEY, 9, struct.pack("<IQ", 8, len(names)) + b"".join(map(text, names))),
          (recipe.module("gguf_backend")._LANG_ROWS_KEY, 9, struct.pack("<IQ", 5, len(names)) + b"".join(struct.pack("<i", x) for x in names.values()))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(types), len(kv)) + b"".join(text(k) + struct.pack("<I", t) + v for k, t, v in kv)
                     + b"".join(text(f"blk.{i}.weight") + struct.pack("<IQQIQ", 2, 32, 4, t, 64 * i) for i, t in enumerate(types)))
    return path


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        env = mock.patch.dict("os.environ", {"QWEN_TTS_GGUF_CACHE": str(self.tmp / "gguf")})
        env.start()
        self.addCleanup(env.stop)
        self.r = r = recipe.Recipe(ROOT / "recipe.toml", False)
        r.cfg = copy.deepcopy(r.cfg)
        r.cfg["set_aside"] = []
        r.cfg["bake"]["voices"] = {VOICE: 3000}
        r.paths = {"work": str(self.tmp / "work"), "store": str(self.tmp / "store"), "baseline_gguf": str(self.tmp / "first"), "eval_prose": str(self.tmp / "prose"),
                   "base_voice_gguf": str(self.tmp / "base")}
        self.eight, self.four = (self.tmp / "gguf" / f"recipe-h1{x}" / f"qwen-talker-recipe-h1{y}.gguf" for x, y in (("", "-q8_0"), ("-q4_0", "-q4_0")))
        self.first = talker(self.tmp / "first/qwen-talker-first.gguf", ("hk_cantonese_speaker",), word="first")
        self.base = talker(self.tmp / "base/qwen-talker-base.gguf", word="base")
        pin = mock.patch.object(verdicts, "FIRST_SHA256", recipe.sha256(self.first))
        pin.start()
        self.addCleanup(pin.stop)

    def files(self, **k):
        talker(self.eight, word="eight", **k)
        talker(self.four, word="four", types=(8, 2), **k)

    def quiet(self, f, *a, **k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            f(*a, **k)
        return out.getvalue()

    def refused(self, what, f, *a, **k):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(out):
            f(*a, **k)
        self.assertIn(what, str(e.exception))
        return out.getvalue()


class Folders(Case):
    def convert(self):
        r = self.r
        r.cfg["language_row"]["add"] = False        # with the row: src/test_added_row.py, OwnRow
        export = recipe.export_dir(r)
        export.mkdir(parents=True, exist_ok=True)
        (export / "model.safetensors").write_bytes(b"weights")
        (export / "config.json").write_text(json.dumps({"tts_model_size": "1b7", "talker_config": {"spk_id": {VOICE: 3000}}}), encoding="utf-8")

        def run(stage, cmd):
            if "--convert" in map(str, cmd):
                talker(self.eight, word="eight")
                (self.eight.parent / "qwen-tokenizer-12hz-q8_0.gguf").write_bytes(b"codec")
            else:
                self.assertTrue(Path(cmd[3]).parent.is_dir(), "the 4-bit file's folder is there before it is written")
                talker(Path(cmd[3]), word="four")
        r.run = run
        return self.quiet(recipe.stage_convert, r)

    def test_every_folder_that_convert_makes_can_be_rendered(self):
        self.convert()
        for c in recipe.candidates(self.r):
            self.assertEqual(render_short.talker(c["folder"]), c["talker"])
        self.assertEqual([a[0] for a in recipe.arms(self.r)], [VOICE, f"{VOICE}-q4_0", "V1"])

    def test_a_4_bit_file_of_an_earlier_convert_leaves_the_8_bit_folder(self):
        old = talker(self.eight.parent / self.four.name, word="old")
        self.convert()
        self.assertFalse(old.exists())
        self.assertEqual(render_short.talker(self.eight.parent), self.eight)

    def test_the_names_and_hashes_that_verify_reads_stay_in_one_list(self):
        self.convert()
        sums = dict(reversed(x.split()) for x in (self.eight.parent / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
        self.assertEqual(sums, {self.eight.name: recipe.sha256(self.eight), self.four.name: recipe.sha256(self.four),
                                "qwen-tokenizer-12hz-q8_0.gguf": recipe.sha256(self.eight.parent / "qwen-tokenizer-12hz-q8_0.gguf")})
        self.r.prof, self.r.profile = {"release": sums}, "x"
        self.assertEqual(self.quiet(recipe.stage_verify, self.r).count(" match "), 3)
        self.r.prof = {"release": {**sums, self.four.name: "0" * 64}}
        self.refused("does not match", recipe.stage_verify, self.r)

    def test_a_file_that_is_not_there_is_named(self):
        self.refused("run `recipe.py convert` again", recipe.arms, self.r)

    def test_render_makes_the_clips_of_both_files(self):
        self.files()
        seen = []
        self.r.paths["eval_lines"] = str(self.tmp / "lines.jsonl")
        (self.tmp / "lines.jsonl").write_text("{}\n", encoding="utf-8")
        self.r.run = lambda stage, cmd: seen.append([str(c) for c in cmd])
        self.quiet(recipe.stage_render, self.r)
        gguf = {c[c.index("--arm") + 1]: c[c.index("--gguf") + 1] for c in seen if "--gguf" in c}
        self.assertEqual(gguf, {VOICE: str(self.eight.parent), f"{VOICE}-q4_0": str(self.four.parent), "V1": str(self.tmp / "first")})
        self.assertIn(f"{VOICE}-q4_0={self.four.parent}:{VOICE}", seen[-1])


    def test_a_baseline_that_is_the_build_itself(self):
        self.files()
        self.r.paths["baseline_gguf"] = str(self.eight.parent)
        self.refused("names qwen-talker-recipe-h1-q8_0.gguf itself", recipe.arms, self.r)
        self.refused("names qwen-talker-recipe-h1-q8_0.gguf itself", recipe.stage_render, self.r)

    def short(self, **sha):
        for arm, x in sha.items():
            p = self.r.work / "eval/short" / arm.replace("four", f"{VOICE}-q4_0").replace("eight", VOICE) / "run.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"talker": f"{arm}.gguf", "talker_sha256": x * 64, "lines_sha256": "b" * 64}), encoding="utf-8")

    def test_the_gate_refuses_clips_of_one_file_on_both_sides(self):
        self.files()
        measured = mock.patch.object(recipe, "ingest_short", side_effect=AssertionError("nothing may be measured"))
        now = mock.patch.object(recipe, "baseline", lambda r: {"name": "V1.gguf", "sha256": "f" * 64})
        now.start()
        self.addCleanup(now.stop)
        for same in ("eight", "four"):
            self.short(**{"eight": "a", "four": "c", "V1": "f", same: "f"})
            with self.subTest(same=same), measured:
                self.refused("are from one file", recipe.stage_gate, self.r)
        self.refused("are from one file", recipe.record_gate, self.r, VOICE, self.dest(), f"{VOICE}-q4_0")

    def dest(self):
        p = self.tmp / "gate.json"
        p.write_text(json.dumps({"tests": {"A4_cer": {"vetoed": False}}}), encoding="utf-8")
        return p

    def test_the_short_clips_name_the_file_that_made_them(self):
        """render_short.py itself writes run.json, here with nothing to render."""
        self.files()
        lines = self.tmp / "lines.jsonl"
        lines.write_text('{"digest": "a", "text": "x"}\n', encoding="utf-8")
        for arm, folder, voice in recipe.arms(self.r):
            self.quiet(render_short.render, arm, folder, lines, self.r.work / "eval/short", 0, voice, 1)
            self.assertEqual(recipe.short_run(self.r, arm)["talker_sha256"], recipe.sha256(render_short.talker(folder)))
        self.quiet(recipe.record_gate, self.r, VOICE, self.dest(), f"{VOICE}-q4_0")
        x, = verdicts.read_all(self.r.work / "records")
        self.assertEqual((x["file"]["sha256"], x["material"]["sha256"]), (recipe.sha256(self.four), recipe.sha256(lines)))


# ------------------------------------------------------------------------------------------------------------ the table
class Table(Case):
    """Records are written as the tests write them, and `recipe.py ready` itself reads them."""
    real = staticmethod(recipe.material_of)

    def setUp(self):
        super().setUp()
        self.files()
        self.material = {"gate": "a" * 64, "endings": "b" * 64, "listening": "b" * 64, "languages": "c" * 64}
        m = mock.patch.object(recipe, "material_of", lambda r, test: self.material[test] and {"what": "x", "sha256": self.material[test]})
        m.start()
        self.addCleanup(m.stop)

    def record(self, test, file, voice=VOICE, words=None, set_aside=None, eight=None, against=()):
        parts = words or ({"english": "pass", "mandarin": "pass", "cantonese": "pass"} if test == "languages" else {ready.DECISION: "pass", ready.SAME: "pass"} if test == "listening" else {"x": "pass"})
        if test == "languages" and not words:
            parts = {x: "pass" for x in self.needed(file)}
        with_ = {verdicts.EIGHT: eight} if eight else {verdicts.FIRST: recipe.sha256(self.first)}
        with_ |= {verdicts.BASE: recipe.sha256(self.base), verdicts.FIRST: recipe.sha256(self.first)} if test == "languages" else {}
        with_ |= dict(against)
        verdicts.write(self.r.work / "records", test=test, file={"name": file.name, "sha256": recipe.sha256(file)}, voice=voice, languages=[], report="r", recipe_commit="c",
                       parts={k: {"word": w, "why": "because", "numbers": {}} for k, w in parts.items()}, set_aside=set_aside, material={"what": "x", "sha256": self.material[test]},
                       rule=recipe.rule_of(self.r, test), against=[{"what": w, "name": "n", "sha256": s, "voice": voice} for w, s in with_.items() if s])

    def needed(self, file):
        import language_check as lc
        ask, left = lc.asked(ready.language_names(recipe.module("gguf_backend"), file), self.r.cfg["languages"]["meant"])
        return [*ask, *left]

    def all(self, *files, but=()):
        for f in files or (self.eight, self.four):
            for t in ready.TESTS:
                if t not in but:
                    self.record(t, f, eight=recipe.sha256(self.eight) if f == self.four and t in ("endings", "languages") else None)

    def rows(self):
        x = json.loads((self.r.work / "records/ready.json").read_text(encoding="utf-8"))
        return {(("4" if r["name"] == self.four.name else "8"), r["voice"], r["test"]): r for r in x["rows"]}

    def not_ready(self, *open_):
        """Refused, and for exactly these rows."""
        said = self.refused("NOT READY", recipe.stage_ready, self.r)
        self.assertEqual({k: r["result"] for k, r in self.rows().items() if r["open"]}, dict(open_))
        return said

    def test_a_build_that_passed_everything_is_ready(self):
        self.all()
        said = self.quiet(recipe.stage_ready, self.r)
        self.assertIn("READY", said)
        self.assertEqual({r["tested"] for r in self.rows().values()}, {recipe.sha256(self.eight), recipe.sha256(self.four)})

    def test_nothing_tested_gives_the_whole_list_in_order(self):
        said = self.not_ready(*(((f, VOICE, t), "missing") for f in "84" for t in ready.TESTS))
        steps = re.findall(r"^  \d+\. .*?recipe\.py (\S+)", said, re.M)
        self.assertEqual(steps, ["render", "gate", "endings", "languages", "pages", "listened", "listened", "ready"])

    def test_the_4_bit_file_with_only_the_8_bit_files_results(self):
        self.all(self.eight)
        said = self.not_ready(*((("4", VOICE, t), "missing") for t in ready.TESTS))
        self.assertNotIn("the 8-bit file with", said.split("TO DO")[1])

    def test_a_rebuilt_file_has_no_test(self):
        self.all()
        talker(self.four, word="four, built again")
        self.not_ready(*((("4", VOICE, t), "stale") for t in ready.TESTS))
        self.assertNotEqual(self.rows()["4", VOICE, "gate"]["tested"], recipe.sha256(self.four))

    def test_a_rebuilt_8_bit_file_makes_the_4_bit_files_comparison_stale(self):
        self.all()
        talker(self.eight, word="eight, built again")
        self.all(self.eight)
        self.not_ready((("4", VOICE, "endings"), "stale"), (("4", VOICE, "languages"), "stale"))

    def test_a_4_bit_file_that_was_asked_again_without_its_8_bit_file(self):
        self.all()
        for t in ("endings", "languages"):
            self.record(t, self.four, words={x: "veto" for x in self.needed(self.four)}, eight=recipe.sha256(self.eight))
            self.record(t, self.four)
        said = self.not_ready((("4", VOICE, "endings"), "stale"), (("4", VOICE, "languages"), "stale"))
        self.assertEqual(said.count("it was not compared with its 8-bit file: run it without --files, and it takes both files"), 2)
        self.assertNotIn("--q8", said)
        said = self.refused("NOT READY", recipe.stage_ready, self.r, [self.eight, self.four], self.eight)
        self.assertEqual(said.count("it was not compared with its 8-bit file: run it with --q8"), 2, "files that somebody named")
        # and when it passes with it, the table still says what came before
        for t in ("endings", "languages"):
            self.record(t, self.four, eight=recipe.sha256(self.eight))
        said = self.quiet(recipe.stage_ready, self.r)
        self.assertEqual(len(re.findall(r"this test rejected this very file before, on \d{4}-\d\d-\d\d, compared with its 8-bit file", said)), 2)
        self.assertEqual([k for k, r in self.rows().items() if any("rejected" in n for n in r["notes"])], [("4", VOICE, "endings"), ("4", VOICE, "languages")])

    def test_a_4_bit_file_that_is_named_without_its_8_bit_file(self):
        self.all()
        self.refused("Name the 8-bit file with --q8", recipe.stage_ready, self.r, [self.eight, self.four])
        self.refused("is not an 8-bit file", recipe.stage_ready, self.r, [self.four], self.four)
        self.assertIn("READY", self.quiet(recipe.stage_ready, self.r, [self.eight, self.four], self.eight))

    def ready_or(self, *a, **k):
        """What `ready` prints, and what it ends with."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                recipe.stage_ready(self.r, *a, **k)
            except SystemExit as e:
                return f"{out.getvalue()}\n{e}"
        return out.getvalue()

    def test_another_baseline_than_the_one_that_is_there_now(self):
        """BASELINE_GGUF pointed somewhere else while one test ran. The label says v0.0.1 all the same."""
        for test, rows in (("gate", "84"), ("listening", "84"), ("languages", "84"), ("endings", "8")):
            with self.subTest(test=test):
                self.all()
                for f in rows:
                    file = self.eight if f == "8" else self.four
                    self.record(test, file, eight=recipe.sha256(self.eight) if f == "4" and test == "languages" else None, against=[("v0.0.1", "e" * 64)])
                said = self.not_ready(*(((f, VOICE, test), "stale") for f in rows))
                self.assertIn(f"it was compared with another baseline (eeeeeeeeeeee) than the one that is there now ({recipe.sha256(self.first)[:12]})", said)
                self.assertRegex(said, r"\d\. .*recipe\.py " + ("pages" if test == "listening" else test))
        self.all()
        self.record("languages", self.eight, against=[(verdicts.BASE, "e" * 64)])
        self.assertIn("another untouched base (eeeeeeeeeeee)", self.not_ready((("8", VOICE, "languages"), "stale")))
        for test, what, k in (("gate", "baseline", verdicts.FIRST), ("endings", "baseline", verdicts.FIRST), ("languages", "baseline", verdicts.FIRST), ("languages", "untouched base", verdicts.BASE)):
            with self.subTest(test=test, silent=what):
                self.all()
                self.record(test, self.eight, against=[(k, None)])
                self.assertIn(f"it does not say which {what} it was compared with", self.not_ready((("8", VOICE, test), "stale")))

    def test_a_baseline_that_is_not_there_or_is_no_release(self):
        self.all()
        older = talker(self.tmp / "older/qwen-talker-older.gguf", word="an older build")
        on = [*((f, VOICE, t) for f in "84" for t in ("gate", "languages", "listening")), ("8", VOICE, "endings")]
        for path, what in (("", "so nobody can tell whether it changed: set BASELINE_GGUF"), (str(self.tmp / "nowhere"), "0 model files"),
                           (str(older.parent), "which is not v0.0.1 as it was published"), (str(self.four.parent), f"names {self.four.name} itself")):
            with self.subTest(path=path), mock.patch.dict(self.r.paths, {"baseline_gguf": path}):
                said = self.not_ready(*((k, "stale") for k in on))
                self.assertIn(what, said)
                self.assertEqual(re.findall(r"^  \d+\. (?:.*?recipe\.py )?(Set \S+|\S+)", said, re.M), ["Set BASELINE_GGUF", "ready"])

    def test_a_baseline_of_your_own_needs_its_hash_and_a_reason(self):
        older = talker(self.tmp / "older/qwen-talker-older.gguf", word="an older build")
        self.r.paths["baseline_gguf"], e = str(older.parent), self.r.cfg["eval"]
        self.refused("[eval].own_baseline", recipe.arms, self.r)
        for own, what in (({"sha256": "f" * 64, "reason": "We go on from it."}, "is not v0.0.1"), ({"sha256": recipe.sha256(older), "reason": "ok"}, "without a reason")):
            e["own_baseline"] = own
            self.refused(what, recipe.arms, self.r)
        e["own_baseline"] = {"sha256": recipe.sha256(older), "reason": "We go on from it."}
        self.assertEqual(recipe.arms(self.r)[-1][1], older.parent)
        self.assertEqual(recipe.baseline(self.r)["what"], verdicts.OWN)
        self.all()
        self.not_ready(*((k, "stale") for k in [*((f, VOICE, t) for f in "84" for t in ("gate", "languages", "listening")), ("8", VOICE, "endings")]))
        for f in (self.eight, self.four):
            for t in ready.TESTS:
                eight = recipe.sha256(self.eight) if f == self.four and t in ready.BY_EIGHT else None
                self.record(t, f, eight=eight, against=[(verdicts.FIRST, None)] + ([] if eight and t == "endings" else [(verdicts.OWN, recipe.sha256(older))]))
        said = self.quiet(recipe.stage_ready, self.r)
        self.assertIn("The baseline: a baseline of your own, qwen-talker-older.gguf", said)
        self.assertIn("Reason: We go on from it.", said)
        self.assertIn("Say that on the model page", said)

    def test_the_published_file_is_the_baseline_without_a_word(self):
        self.all()
        said = self.quiet(recipe.stage_ready, self.r)
        self.assertIn(f"The baseline: v0.0.1, qwen-talker-first.gguf, {recipe.sha256(self.first)[:12]}\n", said)
        self.assertIn("nothing here checks that it is untrained", said)

    def test_clips_beside_another_baseline_are_not_there(self):
        """The to-do list has to say render, or the gate would refuse the old clips for ever."""
        self.all(but=("gate",))
        p = lambda arm: self.r.work / "eval/short" / arm / "run.json"  # noqa: E731
        for arm, f in ((VOICE, self.eight), (f"{VOICE}-q4_0", self.four), ("V1", self.first)):
            p(arm).parent.mkdir(parents=True, exist_ok=True)
            p(arm).write_text(json.dumps({"talker": f.name, "talker_sha256": recipe.sha256(f), "lines_sha256": "b" * 64}), encoding="utf-8")
        open_ = [((f, VOICE, "gate"), "missing") for f in "84"]
        self.assertNotIn("recipe.py render", self.not_ready(*open_))
        self.assertEqual(recipe.not_itself(self.r, VOICE)[1]["talker"], self.first.name)
        p("V1").write_text(json.dumps({"talker": "older.gguf", "talker_sha256": "e" * 64, "lines_sha256": "b" * 64}), encoding="utf-8")
        self.assertIn("recipe.py render", self.not_ready(*open_))
        self.refused("the baseline's clips are from older.gguf (eeeeeeeeeeee)", recipe.not_itself, self.r, VOICE)

    # a 4-bit file that is published alone ---------------------------------------------------------------------------
    def alone(self, result, *parts, **k):
        """`ready` for the 4-bit file alone."""
        said = self.ready_or([self.four], self.eight)
        rows = self.rows()
        self.assertEqual({t: rows["4", VOICE, t]["result"] for t in ready.TESTS if rows["4", VOICE, t]["result"] != "pass"}, result, said)
        for p in parts:
            self.assertIn(p, said)
        self.assertEqual("NOT READY" in said, any(v != "set aside" for v in result.values()))
        return said

    def test_a_4_bit_file_alone_with_an_8_bit_file_that_passed(self):
        self.all()
        self.assertIn("READY: every file", self.alone({}))

    def test_a_4_bit_file_alone_whose_8_bit_file_did_not_pass(self):
        self.all()
        for t in ready.BY_EIGHT:
            other = {"endings": "languages", "languages": "endings"}[t]
            self.record(other, self.eight)
            self.record(t, self.eight, words={"english": "veto", "mandarin": "pass", "cantonese": "pass"})
            said = self.alone({t: "rejected"}, f"its 8-bit file, {self.eight.name} ({recipe.sha256(self.eight)[:12]}), has to get through this test as well", "It is: rejected",
                              "its 8-bit file: english: rejected, because", f"1. {t}, {self.eight.name}, the 8-bit file of {self.four.name}, with {VOICE}: the test refuses this file")
            self.assertNotIn(f"recipe.py {t}", said)
        self.record("languages", self.eight)
        self.alone({}, "its 8-bit file: this test rejected this very file before")
        self.material["endings"] = "d" * 64                     # both files' endings are of another text now
        self.record("endings", self.four, eight=recipe.sha256(self.eight))
        self.alone({"endings": "stale"}, f'recipe.py endings --files "{self.eight}"    for')

    def test_a_4_bit_file_alone_whose_8_bit_file_nobody_tested(self):
        self.all(self.four)
        said = self.alone({"endings": "missing", "languages": "missing"}, f'recipe.py endings --files "{self.eight}"    for', f'recipe.py languages --files "{self.eight}"    for',
                          f'recipe.py ready --files "{self.four}" --q8 "{self.eight}"    again')
        self.assertNotIn("recipe.py gate", said, "the 8-bit file is not published, so only what the 4-bit one leans on is asked for")

    def test_a_4_bit_file_alone_whose_8_bit_files_loss_is_set_aside(self):
        self.all()
        self.record("endings", self.eight, words={"lost endings": "veto", "failed clips": "pass"})
        self.aside(test="endings", part="lost endings", reason="The page names this loss.")
        self.alone({"endings": "set aside"}, f"lost endings (veto) of its 8-bit file, {self.eight.name}", "Reason: The page names this loss.", "1 that the owner of the release set aside")
        self.aside(test="endings", part="*", files=[recipe.sha256(self.four)], reason="It is not published.")
        self.alone({"endings": "set aside"})

    # what kind of file it is ----------------------------------------------------------------------------------------
    def test_the_file_after_q8_has_to_be_an_8_bit_one(self):
        other = talker(self.tmp / "x/qwen-talker-other-q8_0.gguf", word="4-bit under an 8-bit name", types=(8, 2))
        full = talker(self.tmp / "x/qwen-talker-other-f16.gguf", word="16-bit", types=(1,))
        self.r.run = lambda *a: self.fail("nothing may start")
        self.r.paths["fleurs"] = str(self.tmp)
        for stage in (recipe.stage_ready, recipe.stage_endings, recipe.stage_languages):
            for files, q8 in (([self.eight], self.four), ([self.four], other), ([self.four], full)):
                with self.subTest(stage=stage.__name__, q8=q8.name):
                    self.refused("is not an 8-bit file", stage, self.r, files, q8)
        self.refused("no model file at", recipe.stage_ready, self.r, [self.four], self.tmp / "gone.gguf")

    def test_an_8_bit_file_is_never_compared_with_an_8_bit_file(self):
        copy_ = talker(self.tmp / "x/qwen-talker-copy-q8_0.gguf", word="another 8-bit file")
        got = recipe.files_to_test(self.r, [self.eight, self.four], copy_)
        self.assertEqual([x["made_from"] for x in got], [None, str(copy_)])

    def test_the_untouched_base_may_not_be_a_build_or_the_baseline(self):
        self.r.paths["fleurs"] = str(self.tmp)
        ran = []
        self.r.run = lambda stage, cmd: ran.append(Path(cmd[1]).name)
        for f in (self.four, self.eight, self.first):
            with self.subTest(f=f.name), mock.patch.dict(self.r.paths, {"base_voice_gguf": str(f)}):
                self.refused(f"BASE_VOICE_GGUF names {f.name}", recipe.stage_languages, self.r)
        self.assertNotIn("language_check.py", ran)

    def test_a_file_that_was_compared_with_itself(self):
        for test in ("gate", "endings", "languages", "listening"):
            with self.subTest(test=test):
                self.all()
                self.record(test, self.eight, against=[(verdicts.FIRST, recipe.sha256(self.eight))])
                said = self.not_ready((("8", VOICE, test), "not shown"))
                self.assertIn("it was compared with itself: v0.0.1 was this very file. Set BASELINE_GGUF to v0.0.1", said)

    def test_material_that_nobody_can_read_any_more(self):
        """The real material_of: one path after another is taken away."""
        self.r.paths.update(eval_lines=str(self.tmp / "lines.jsonl"))
        (self.tmp / "lines.jsonl").write_text("{}\n", encoding="utf-8")
        (self.tmp / "prose").mkdir()
        (self.tmp / "prose/1.txt").write_text("title\n\nx\n", encoding="utf-8")
        folder, one = self.r.work / "languages", [{"id": "x", "language": "english", "look": 1, "text": "y", "person_sha256": "p"}]
        folder.mkdir(parents=True)
        ll = recipe.module("language_lines")
        (folder / "lines.jsonl").write_text(json.dumps(one[0]) + "\n", encoding="utf-8")
        about = json.dumps({"lines": 1, "source": {"what": "x"}, "sha256": ll.material(one)})
        with mock.patch.object(recipe, "material_of", self.real):
            (folder / "lines.json").write_text(about, encoding="utf-8")
            self.material = {t: recipe.material_of(self.r, t)["sha256"] for t in ready.TESTS}
            self.all()
            self.assertIn("READY", self.quiet(recipe.stage_ready, self.r))
            for path, name, tests in (("eval_lines", "EVAL_LINES", ["gate"]), ("eval_prose", "EVAL_PROSE", ["endings", "listening"])):
                for gone in ("", str(self.tmp / "nowhere")):
                    with self.subTest(path=path, gone=gone), mock.patch.dict(self.r.paths, {path: gone}):
                        said = self.not_ready(*(((f, VOICE, t), "stale") for f in "84" for t in tests))
                        self.assertIn(f"so nobody can tell whether {'they' if tests == ['gate'] else 'it'} changed: set {name}", said)
                        self.assertEqual(re.findall(r"^  \d+\. (?:.*?recipe\.py )?(\S+)", said, re.M), ["Set", "ready"])
            for broken in (None, "{", about.replace(ll.material(one), "0" * 64)):
                with self.subTest(broken=broken):
                    (folder / "lines.json").unlink()
                    if broken:
                        (folder / "lines.json").write_text(broken, encoding="utf-8")
                    said = self.not_ready(*(((f, VOICE, "languages"), "stale") for f in "84"))
                    self.assertRegex(said, r"1\. \S+ recipe\.py languages")
                    (folder / "lines.json").write_text(about, encoding="utf-8")

    def test_another_rule_or_material(self):
        self.all()
        self.material["gate"] = "d" * 64
        self.r.cfg["endings"]["rule"]["stop"] = 10
        self.not_ready(*(((f, VOICE, t), "stale") for f in "84" for t in ("gate", "endings")))

    def test_a_second_voice_that_the_file_lists_and_nobody_tested(self):
        self.files(voices=(VOICE, "hk_voice_777"))
        self.all()
        said = self.not_ready(*(((f, "hk_voice_777", t), "missing") for f in "84" for t in ready.TESTS))
        self.assertIn("lists the voice hk_voice_777", said)
        self.assertNotIn("recipe.py gate", said)

    def test_a_language_with_no_result(self):
        self.all(but=("languages",))
        self.record("languages", self.eight)
        self.record("languages", self.four, words={x: "pass" for x in self.needed(self.four) if x != "english"}, eight=recipe.sha256(self.eight))
        said = self.not_ready((("4", VOICE, "languages"), "missing"))
        self.assertIn("english: the file lists it and it has no result", said)

    def test_a_rejected_and_an_open_test(self):
        self.all(but=("gate",))
        self.record("gate", self.eight, words={"A4_cer": "veto", "A5_tone": "pass"})
        self.record("gate", self.four, words={"A4_cer": "not shown"})
        said = self.not_ready((("8", VOICE, "gate"), "rejected"), (("4", VOICE, "gate"), "not shown"))
        self.assertIn("  1. gate, the 8-bit file", said)

    def test_nobody_listened(self):
        self.all(but=("listening",))
        self.not_ready(*(((f, VOICE, "listening"), "missing") for f in "84"))

    def test_the_owner_has_not_decided(self):
        self.all(but=("listening",))
        for f in (self.eight, self.four):
            self.record("listening", f, words={ready.DECISION: "not shown", "the answers": "pass", ready.SAME: "pass"})
        said = self.not_ready(*(((f, VOICE, "listening"), "not shown") for f in "84"))
        self.assertEqual(re.findall(r"^  \d+\. .*?recipe\.py (\S+)", said, re.M), ["listened", "ready"])

    def aside(self, **k):
        self.r.cfg["set_aside"] = [{"test": "gate", "part": "A7_liveliness", "voice": VOICE, "files": [recipe.sha256(self.eight)], "reason": "The room was another one.", **k}]

    def test_a_part_that_was_set_aside_without_a_reason(self):
        self.all(but=("gate",))
        self.record("gate", self.four)
        self.record("gate", self.eight, words={"A7_liveliness": "veto", "A4_cer": "pass"}, set_aside={"A7_liveliness": None})
        self.not_ready((("8", VOICE, "gate"), "rejected"))
        for nothing in ("", "  ", ".", "ok"):
            self.aside(reason=nothing)
            self.assertIn("without a reason", self.not_ready((("8", VOICE, "gate"), "rejected")))
        self.aside()
        said = self.quiet(recipe.stage_ready, self.r)
        row = self.rows()["8", VOICE, "gate"]
        self.assertEqual((row["result"], row["open"]), ("set aside", False))
        self.assertIn("set aside by the owner of the release, not passed: A7_liveliness (veto). Reason: The room was another one.", said)
        self.assertIn("1 that the owner of the release set aside", said)

    def test_a_reason_counts_for_its_own_file_voice_and_part_alone(self):
        self.all(but=("gate",))
        self.record("gate", self.four)
        self.record("gate", self.eight, words={"A7_liveliness": "veto", "A4_cer": "pass"}, set_aside={"A7_liveliness": None})
        for other in ({"files": ["f" * 64]}, {"voice": "hk_voice_777"}, {"part": "A4_cer"}, {"test": "endings"}):
            with self.subTest(other=other):
                self.aside(**other)
                self.not_ready((("8", VOICE, "gate"), "rejected"))

    def test_a_whole_test_set_aside_is_no_pass(self):
        self.all(but=("listening", "gate"))
        self.record("listening", self.eight)
        self.record("gate", self.eight)
        self.record("gate", self.four, words={"A4_cer": "veto", "A7_liveliness": "veto", "A5_tone": "pass", "A6_runaways": "not shown"})
        self.r.cfg["set_aside"] = [{"test": ["listening", "gate"], "part": "*", "voice": "*", "files": [recipe.sha256(self.four)[:12]], "reason": "It is not published."}]
        said = self.quiet(recipe.stage_ready, self.r)
        self.assertEqual(self.rows()["4", VOICE, "listening"]["result"], "set aside")
        self.assertIn("Reason: It is not published.", said)
        self.assertIn("its own result: veto; rejected: A4_cer, A7_liveliness; not shown: A6_runaways", said)
        self.assertIn("nobody made this test on this file", said)

    def test_a_forgotten_line_sets_nothing_aside(self):
        self.all()
        for key in ("part", "voice"):
            self.aside()
            del self.r.cfg["set_aside"][0][key]
            self.refused(f'does not say which {key}. Name it, or write {key} = "*"', recipe.stage_ready, self.r)

    def test_a_page_without_same_clip_cards_says_so(self):
        self.all()
        self.assertNotIn("same-clip", self.quiet(recipe.stage_ready, self.r))
        self.record("listening", self.eight, words={ready.DECISION: "pass", "the answers": "pass"})
        self.assertIn("the page had no same-clip cards", self.quiet(recipe.stage_ready, self.r))
        self.assertEqual((ready.DECISION, ready.SAME), (listened.DECISION, listened.SAME))

    def test_an_entry_that_cannot_be_read_is_refused(self):
        for bad, what in (({"files": []}, "needs files"), ({"files": ["*"]}, "needs files"), ({"test": "tone"}, "needs test"), ({"who": "me"}, "unknown keys")):
            self.aside(**bad)
            self.refused(what, recipe.stage_ready, self.r)

    def test_the_entry_in_recipe_toml(self):
        some = ready.decisions(recipe.Recipe(ROOT / "recipe.toml", False).cfg["set_aside"])
        self.assertTrue(all(d["reason"] for d in some))
        self.assertFalse(any(ready.meant(d, "gate", recipe.sha256(self.eight), VOICE) for d in some), "it says nothing about another build")
        a7, = [d["reason"] for d in some if d["part"] == "A7_liveliness" and d["files"] == ["4eb27e5a3434d15ca818814b8e4f0f1941716654afb8543866732b62f9227041"]]
        page = (ROOT / "docs/release-gate.md").read_text(encoding="utf-8")
        db, = re.findall(r"The released v0\.0\.5, a later training of the same recipe, reads (\S+) dB narrower", page)
        self.assertIn(f"The loudness range is {db} dB narrower", a7, "the released file's own number, not that of the build before it")


# ----------------------------------------------------------------------------------------------------------- the pages
class Pages(Case):
    def setUp(self):
        super().setUp()
        self.files()
        import soundfile as sf
        signs = [chr(0x4E00 + i) for i in range(600)]
        prose, final = self.tmp / "prose", self.r.work / "eval/prose-final"
        prose.mkdir()
        paras = ["".join(signs[20 * i:20 * i + 12]) + chr(0x3002) for i in range(14)]
        (prose / "1.txt").write_text("title\n\n" + "\n".join(paras) + "\n", encoding="utf-8", newline="\n")
        (prose / "about.json").write_text("{}", encoding="utf-8")
        man = {"texts": {"1": {"sha256": recipe.sha256(prose / "1.txt")}}, "rule": {"chunk_hi": 45, "max_redraw": 0}, "arms": {}}
        for n, (arm, folder, voice) in enumerate(recipe.arms(self.r)):
            t = render_short.talker(folder)
            y = np.sin(np.arange(1600 * 14) * (0.1 + n / 10)).astype("float32") * 0.3
            y *= np.repeat(np.linspace(0.3, 1, 14), 1600).astype("float32")
            (final / arm).mkdir(parents=True)
            sf.write(final / arm / "1.flac", y, RATE)
            man["arms"][arm] = {"talker": t.name, "talker_sha256": recipe.sha256(t), "speaker": voice, "stories": {"1": {"flac": f"{arm}/1.flac", "chunks": [
                {"i": i, "text": c["text"], "span": [1600 * i, 1600 * i + 1600], "first_draw_defect": None} for i, c in enumerate(rs.plan(paras, 45))]}}}
        self.final = final
        for d in (final, final.with_name("prose")):
            d.mkdir(exist_ok=True)
            (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")

        def run(stage, cmd):
            self.assertIn("build_story_page.py", str(cmd[1]))
            with mock.patch.object(sys, "argv", [*map(str, cmd[1:]), "--no-viz"]):
                story.main()
        self.r.run = run

    def key(self):
        return json.loads((self.r.work / "pages/recipe-listen/key.json").read_text(encoding="utf-8"))

    def code(self, key, same="s", rates=None, other="a"):
        """Answers of a listener: `same` on every same-clip card."""
        kinds = [t.get("kind") == "same" for t in key["trials"]]
        r = ["".join(f"{x}{v}" for x, v in zip("ABC", (rates or "333") if k else "543")) for k in kinds]
        return (f"{key['bm']}:" + "".join(same if k else other for k in kinds) + "|M=" + ",".join("A0" for _ in kinds) + "|N=" + "|R=" + ",".join(r))

    def test_same_clip_cards_are_the_same_clip_and_are_counted(self):
        self.quiet(recipe.stage_pages, self.r)
        key = self.key()
        some = [t for t in key["trials"] if t.get("kind") == "same"]
        self.assertEqual((len(some), len(key["trials"])), (4, 14))
        for t in key["trials"]:
            self.assertEqual(len({t["sha256"][x] for x in "ABC"}), 1 if t.get("kind") == "same" else 3)
        page = (self.r.work / "pages/recipe-listen/page.html").read_text(encoding="utf-8")
        self.assertIn("4 of the 14 cards play one clip on every side", page)
        for answers, n in ((self.code(key), 0), (self.code(key, same="b"), 4), (self.code(key, same="?"), 0), (self.code(key, rates="335"), 4)):
            got = bab.parse_code(answers, key)
            self.assertEqual(got["same_clip"], {"cards": 4, "answered": 4, "called_different": n})
            self.assertEqual({r["pos"] for r in got["rows"] if "called_different" in r}, {t["pos"] for t in some})
            self.assertFalse([r for r in got["rows"] if "called_different" in r and ("arms" in r or r["ratings_by_arm"] or r["marks_by_arm"])])
        x = listened.counted(bab.parse_code(self.code(key, same="a"), key)["rows"], VOICE)
        self.assertEqual(x["cards"], 10, "a same-clip card counts for no arm")
        self.assertLessEqual(sum(listened.counted(bab.parse_code(self.code(key, same="a"), key)["rows"], a)["read_best"] for a in key["files"]), 10)

    def test_the_code_of_a_page_without_them_reads_as_before(self):
        self.r.cfg["pages"]["same_clip"] = 0
        self.quiet(recipe.stage_pages, self.r)
        key = self.key()
        self.assertFalse([t for t in key["trials"] if "kind" in t])
        for old in ("files", "texts_sha256"):
            del key[old]                                # a key of an earlier page
        got = bab.parse_code(self.code(key), key)
        self.assertNotIn("same_clip", got)
        self.assertEqual((got["answered"], got["rows"][0]["arms"], got["rows"][0]["ratings_by_arm"][key["trials"][0]["A"]]), (14, [key["trials"][0]["A"]], 5))
        self.assertNotIn("called_different", got["rows"][0])

    def test_too_many_same_clip_cards(self):
        self.r.cfg["pages"]["same_clip"] = 5
        self.refused("leaves too few to compare", recipe.stage_pages, self.r)

    def test_no_card_plays_before_the_listener_asks(self):
        self.quiet(recipe.stage_pages, self.r)
        page = (self.r.work / "pages/recipe-listen/page.html").read_text(encoding="utf-8")
        body = page[page.index("function show("):page.index("function lightButtons(")]
        self.assertNotRegex(body.replace("addEventListener('play'", ""), r"playFrom|playSlot\((?!k\);)|\.play\(|autoplay")
        self.assertEqual(re.findall(r"show\([^;]*?(?:true|false)\)", page), [])
        self.assertEqual(len(re.findall(r"playFrom\(0\)", page)), 1, "Space alone starts a card")
        import build_pool_page
        self.assertNotIn("autoplay", Path(build_pool_page.__file__).read_text(encoding="utf-8"))

    def test_from_the_page_to_the_record(self):
        r, records = self.r, lambda: {x["file"]["name"]: x for x in verdicts.read_all(self.r.work / "records")}
        self.refused("no page was built", recipe.stage_listened, r, "recipe-listen-recipe-p1:a", [], [], None)
        self.quiet(recipe.stage_pages, r)
        key = self.key()
        self.refused("from no page", recipe.stage_listened, r, "other:abc", [], [], None)
        self.refused("nobody has listened", recipe.stage_listened, r, None, [VOICE], [], "good")
        self.quiet(recipe.stage_listened, r, self.code(key), [], [], None)
        self.assertEqual({n: (x["word"], x["parts"][listened.DECISION]["word"]) for n, x in records().items()},
                         {self.eight.name: ("not shown", "not shown"), self.four.name: ("not shown", "not shown")})
        self.refused("need --why", recipe.stage_listened, r, None, [VOICE], [], " ")
        self.quiet(recipe.stage_listened, r, None, [VOICE], [f"{VOICE}-q4_0"], "I compared them.")
        got = records()
        self.assertEqual((got[self.eight.name]["word"], got[self.four.name]["word"]), ("pass", "veto"))
        self.assertEqual(verdicts.stale(got[self.eight.name], recipe.sha256(self.eight), recipe.rule_of(r, "listening")["sha256"], recipe.material_of(r, "listening")["sha256"]), [])
        # the owner decided about those answers, and not about the ones that come later
        self.quiet(recipe.stage_listened, r, self.code(key, other="b"), [], [], None)
        got = records()
        self.assertEqual({got[n]["parts"][listened.DECISION]["word"] for n in got}, {"not shown"})
        # a listener who hears differences between equal clips has shown nothing, whatever the owner says
        self.quiet(recipe.stage_listened, r, self.code(key, same="b"), [VOICE], [], "I compared them.")
        got = records()[self.eight.name]
        self.assertEqual((got["word"], got["parts"][listened.SAME]["word"], got["parts"][listened.DECISION]["word"]), ("not shown", "not shown", "pass"))
        # a page of an older file cannot accept the new one, and is not taken for a page of the new one
        talker(self.eight, word="built again")
        self.refused("the page played another file", recipe.stage_listened, r, None, [VOICE], [], "good")
        self.refused("was not read by the files that are there now", recipe.stage_pages, r)
        self.refused("was not read by the files that are there now", recipe.stage_render, self.dry_render())

    def dry_render(self):
        self.r.run = lambda *a: None
        self.r.paths["eval_lines"] = str(self.tmp / "x")
        return self.r

    def test_unanswered_cards(self):
        self.quiet(recipe.stage_pages, self.r)
        code = self.code(self.key())
        self.quiet(recipe.stage_listened, self.r, code.replace("aaa", "---", 1), [VOICE], [], "good")
        got = {x["file"]["name"]: x for x in verdicts.read_all(self.r.work / "records")}[self.eight.name]
        self.assertEqual((got["word"], got["parts"][listened.ANSWERS]["word"]), ("not shown", "not shown"))

    def test_two_voices_get_two_pages(self):
        self.r.cfg["eval"]["voices"] = [VOICE, "second"]
        self.files(voices=(VOICE, "second"))
        self.r.dry = True
        said = []
        self.r.run = lambda stage, cmd: said.append([str(c) for c in cmd])
        self.quiet(recipe.stage_pages, self.r)
        pages = [c for c in said if "build_story_page.py" in c[1]]
        self.assertEqual([[x.split("=")[1].split(":")[0] for i, x in enumerate(c) if c[i - 1] == "--slot"] for c in pages],
                         [[VOICE, f"{VOICE}-q4_0", "V1"], ["second", "second-q4_0", "V1"]])


if __name__ == "__main__":
    unittest.main()

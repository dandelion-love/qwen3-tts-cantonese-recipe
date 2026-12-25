"""recipe.py endings on made-up models, on the CPU: no model, no download, no text of anybody. Each fault that the test has to catch is
planted here. The last class holds the counts of a real pair of files, v0.0.5's 8-bit and 4-bit talkers.

    python src/test_endings.py
"""
import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import endings as en  # noqa: E402
import language_text as lt  # noqa: E402
import recipe  # noqa: E402
import verdicts  # noqa: E402
from language_rule import NOT_SHOWN, PASS, VETO  # noqa: E402

SETTINGS = recipe.tomllib.loads((ROOT / "recipe.toml").read_text(encoding="utf-8"))["endings"]
RULE, RATE, VOICE = SETTINGS["rule"], 8000, "my_voice"
STOP, COMMA = chr(0x3002), chr(0xFF0C)
SIGNS = [c for c in map(chr, range(0x4E00, 0x5400)) if lt.units(c, "cantonese") == [c]]     # signs in a row, not words


def words(n: int, seed: int) -> str:
    """A sentence of n signs in two clauses."""
    s = random.Random(seed).sample(SIGNS, n)
    return "".join(s[:n // 2]) + COMMA + "".join(s[n // 2:]) + STOP


def prose(folder: Path, long: int = 48, short: int = 6) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for t in range(3):
        some = [words(40, 100 * t + i) for i in range(long // 3)] + [words(22, 5000 + 100 * t + i) for i in range(short // 3)]
        paras = ["".join(some[i:i + 4]) for i in range(0, len(some), 4)]
        (folder / f"{t}.txt").write_text(f"title {t}\n\n" + "\n".join(paras) + "\n", encoding="utf-8", newline="\n")
    return folder


class StandIn(en.Machine):
    """drops: {model file name: f(cut, salt, story, piece) -> signs left off}. fails: the same, for a clip that is silent."""

    def __init__(self, out, drops=None, fails=None, deaf=False):
        super().__init__(out)
        self.drops, self.fails, self.deaf, self.rendered, self.read_ = drops or {}, fails or {}, deaf, [], 0

    def lists(self, talker, sha):
        return {}, [VOICE, "first"]

    def render(self, model, readings):
        import render_story as rs
        import soundfile as sf
        for r in readings:
            to, name = Path(r["to"]), model["talker"].name
            cut = to.name.split("-")[0]
            self.rendered.append((name, to.name))
            to.mkdir(parents=True, exist_ok=True)
            stories = {}
            for s, ps in r["stories"].items():
                rows, sound, at = [], [], 0
                for i, p in enumerate(ps):
                    n, gone = len(lt.units(p["text"], "cantonese")), self.fails.get(name, lambda *a: 0)(cut, r["salt"], s, i)
                    y = np.full(n * 200, 0.0 if gone else 0.1, dtype="float32") * np.where(np.arange(n * 200) % 2, 1, -1)
                    rows.append({"i": i, "text": p["text"], "seed": rs.seed_of(s, i, p["text"], 0, r["salt"]), "first_draw_defect": None, "raw_s": len(y) / RATE, "span": [at, at + len(y)]})
                    sound.append(y)
                    at += len(y)
                sf.write(to / f"{s}.flac", np.concatenate(sound), RATE)
                stories[s] = {"sr": RATE, "chunks": rows}
            (to / "manifest.json").write_text(json.dumps({"made_by": model["sha256"], "voice": model["voice"], "cap": r["cap"], "stories": stories}), encoding="utf-8")
            self.names = {**getattr(self, "names", {}), model["sha256"][:12]: name}

    def read(self, clips, to):
        self.read_ += len(clips)
        with open(to, "a", encoding="utf-8") as fh:
            for c in clips:
                key = c["key"].split("/", 1)[1] if c.get("cut") is not None else c["key"]
                who, reading, piece = key.split("/")
                cut, salt = reading.split("-")
                story, i = piece.rsplit("-", 1)
                n = self.drops.get(self.names[who[:12]], lambda *a: 0)(cut, "" if salt == "d1" else salt, story, int(i))
                n = n if isinstance(n, tuple) else (n, n)
                gone = 0 if self.deaf else c.get("cut") or 0
                full = lt.units(c["text"], "cantonese")
                got = ["".join(full[:len(full) - k - gone]) for k in n]
                fh.write(json.dumps({"key": c["key"], "sound": c["sound"], "qwen": got[0], "sensevoice": got[1]}) + "\n")


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.prose = prose(self.tmp / "prose")
        for n in ("eight.gguf", "four.gguf", "first.gguf"):
            (self.tmp / n).write_bytes(n.encode())
        pin = mock.patch.object(verdicts, "FIRST_SHA256", en.sha_big(self.tmp / "first.gguf"))
        pin.start()
        self.addCleanup(pin.stop)
        said = mock.patch("builtins.print")
        said.start()
        self.addCleanup(said.stop)

    def refused(self, what, f, *a, **k):
        with self.assertRaises(SystemExit) as e:
            f(*a, **k)
        self.assertIn(what, str(e.exception))

    def world(self, out="run", first=True, four=True, settings=SETTINGS, **world):
        tests = [{"file": "the 4-bit file", "talker": str(self.tmp / "four.gguf"), "voice": VOICE, "made_from": str(self.tmp / "eight.gguf")}] if four else \
            [{"file": "the 8-bit file", "talker": str(self.tmp / "eight.gguf"), "voice": VOICE, "made_from": None}]
        self.machine = StandIn(self.tmp / out, **world)
        return en.Test(self.tmp / out, tests, {"talker": str(self.tmp / "first.gguf"), "voice": "first"} if first else None, self.prose, 45, settings, self.machine)

    def words(self, **world):
        t = self.world(**world).run()["tests"][0]
        self.last = t
        return tuple(t["parts"][k]["word"] for k in en.PARTS)


class Counting(Case):
    def test_an_ending_counts_only_what_is_missing_at_the_end(self):
        w = list("abcdefghij")
        for got, n in (("abcdefghij", 0), ("abcdefgh", 2), ("abcde", 5), ("", 10), ("bcdefghij", 0), ("abXdefgh", 2)):
            with self.subTest(got=got):
                self.assertEqual(en.missing_at_end(w, list(got)), n)
        self.assertLess(en.missing_at_end(w, list("abcdefghiX")), 2, "one wrong sign at the end is no lost ending")

    def test_both_recognisers_have_to_miss_it(self):
        text = words(20, 1)
        u = "".join(lt.units(text, "cantonese"))
        self.assertEqual(en.lost(text, {"qwen": u[:-5], "sensevoice": u}), 0)
        self.assertEqual(en.lost(text, {"qwen": u[:-5], "sensevoice": u[:-3]}), 3)

    def test_the_sign_test(self):
        self.assertEqual(round(en.sign_p(12, 1), 5), 0.00171)
        self.assertEqual(en.sign_p(0, 0), 1.0)

    def test_the_end_is_cut_at_the_clips_own_rate(self):
        y = np.full(RATE * 4, 0.1, dtype="float32") * np.where(np.arange(RATE * 4) % 2, 1, -1)
        text = words(40, 1)
        whole, less = en.cut_end(y, RATE, text, 0), en.cut_end(y, RATE, text, 10)
        self.assertAlmostEqual((len(whole) - len(less)) / RATE, 1.0, delta=0.05)

    def test_passages_close_where_both_cuts_do(self):
        a, b, c = words(12, 1), words(12, 2), words(40, 3)
        cuts = en.pieces({"s": [a + b + c]}, 45)
        self.assertLess(len(cuts["whole"]["s"]), len(cuts["split"]["s"]))
        of = en.passages({**cuts, "long": en.long_only(cuts, 36, 45)}, 36)
        self.assertEqual(of["split"]["s", 0], of["split"]["s", 1])
        self.assertEqual(of["whole"]["s", 0], of["split"]["s", 0])
        self.assertEqual(len(set(of["split"].values())), len(cuts["whole"]["s"]))

    def test_numbers_that_let_a_loss_through_are_refused(self):
        en.check_rule(RULE)
        for change, what in (({"alpha": [0.005, 0.0001]}, "no veto for lost endings"), ({"even_clips": 50}, "lost at every reading"), ({"margin": 0.2, "worse": 0.1}, "8 in 100"),
                             ({"alpha": [0.005, 0.2]}, "5 passages worse and 1 better is a veto"), ({"even_passages": -1}, "two equal files do not pass"),
                             ({"alpha": [0.02]}, "needs two numbers")):
            with self.subTest(change=change):
                self.refused(what, en.check_rule, {**RULE, **change})

    def test_the_first_look_passes_nothing(self):
        t = {str(i): {"pairs": 10, "lost": [0, int(i < 14)], "failed": [0, 0], "error": dict.fromkeys(en.RECOGNISERS, 0.0)} for i in range(48)}
        got = en.answer(en.compare(t, RULE), 1, RULE)
        self.assertEqual([got[k]["word"] for k in en.PARTS], [VETO, NOT_SHOWN, NOT_SHOWN])

    def test_planted_answers(self):
        good = {"0": [0] * 24, "5": [5] * 20 + [0] * 4, "9": [9] * 23 + [0]}
        self.assertIsNone(en.planted(good, RULE))
        self.assertIn("not cut are named", en.planted({**good, "0": [0] * 23 + [2]}, RULE))
        self.assertIn("5 characters", en.planted({**good, "5": [5] * 19 + [1] * 5}, RULE))
        self.assertIn("9 characters", en.planted({**good, "9": [9] * 22 + [0] * 2}, RULE))
        self.assertIn("not read", en.planted({**good, "9": [9] * 23}, RULE))


class Run(Case):
    def test_two_equal_files_pass_after_both_looks(self):
        self.assertEqual(self.words(), (PASS, PASS, PASS))
        self.assertEqual((self.last["look"], len([x for x in self.machine.rendered if x[0] == "four.gguf"])), (2, 14))
        self.assertEqual(self.last["against"][0]["what"], en.EIGHT)

    def test_a_file_that_loses_endings_of_long_pieces_is_rejected(self):
        got = self.words(drops={"four.gguf": lambda cut, salt, s, i: 3 if cut == "long" and i % 4 == 0 else 0})
        self.assertEqual((got[0], self.last["look"]), (VETO, 2))

    def test_a_heavy_loss_is_seen_at_the_first_look_and_ends_the_test(self):
        got = self.words(drops={"four.gguf": lambda cut, salt, s, i: 3 if i % 2 else 0})
        self.assertEqual((*got, self.last["look"]), (VETO, NOT_SHOWN, NOT_SHOWN, 1))
        self.assertIn("the test ended at look 1", self.last["parts"][en.FAILED]["why"])
        self.assertFalse([x for x in self.machine.rendered if x[1].startswith("long")])

    def test_what_one_recogniser_alone_misses_does_not_count(self):
        self.assertEqual(self.words(drops={"four.gguf": lambda cut, salt, s, i: (3, 0) if i % 2 else 0})[0], PASS)

    def test_a_loss_that_the_other_file_has_too_is_no_loss(self):
        same = lambda cut, salt, s, i: 3 if cut == "long" and i % 4 == 0 else 0  # noqa: E731
        self.assertEqual(self.words(drops={"four.gguf": same, "eight.gguf": same})[0], PASS)

    def test_two_pieces_lost_at_every_reading_are_no_pass(self):
        self.assertEqual(self.words(drops={"four.gguf": lambda cut, salt, s, i: 4 if cut == "long" and i in (3, 9) else 0})[0], NOT_SHOWN)

    def test_a_file_that_reads_the_middle_wrong(self):
        real = StandIn.read

        def garbled(machine, clips, to):
            before = Path(to).read_text(encoding="utf-8") if Path(to).is_file() else ""
            real(machine, clips, to)
            rows = [json.loads(x) for x in Path(to).read_text(encoding="utf-8")[len(before):].splitlines()]
            for r in rows:
                if not r["key"].startswith("cut") and machine.names[r["key"][:12]] == "four.gguf":
                    for k in en.RECOGNISERS:
                        r[k] = r[k][6:]
            Path(to).write_text(before + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with mock.patch.object(StandIn, "read", garbled):
            got = self.words()
        self.assertEqual((got[0], got[2]), (PASS, VETO))

    def test_failed_clips_end_the_test_after_the_first_reading(self):
        got = self.words(fails={"four.gguf": lambda cut, salt, s, i: i < 4})
        self.assertEqual(got, (NOT_SHOWN, VETO, NOT_SHOWN))
        self.assertEqual([x[1] for x in self.machine.rendered if x[0] == "four.gguf"], ["split-d1"])

    def test_recognisers_that_do_not_hear_the_cut_show_nothing(self):
        self.assertEqual(self.words(deaf=True), (NOT_SHOWN,) * 3)
        self.assertIn("known answers", self.last["parts"][en.LOST]["why"])
        self.assertFalse([x for x in self.machine.rendered if x[0] == "four.gguf"], "nothing of the build is rendered")

    def test_the_8_bit_file_is_compared_with_the_first_release(self):
        self.assertEqual(self.words(four=False), (PASS, PASS, PASS))
        self.assertEqual((self.last["against"][0]["what"], self.last["against"][0]["voice"]), (verdicts.FIRST, "first"))
        with mock.patch.object(verdicts, "FIRST_SHA256", "0" * 64):
            self.words(four=False, out="own")
        self.assertEqual(self.last["against"][0]["what"], verdicts.OWN, "the hash gives the name")
        self.assertEqual(self.words(four=False, first=False, out="alone"), (NOT_SHOWN,) * 3)
        self.assertIn("BASELINE_GGUF", self.last["parts"][en.LOST]["why"])

    def test_a_file_that_is_compared_with_itself_is_refused(self):
        lossy = {n: lambda cut, salt, s, i: 3 if i % 4 == 0 else 0 for n in ("eight.gguf", "first.gguf")}
        (self.tmp / "first.gguf").write_bytes((self.tmp / "eight.gguf").read_bytes())
        self.refused("which it is compared with, is this very file, and no file loses more than itself. Set BASELINE_GGUF", self.world, four=False, drops=lossy)
        (self.tmp / "four.gguf").write_bytes((self.tmp / "eight.gguf").read_bytes())
        self.refused("Name its 8-bit file with --q8", self.world, drops=lossy)
        self.assertEqual(self.machine.rendered, [], "before anything is rendered")

    def test_a_stopped_run_goes_on_and_a_new_file_starts_anew(self):
        self.words()
        self.words()
        self.assertEqual((self.machine.rendered, self.machine.read_), ([], 0))
        man = next((self.tmp / "run/clips").glob(f"{en.sha_big(self.tmp / 'four.gguf')[:12]}-*/*/long-n3/manifest.json"))
        man.write_text(json.dumps({**json.loads(man.read_text(encoding="utf-8")), "made_by": "0" * 64}), encoding="utf-8")
        self.words()
        self.assertEqual(self.machine.rendered, [("four.gguf", "long-n3")], "a reading that another file made is made again")
        (self.tmp / "four.gguf").write_bytes(b"another build")
        self.words()
        self.assertEqual({x[0] for x in self.machine.rendered}, {"four.gguf"})

    def test_what_is_refused(self):
        self.refused("no voice", en.Test, self.tmp / "x", [{"file": "f", "talker": str(self.tmp / "four.gguf"), "voice": "nobody", "made_from": None}], None, self.prose, 45,
                     SETTINGS, StandIn(self.tmp / "x"))
        self.refused("inside this repository", en.Test, ROOT / "x", [], None, self.prose, 45, SETTINGS, StandIn(self.tmp / "x"))
        self.prose = prose(self.tmp / "few", 12)
        self.refused("passages, 40 needed", self.world)


class Stage(Case):
    def test_the_records_and_the_error(self):
        r = recipe.Recipe(ROOT / "recipe.toml", False)
        r.paths = {"work": str(self.tmp / "work"), "store": str(self.tmp / "store"), "eval_prose": str(self.prose), "baseline_gguf": str(self.tmp / "first.gguf")}
        r.cfg["eval"] = {**r.cfg["eval"], "voices": [VOICE], "baseline_speaker": "first"}
        lossy = {"four.gguf": lambda cut, salt, s, i: 3 if cut == "long" and i % 4 == 0 else 0}

        def program(stage, cmd):
            with mock.patch.object(sys, "argv", [str(c) for c in cmd[1:]]), mock.patch.object(en, "Machine", lambda out, **k: StandIn(out, lossy)):
                self.assertEqual(en.main(), 0)
        r.run = program
        kinds = mock.patch.object(recipe, "tensor_types", lambda p: {8, 2} if p.name == "four.gguf" else {8})      # these are no real files
        kinds.start()
        self.addCleanup(kinds.stop)
        files = [self.tmp / "eight.gguf", self.tmp / "four.gguf"]
        self.refused("endings rejects four.gguf, my_voice: lost endings", recipe.stage_endings, r, files, files[0])
        got = {x["file"]["name"]: x for x in verdicts.read_all(self.tmp / "work/records")}
        self.assertEqual({k: x["word"] for k, x in got.items()}, {"eight.gguf": PASS, "four.gguf": VETO})
        self.assertIn("endings that its 8-bit file loses too", got["four.gguf"]["not_tested"])
        x = got["four.gguf"]
        now = lambda: verdicts.stale(x, None, recipe.rule_of(r, "endings")["sha256"], recipe.material_of(r, "endings")["sha256"])  # noqa: E731
        self.assertEqual(now(), [])
        r.cfg["eval"]["chunk_hi"] = 35
        self.assertEqual(now(), ["the rule is another one now"], "pieces of another length are another test")
        r.cfg["eval"]["chunk_hi"] = 45
        self.assertEqual(now(), [])
        r.cfg["endings"] = copy.deepcopy(r.cfg["endings"])
        r.cfg["endings"]["rule"]["lost"] = 3
        (self.prose / "0.txt").write_text("other\n\n" + words(40, 1), encoding="utf-8")
        self.assertEqual(now(), ["the rule is another one now", "the material is another one now"])
        text = "".join(p.read_text(encoding="utf-8") for p in (self.tmp / "work/records").rglob("*.json"))
        self.assertFalse(any(s in text for s in SIGNS), "a record holds no text")


# v0.0.5's 4-bit file against its 8-bit file: 749 clips by each, 48 passages of three stories. For each passage, at the first look and at
# the second: clips, endings lost by the 8-bit and the 4-bit file, failed clips of both, and the 4-bit file's misread share minus the
# 8-bit file's, summed over the clips, for Qwen3-ASR and SenseVoice.
RELEASED = (
    ((6, 0, 0, 0, 0, 0.167, 0.0), None),
    ((18, 0, 0, 0, 0, 0.531, 0.427), (16, 0, 1, 0, 0, 0.416, 0.325)),
    ((6, 0, 0, 0, 0, -0.029, 0.059), None),
    ((6, 0, 0, 0, 0, 0.056, 0.0), (8, 0, 0, 0, 0, 0.222, 0.111)),
    ((18, 1, 2, 0, 0, 1.207, 1.683), (16, 3, 4, 0, 0, 0.042, 0.306)),
    ((6, 0, 0, 0, 0, 0.243, 0.162), (8, 0, 0, 0, 0, 0.297, 0.405)),
    ((24, 0, 0, 0, 0, 0.426, 0.443), (8, 0, 1, 0, 0, 0.108, 0.216)),
    ((6, 0, 0, 0, 0, 0.028, 0.083), (8, 0, 0, 0, 0, 0.222, 0.444)),
    ((15, 0, 0, 0, 0, 0.553, 0.313), (16, 0, 0, 0, 0, 0.508, 0.184)),
    ((6, 0, 0, 0, 0, 0.194, 0.258), None),
    ((6, 0, 0, 0, 0, 0.028, 0.167), (8, 0, 0, 0, 0, 0.194, 0.139)),
    ((6, 0, 0, 0, 0, 0.256, 0.231), (8, 0, 1, 0, 0, 0.462, 0.487)),
    ((6, 0, 0, 0, 0, 0.172, 0.241), None),
    ((12, 1, 0, 1, 0, -0.566, -0.21), None),
    ((27, 0, 1, 0, 0, 0.6, 0.443), (16, 0, 2, 0, 0, 0.862, 1.19)),
    ((6, 0, 0, 0, 0, 0.118, 0.353), None),
    ((9, 0, 0, 0, 0, 0.173, 0.304), (8, 0, 1, 0, 0, 0.108, 0.351)),
    ((30, 0, 1, 0, 0, 0.635, 0.897), (16, 0, 1, 0, 0, 0.292, 0.663)),
    ((6, 0, 0, 0, 0, -0.125, 0.275), (8, 0, 0, 0, 0, 0.15, 0.6)),
    ((6, 0, 0, 0, 0, 0.176, 0.206), None),
    ((6, 0, 0, 0, 0, 0.4, 0.0), None),
    ((6, 0, 0, 0, 0, 0.294, 0.176), None),
    ((6, 0, 0, 0, 0, 0.115, 0.0), None),
    ((24, 0, 0, 0, 0, 0.283, 0.506), (8, 0, 1, 0, 0, 0.116, 0.209)),
    ((6, 0, 0, 0, 0, 0.057, 0.057), None),
    ((6, 0, 0, 1, 0, -0.714, -1.0), None),
    ((6, 0, 0, 0, 0, 0.0, 0.103), None),
    ((6, 0, 0, 0, 0, 0.158, 0.132), (8, 0, 0, 0, 0, 0.079, 0.132)),
    ((6, 1, 1, 0, 0, 0.167, -0.071), (8, 0, 3, 0, 0, 0.214, 0.214)),
    ((6, 0, 0, 0, 0, 0.04, 0.08), None),
    ((15, 0, 0, 0, 0, -0.263, -0.114), None),
    ((6, 0, 0, 0, 0, 0.148, 0.222), None),
    ((15, 0, 0, 0, 0, 0.525, 0.405), (8, 0, 0, 0, 0, 0.2, 0.125)),
    ((6, 0, 0, 0, 0, 0.057, 0.257), None),
    ((6, 0, 0, 0, 0, 0.0, -0.286), None),
    ((18, 0, 0, 0, 0, 0.017, -0.044), (8, 0, 0, 0, 0, 0.289, 0.263)),
    ((27, 0, 1, 0, 0, 0.638, 0.693), (16, 0, 0, 0, 0, 0.537, 0.75)),
    ((6, 0, 0, 0, 0, 0.088, 0.265), None),
    ((6, 0, 0, 0, 0, -0.444, 0.444), None),
    ((6, 0, 0, 0, 0, 0.075, 0.025), (8, 0, 0, 0, 0, 0.25, 0.15)),
    ((9, 0, 0, 1, 0, -1.033, 0.592), None),
    ((24, 0, 0, 0, 0, 0.828, 1.064), (16, 0, 0, 0, 0, 0.331, 0.749)),
    ((6, 0, 0, 0, 0, 0.694, 0.472), None),
    ((6, 0, 0, 0, 0, 0.073, 0.22), (8, 0, 0, 0, 0, 0.171, -0.146)),
    ((6, 0, 0, 0, 0, 0.375, 0.125), None),
    ((6, 0, 0, 0, 0, 0.167, 0.1), None),
    ((12, 0, 1, 0, 0, 0.206, 0.146), (8, 1, 3, 0, 0, 0.238, 0.31)),
    ((18, 0, 0, 0, 0, 0.731, 0.439), (8, 0, 2, 0, 0, 0.15, 0.05)),
)


class Released(unittest.TestCase):
    def table(self, looks):
        out = {}
        for n, rows in enumerate(RELEASED):
            some = [x for x in rows[:looks] if x]
            pairs, a, b, c, d, q, s = map(sum, zip(*some))
            out[str(n)] = {"pairs": pairs, "lost": [a, b], "failed": [c, d], "error": {"qwen": q / pairs, "sensevoice": s / pairs}}
        return out

    def test_the_4_bit_file_of_v005_is_rejected(self):
        first, both = en.compare(self.table(1), RULE), en.compare(self.table(2), RULE)
        self.assertEqual((both["pairs"], both["passages"], both["lost"]["other"], both["lost"]["build"], both["lost"]["p"]), (749, 48, 7, 27, 0.00171))
        self.assertIsNone(en.answer(first, 1, RULE), "the first look leaves it open")
        got = en.answer(both, 2, RULE)
        self.assertEqual({k: p["word"] for k, p in got.items()}, {en.LOST: VETO, en.FAILED: PASS, en.MISREAD: PASS})

    def test_the_other_way_round_it_is_not(self):
        t = {p: {**x, "lost": x["lost"][::-1], "failed": x["failed"][::-1], "error": {k: -v for k, v in x["error"].items()}} for p, x in self.table(2).items()}
        self.assertEqual(en.answer(en.compare(t, RULE), 2, RULE)[en.LOST]["word"], PASS)


if __name__ == "__main__":
    unittest.main()

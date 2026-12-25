# SPDX-License-Identifier: Apache-2.0
"""A language's own row, from the sentences to the last check: every row-* stage on a small made-up model.

    python src/test_added_row.py                 all of it, a few minutes
    python src/test_added_row.py Lines Clips     only those classes

On the processor, and nothing to download. Every sentence here was made up for this test. WholeRun drives recipe.py itself
over the tiny random Qwen3-TTS of trainer/test_languages.py: the real sentence choice from a made-up archive, apply_adapter.py,
the real trainer and export, the real converter (it skips without one) and the real checks. Stand-ins take the place of the
renderer, Qwen3-ASR and SenseVoice only. It is done twice from nothing: the second run has to give the first run's hashes.

Every refusal has a planted fault that sets it off.
"""
from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import os
import shutil
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "trainer"), str(ROOT)]
import numpy as np  # noqa: E402

import recipe  # noqa: E402
import row_clips as rc  # noqa: E402
import row_lines as rl  # noqa: E402
import row_package as rp  # noqa: E402

CONFIG = recipe.tomllib.loads((ROOT / "recipe.toml").read_text(encoding="utf-8"))
RULES = CONFIG["language_row"]["clips"]
LINES = {**CONFIG["language_row"]["lines"], "same_run": 14}      # the made-up lines below share more than Common Voice's do
KEY = "audio" + "_codes"

WHO = ["我的老師", "他們的朋友", "這位醫生", "那個孩子和他的狗", "很老的船長", "這家店的主人", "沒有工作的畫家", "他的外公"]
WHERE = ["在安靜的公園裡", "在圖書館門口", "在河岸的長椅上", "在學校的操場", "在山頂的木屋", "在雨後的花園"]
WHAT = ["慢慢地散步", "認真地看書", "畫著遠方的雲", "修理舊的自行車", "給客人倒了熱茶"]
WRITTEN = ["".join(x) + "。" for x in itertools.product(WHO, WHERE, WHAT)]
COLLOQUIAL = [f"{a}{b}" for a in ("佢哋而家喺屋企食緊飯", "我唔知點解佢咁鍾意呢度", "你哋聽日去邊度行街呀")
              for b in ("真係好開心", "都唔出聲", "不嬲都係噉樣架", "好耐冇見喇")]


def silent(fn, *a, **k):
    """What it returned and what it said. A refusal carries what was said before it."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            out = fn(*a, **k)
        except SystemExit as e:
            raise SystemExit(f"{said.getvalue()}\n{e}") from None
    return out, said.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def refused(self, words, fn, *a, **k):
        said = io.StringIO()
        with self.assertRaises(SystemExit) as got, contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            fn(*a, **k)
        self.assertIn(words, str(got.exception) + said.getvalue())
        return str(got.exception).splitlines()[-1]


# -------------------------------------------------------------------------------------------------------- the sentences
def archive(path: Path, sentences: list[str], voted_down: str = "", short: str = "") -> Path:
    """A made-up Common Voice archive: the two tables the choice reads."""
    rows, times = ["path\tsentence\tclient_id\tdown_votes"], ["clip\tduration[ms]"]
    for i, t in enumerate(sentences + [x for x in (voted_down, short) if x]):
        rows.append(f"made-up-{i}.mp3\t{t}\tnobody\t{int(t == voted_down)}")
        times.append(f"made-up-{i}.mp3\t{1000 if t == short else 5000}")
    with tarfile.open(path, "w:gz") as tar:
        for name, lines in (("validated.tsv", rows), ("clip_durations.tsv", times)):
            data = ("\n".join(lines) + "\n").encode()
            info = tarfile.TarInfo(f"made-up-corpus/zh-HK/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


class Lines(Case):
    def main(self, arc: Path, sha: str = "", **settings) -> str:
        argv = ["x", "--archive", str(arc), "--data", json.dumps(CONFIG["data"]["zhhk"]), "--lines",
                json.dumps({**LINES, **settings}), "--expect-sha256", sha, "--out", str(self.dir / "out.jsonl")]
        with mock.patch.object(sys, "argv", argv):
            return silent(rl.main)[1]

    def test_the_same_archive_gives_the_same_list_and_a_changed_one_is_refused(self):
        self.main(archive(self.dir / "a.tar.gz", WRITTEN + COLLOQUIAL))
        body = (self.dir / "out.jsonl").read_bytes()
        rows = [json.loads(x) for x in body.decode().splitlines()]
        self.assertGreater(len(rows), 60)
        self.assertEqual({r["part"] for r in rows}, {"train", "dev"})
        self.assertEqual({r["script"] for r in rows}, {"simplified", "traditional"})
        sha = rl.sha(body.decode())
        (self.dir / "out.jsonl").unlink()
        self.assertIn("the sentences are the release's", self.main(self.dir / "a.tar.gz", sha))
        self.assertEqual((self.dir / "out.jsonl").read_bytes(), body)
        # The same lines in another order: the digest settles the order, so the list is the same one.
        self.main(archive(self.dir / "b.tar.gz", COLLOQUIAL + WRITTEN[::-1]), sha)
        self.assertEqual((self.dir / "out.jsonl").read_bytes(), body)
        (self.dir / "out.jsonl").unlink()
        first = next(x for x in WRITTEN if rl.converter("hk2s")(x) == rl.converter("hk2s")(rows[0]["text"]))
        for what, arc, settings in (
                ("one line is gone", archive(self.dir / "c.tar.gz", [x for x in WRITTEN if x != first] + COLLOQUIAL), {}),
                ("one character changed", archive(self.dir / "d.tar.gz", [x.replace("的", "之") if x == first else x for x in WRITTEN]
                                                  + COLLOQUIAL), {}),
                ("another order word", self.dir / "a.tar.gz", {"order_word": "x"}),
                ("another share held out", self.dir / "a.tar.gz", {"held_out_one_in": 4})):
            with self.subTest(what):
                self.refused("not the release's sentences", self.main, arc, sha, **settings)
                self.assertFalse((self.dir / "out.jsonl").exists())

    def test_data_zhhk_decides_which_lines_are_read(self):
        arc = archive(self.dir / "a.tar.gz", WRITTEN[:3] + COLLOQUIAL[:2], voted_down=WRITTEN[5], short=WRITTEN[6])
        texts, colloquial = rl.common_voice(arc, CONFIG["data"]["zhhk"])
        self.assertEqual(sorted(texts), sorted(WRITTEN[:3] + COLLOQUIAL[:2]))
        self.assertEqual(sorted(colloquial), sorted(COLLOQUIAL[:2]))

    def test_why_a_line_goes(self):
        for text, reason in ((WRITTEN[0], None), ("我的老師在這裡住了三年", "number"), ("他們的車在這裡50元", "number"),
                             ("我的老師在這裡/那裡", "symbol"), ("我的老師在這裡用app看書", "another script"),
                             ("佢哋的老師在這裡散步", "Cantonese wording"), ("你在這裡等巴士的時候", "Cantonese wording"),
                             ("今天天氣好明天下雨", "no written function word"), ("目的地現在已經到達", "no written function word")):
            with self.subTest(text):
                self.assertEqual(rl.odd(text) or rl.cantonese(text), reason)

    def test_repeats_length_and_near_copies(self):
        s = {**LINES, "same_run": 8}
        kept, why = rl.choose(["我的老師在公園裡慢慢地散步", "我的老師，在公園裡慢慢地散步。", "我的老師在公園裡慢慢地走路", "我的書在這裡"], s)
        self.assertEqual((len(kept), dict(why)), (1, {"repeated": 1, "length": 1, "nearly a kept line": 1}))

    def test_a_filter_that_lets_cantonese_through_stops_the_run(self):
        rows, report = rl.lines_for(WRITTEN + COLLOQUIAL, COLLOQUIAL, LINES)
        self.assertEqual((report["colloquial_lines_passed"], report["kept"]), (0, len(rows)))
        with mock.patch.object(rl, "cantonese", lambda t: None):
            self.refused("known to be colloquial Cantonese passed", rl.lines_for, WRITTEN + COLLOQUIAL, COLLOQUIAL, LINES)
        self.refused("0 of 0 lines known", rl.lines_for, WRITTEN, [], LINES)

    def test_how_a_reading_is_scored(self):
        for text, heard, share in (("他們的老師。", "她们的老师", 0), ("我的老師", "我的老", 0.25), ("我的老師", "", 1), ("我的老師", "x" * 40, 1),
                                   ("我的老師", "我的老師的", 0.25), ("這個5", "这个五", 0)):
            with self.subTest(text, heard=heard):
                self.assertAlmostEqual(rl.misread(text, heard), share)


# ------------------------------------------------------------------------------------------------------------ the clips
SMALL = {**RULES, "first": 12, "use": 24, "use_least": 8, "dev_least": 2, "wrong_sentence": 4, "cut_clips": 4,
         "cut_caught": 3, "cantonese_clips": 4, "cantonese_caught": 3}
ROWS = rl.rows_of(rl.choose(WRITTEN, LINES)[0], LINES)


CANTONESE = ("yue", "v0.0.6-start", "recipe-h1-row-start")          # the model folders whose `chinese` is Cantonese: of class Clips, and of a whole run


class Speaks:
    """In place of the renderer: silence, then noise as long as the text takes to say, and codes that belong to it. What a
    Cantonese model says can be told from the sound: its noise lies above zero."""
    log = "Language: Chinese (row 2055)"
    dump = staticmethod(lambda flat, frames: {"frames": frames, "codebooks": 16, "codes": flat})

    def __init__(self, folder, key, max_edge_s="cut"):
        assert max_edge_s is None, "the renderer must not cut the clip"
        self.folder, f = Path(folder), tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
        f.write(f"\n  {self.log}\n")
        f.close()
        self._log = f

    def _render_serve(self, texts, start, seed):
        rng = np.random.default_rng([seed, len(self.folder.name)])
        speech = round(len(texts[0]) * RULES["seconds_a_character"] * 12.5)
        frames = min(4 + speech + 3, int(start[start.index("--max-tokens") + 1]))
        sound = np.zeros(frames * 1920, np.float32)
        said = sound[4 * 1920:(4 + speech) * 1920]
        said[:] = 0.1 * rng.standard_normal(len(said)) + (0.2 if self.folder.name in CANTONESE else 0)
        flat = rng.integers(0, 2048, frames * 16).tolist()
        Path(start[start.index("--dump-generated-codes") + 1]).write_text(json.dumps(self.dump(flat, frames)))
        return [sound], 24000

    def close(self):
        Path(self._log.name).unlink(missing_ok=True)


class InProcess(rc.Machine):
    """The three programs without their models. `wrong`: the ids that a reader hears wrong; `deaf`: a reader that writes the
    text whatever it is given; `knows`: whether SenseVoice tells the two apart; `text`: id to sentence."""
    text: dict = {x["id"]: x["text"] for x in ROWS}
    wrong: dict = {}
    deaf = False
    knows = True
    calls: list = []

    def _child(self, part, job, hidden=False):
        type(self).calls.append((part, len(job["clips"])))
        if part == "render":
            import gguf_backend as gb
            with mock.patch.multiple(gb, GGUFModel=Speaks, require=lambda: None, language_code=lambda *a: "zh",
                                     model_languages=lambda d: {"chinese": 2055}):
                return rc.part_render(job)
        if part == "qwen":
            import steps
            reader = types.SimpleNamespace(transcribe=lambda paths, language: [types.SimpleNamespace(text=self.hears(p, part))
                                                                              for p in paths])
            with mock.patch.object(steps, "_asr", lambda device: reader):
                return rc.part_qwen(job)
        assert hidden, "SenseVoice runs on the processor"
        import soundfile as sf
        with open(job["to"], "a", encoding="utf-8") as fh:
            for c in job["clips"]:
                yue = sf.read(c["path"])[0].mean() > 0.1 and self.knows or Path(c["path"]).stem in self.wrong.get("yue", ())
                fh.write(json.dumps({"key": c["key"], "sound": rc.sha_file(c["path"]), "heard": self.hears(c["path"], part),
                                     "cantonese": 0.99 if yue else 0.01}) + "\n")

    def hears(self, path, reader):
        group, line = Path(path).parent.name, Path(path).stem
        t = self.text[line]
        if self.deaf:
            return t
        if group == "cut":
            t = t[:int(len(t) * 0.4)] + t[int(len(t) * 0.6):]
        return t[:-3] if line in self.wrong.get(reader, ()) else t


class Clips(Case):
    def clips(self, settings=SMALL, lines=ROWS, name="out", **how):
        for d in ("base", "yue"):
            (self.dir / d).mkdir(exist_ok=True)
            (self.dir / d / "qwen-talker-x-q8_0.gguf").write_bytes(d.encode())
        fake = type("Fake", (InProcess,), {"calls": [], **how})
        return rc.Clips(self.dir / name, lines, settings, fake(self.dir / name, self.dir / "base", self.dir / "yue", "v", "chinese"))

    def rows(self, part, name="out"):
        return rc.read_rows(self.dir / name / f"{part}.jsonl")

    def test_whole_clips_are_written_and_split(self):
        c = self.clips()
        out, _ = silent(c.go, {})
        self.assertEqual((out["used"], out["chosen_by"], out["same_clips_as_the_release"]), (24, "the rules", None))
        self.assertEqual(out["checks"], {"wrong_sentence": [4, 4], "middle_cut_out": [4, 4], "cantonese": [4, 4]})
        train, dev = self.rows("train"), self.rows("dev")
        self.assertEqual(len(train) + len(dev), 24)
        self.assertEqual(list(train[0]), ["text", "language", KEY])
        self.assertEqual({r["language"] for r in train + dev}, {"cmn"})
        part = {x["text"]: x for x in ROWS[:out["rendered"]]}
        for r, p in [(r, "train") for r in train] + [(r, "dev") for r in dev]:
            self.assertEqual(part[r["text"]]["part"], p)
            rec = c.record(f"made/{part[r['text']]['id']}")
            self.assertEqual(len(r[KEY]) * 1920, round(rec["raw_s"] * 24000))        # every frame, the quiet ones too
            self.assertEqual(r[KEY], rec["codes"])
            self.assertGreaterEqual(rec["start_sample"], 1920)                         # the reader's sound was cut; the codes not
        body = (self.dir / "out" / "train.jsonl").read_text(encoding="utf-8")
        self.assertEqual(out["files"]["train"]["sha256"], rl.sha(body))
        self.assertNotIn(str(self.dir), body)

    def test_each_rule_drops_its_clip(self):
        s, good = SMALL, {"raw_s": 4.0, "speech_s": 3.2, "start_sample": 7680, "end_sample": 86400}
        text = WRITTEN[0]
        both = {"qwen": text, "sensevoice": text}
        limit = rc.limit_frames(s)
        self.assertEqual(limit, 341)
        for clip, heard, reason in (
                ({}, {}, None), ({"raw_s": limit / 12.5}, {}, "ran into the length limit"),
                ({"raw_s": (limit - 1) / 12.5}, {}, "ran into the length limit"), ({"raw_s": (limit - 2) / 12.5}, {}, None),
                ({"speech_s": 14.9}, {}, "too long"), ({"end_sample": 7680 + 24000 * 15}, {}, "too long"),
                ({"speech_s": len(text) * 0.22733 * 2.01}, {}, "too slow"), ({"speech_s": len(text) * 0.22733 * 0.49}, {}, "too fast"),
                ({}, {"qwen": text[:-2]}, "read back wrong"), ({}, {"sensevoice": text[:-3]}, "read back wrong")):
            with self.subTest(reason, clip=clip, heard=heard):
                self.assertEqual(rc.drop_reason(text, {**good, **clip}, {**both, **heard}, s), reason)
        # One character of fourteen is let through by the second reader and not by the first.
        t = "我們的老師在圖書館裡認真看書"
        self.assertEqual(len(t), 14)
        self.assertIsNone(rc.drop_reason(t, good, {"qwen": t, "sensevoice": t[:-1]}, s))
        self.assertEqual(rc.drop_reason(t, good, {"qwen": t[:-1], "sensevoice": t}, s), "read back wrong")

    def test_a_clip_s_seed_is_the_release_s(self):
        # Another formula would make other clips on every machine, and nothing else here would say so.
        self.assertEqual(rc.seed_of("made-up-line", RULES), 1589501453)

    def test_the_two_models_are_not_taken_for_each_other(self):
        c = self.clips()
        c.machine.models = {"made": self.dir / "yue", "cantonese": self.dir / "base"}
        self.refused("only 0 of the first 12 clips passed", c.go, {})

    def test_wrong_and_cantonese_clips_go_and_more_are_made(self):
        ids = [x["id"] for x in ROWS]
        c = self.clips(wrong={"qwen": ids[0:2], "sensevoice": ids[3:4], "yue": ids[5:6]})
        out, _ = silent(c.go, {})
        self.assertEqual(out["dropped"], {"read back wrong": 3, "spoken as Cantonese": 1})
        self.assertEqual((out["used"], out["rendered"] >= 28), (24, True))
        used = {r["text"] for p in ("train", "dev") for r in self.rows(p)}
        self.assertFalse(used & {ROWS[i]["text"] for i in (0, 1, 3, 5)})

    def test_a_check_that_misses_its_planted_faults_stops_the_run(self):
        self.refused("middle_cut_out: 0 caught, 3 needed", self.clips(deaf=True, name="a").go, {})
        self.refused("cantonese: 0 caught, 3 needed", self.clips(knows=False, name="b").go, {})
        same = [{**x, "text": ROWS[0]["text"]} for x in ROWS]
        self.refused("wrong_sentence: 0 caught, 4 needed",
                     self.clips(lines=same, text={x["id"]: x["text"] for x in same}, name="c").go, {})
        for d in "abc":
            self.assertFalse((self.dir / d / "train.jsonl").exists())
        self.refused("only 5 of the first 12 clips passed", self.clips(wrong={"qwen": [x["id"] for x in ROWS[:7]]}, name="d").go, {})
        self.assertEqual([p.name for p in (self.dir / "d").iterdir() if p.is_dir() and p.name != "jobs"], ["made"])

    def test_too_few_clips_are_not_enough(self):
        self.refused("are the least", self.clips(lines=ROWS[:12], settings={**SMALL, "use_least": 13}).go, {})

    def test_a_stopped_run_goes_on_and_only_what_is_missing_is_made(self):
        c = self.clips()
        real, seen = rc.part_render, []

        def stops(job):
            seen.append(1)
            real({**job, "clips": job["clips"][:5]}) if len(seen) == 1 else real(job)
            if len(seen) == 1:
                raise SystemExit("stopped")
        with mock.patch.object(rc, "part_render", stops):
            self.refused("stopped", c.go, {})
            with open(self.dir / "out" / "qwen.jsonl", "w") as fh:                     # a line cut short by a stop
                fh.write('{"key": "made/')
            out, _ = silent(c.go, {})
        self.assertEqual(c.machine.calls[:2], [("render", 12), ("render", 7)])
        again = self.clips(name="again")
        self.assertEqual(silent(again.go, {})[0], out)
        c.machine.calls.clear()
        silent(c.go, {})
        self.assertEqual(c.machine.calls, [])
        # Another sound under the same name is made and read again; so is a clip whose record asks for another seed.
        f = c.flac(f"made/{ROWS[0]['id']}")
        f.write_bytes(c.flac(f"made/{ROWS[1]['id']}").read_bytes())
        self.assertIsNone(c.record(f"made/{ROWS[0]['id']}"))
        silent(c.go, {})
        self.assertEqual(c.machine.calls, [("render", 1)])
        self.assertIsNone(self.clips(settings={**SMALL, "seed_word": "x"}).record(f"made/{ROWS[0]['id']}"))
        # Another base or another voice under the same names: the clips are of the old one, and are made again.
        self.assertIsNotNone(self.clips().record(f"made/{ROWS[0]['id']}"))
        other = self.clips()
        other.machine.voice = "w"
        self.assertIsNone(other.record(f"made/{ROWS[0]['id']}"))
        other = self.clips()
        (self.dir / "base" / "qwen-talker-x-q8_0.gguf").write_bytes(b"after another bake")
        self.assertIsNone(other.record(f"made/{ROWS[0]['id']}"))
        self.assertIsNotNone(other.record(f"cantonese/{ROWS[0]['id']}"))
        # A reading belongs to one sound. The one of another sound does not count, and that clip alone is read again.
        q, key = self.dir / "out" / "qwen.jsonl", f"made/{ROWS[0]['id']}"
        old = [{**r, "sound": "0" * 64, "heard": "x"} if r["key"] == key else r for r in rc.read_rows(q)]
        q.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
        self.assertNotIn(key, c.readings("qwen"))
        c.machine.calls.clear()
        self.assertEqual(silent(c.go, {})[0], out)
        self.assertEqual(c.machine.calls, [("qwen", 1)])

    def release(self, name="first"):
        """A release made from these clips, whose own choice leaves out one clip that the rules keep."""
        c = self.clips(name=name)
        out, _ = silent(c.go, {})
        n = out["rendered"]
        keep = [w is None for w in c.judge(n)]
        keep[2] = False
        text = "".join("1" if k else "0" for k in keep).ljust((n + 7) // 8 * 8, "0")
        return {"made": n, "clips_sha256": out["clips_sha256"], "kept": [f"{int(text[i:i + 8], 2):02x}" for i in range(0, len(text), 8)],
                "train_sha256": "", "dev_sha256": ""}

    def test_the_release_s_choice_counts_for_the_same_clips_only(self):
        want = self.release()
        out, said = silent(self.clips(name="same").go, want)
        self.assertIn("the release's, code for code", said)
        self.assertEqual((out["chosen_by"], out["used"]), ("the release", want["made"] - 1))
        self.assertEqual(out["rules_against_the_release"], {"kept here, not in the release": 1, "kept in the release, not here": 0})
        self.assertNotIn(ROWS[2]["text"], {r["text"] for p in ("train", "dev") for r in self.rows(p, "same")})
        full = {**want, **{f"{p}_sha256": out["files"][p]["sha256"] for p in ("train", "dev")}}
        out, _ = silent(self.clips(name="same").go, full)
        self.assertTrue(all(f["same_as_the_release"] for f in out["files"].values()))
        # One code different in one clip: not the release's clips, so its choice says nothing about them.
        real = Speaks._render_serve

        def other(self, texts, start, seed):
            got = real(self, texts, start, seed)
            p = Path(start[start.index("--dump-generated-codes") + 1])
            d = json.loads(p.read_text())
            if seed == rc.seed_of(ROWS[4]["id"], SMALL):
                d["codes"][0] ^= 1
                p.write_text(json.dumps(d))
            return got
        with mock.patch.object(Speaks, "_render_serve", other):
            out, said = silent(self.clips(name="other").go, full)
        self.assertIn("these clips are not the release's", said)
        self.assertEqual((out["chosen_by"], out["same_clips_as_the_release"]), ("the rules", False))
        self.assertIn(ROWS[2]["text"], {r["text"] for p in ("train", "dev") for r in self.rows(p, "other")})
        self.refused("hex digits, not the", self.clips(name="same").go, {**want, "kept": want["kept"][:-1]})
        self.refused("and the list has", self.clips(name="same").go, {**want, "made": 10**6})

    def test_codes_that_are_not_the_sound_s_are_refused(self):
        flat = list(range(32))
        self.assertEqual(rc.frames_of({"frames": 2, "codebooks": 16, "codes": flat}, 3840, 24000), [flat[:16], flat[16:]])
        for what, dump, samples, rate in (("a frame short", {"frames": 1, "codebooks": 16, "codes": flat[:16]}, 3840, 24000),
                                          ("8 books", {"frames": 4, "codebooks": 8, "codes": flat}, 7680, 24000),
                                          ("too few codes", {"frames": 2, "codebooks": 16, "codes": flat[:-1]}, 3840, 24000),
                                          ("a code of 2048", {"frames": 2, "codebooks": 16, "codes": flat[:-1] + [2048]}, 3840, 24000),
                                          ("another rate", {"frames": 2, "codebooks": 16, "codes": flat}, 3840, 16000),
                                          ("nothing", {"frames": 0, "codebooks": 16, "codes": []}, 0, 24000)):
            with self.subTest(what), self.assertRaises(ValueError):
                rc.frames_of(dump, samples, rate)
        # In the renderer's place: one frame of codes lost, which is what cutting the sound first would look like.
        with mock.patch.object(Speaks, "dump", staticmethod(lambda flat, n: {"frames": n - 1, "codebooks": 16, "codes": flat[16:]})):
            with self.assertRaises(ValueError):
                silent(self.clips().go, {})

    def test_a_renderer_on_the_wrong_row_is_refused(self):
        with mock.patch.object(Speaks, "log", "Language: Chinese (row 2050)"):
            self.refused("the renderer used row 2050", self.clips().go, {})


# ---------------------------------------------------------------------------------------------- the package and the files
class Package(Case):
    def gguf(self, name, change=None, languages=None, meta="x", kind=None):
        import gguf
        w = gguf.GGUFWriter(str(self.dir / name), "made-up")
        w.add_string("some.name", meta)
        ids = languages or {"chinese": 1, "english": 2}
        w.add_array("made-up.codec.language_names", list(ids))
        w.add_array("made-up.codec.language_ids", list(ids.values()))
        table, other = np.arange(32, dtype=np.float32).reshape(8, 4), np.ones((2, 4), np.float32)
        if change:
            change(table, other)
        w.add_tensor(rp.GGUF_TABLE, table)
        w.add_tensor("talker.other", other if kind is None else other.astype(kind))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return self.dir / name

    def test_only_the_row_and_its_names_may_differ(self):
        new = {"chinese": 1, "english": 2, "cmn": 5}

        def row(t, o):
            t[5] = 9.0

        def row_and(where):
            def f(t, o):
                t[5] = 9.0
                where(t, o)
            return f
        before = self.gguf("before.gguf")
        check = lambda **k: rp.only_row_faults(before, self.gguf("after.gguf", **k), 5, {"cmn": 5})  # noqa: E731
        self.assertEqual(check(change=row, languages=new), [])
        for what, kw, words in (
                ("another row too", dict(change=row_and(lambda t, o: t.__setitem__((6, 0), -1)), languages=new), "in rows [5, 6]"),
                ("another tensor", dict(change=row_and(lambda t, o: o.__setitem__((1, 1), -1)), languages=new), "talker.other: differs"),
                ("no row", dict(languages=new), "nothing was added"),
                ("no name", dict(change=row), "the languages are"),
                ("a name on another row", dict(change=row, languages={**new, "cmn": 4}), "the languages are"),
                ("a moved language", dict(change=row, languages={**new, "english": 3}), "the languages are"),
                ("other metadata", dict(change=row, languages=new, meta="y"), "some.name differs"),
                ("another type", dict(change=row, languages=new, kind=np.float16), "another shape or type")):
            with self.subTest(what):
                self.assertIn(words, "\n".join(check(**kw)))

    def test_the_config_names_the_base_and_the_languages(self):
        old = {"r": 2, "base_model_name_or_path": "somewhere", "_target_config": {"tts_model_type": "custom_voice",
               "talker_config.spk_id": {"v": 5}, "talker_config.spk_is_dialect": {"v": False}}}
        got = rp.package_config(copy.deepcopy(old), {"chinese": 1, "cmn": 5}, "The/Base")
        self.assertEqual(got["base_model_name_or_path"], "The/Base")
        self.assertEqual(list(got["_target_config"]), ["tts_model_type", rp.LANGUAGE_IDS, "talker_config.spk_id",
                                                       "talker_config.spk_is_dialect"])
        self.assertEqual(rp.package_config(copy.deepcopy(got), {"chinese": 1, "cmn": 5}, "The/Base"), got)
        self.refused("names no voice", rp.package_config, {"_target_config": {}}, {}, "x")

    def test_a_talker_is_known_by_its_whole_name(self):
        for name, kind in (("qwen-talker-x-q8_0.gguf", "q8_0"), ("qwen-talker-x-q4_0.gguf", "q4_0"), ("adapter_config.json",) * 2,
                           ("qwen-tokenizer-12hz-q8_0.gguf",) * 2, ("another-q8_0.gguf", None), ("my-qwen-talker-x-q8_0.gguf", None),
                           ("qwen-talker-x-q8_0.gguf.part", None), ("qwen-talker-x-f16.gguf", None), ("README.md", None)):
            with self.subTest(name):
                self.assertEqual(rp.what_it_is(Path("a-q4_0.gguf") / name), kind)
        want = dict.fromkeys((*rp.PACKAGE_FILES, "row", *rp.TALKERS, rp.CODEC_FILE), "0")
        for name in ("README.md", "another-q8_0.gguf"):
            self.refused("not a file that this check has a hash for", rp.last_check, [Path(name)], want, 5)
        for name in ("q4_0", rp.CODEC_FILE):
            self.refused(f"no hash for {name}", rp.last_check, [], {**want, name: ""}, 5)

    def test_files_without_the_row_are_not_called_the_same(self):
        for names, words in ((rp.WEIGHT_FILES, "adapter_model.safetensors, extra_tensors.safetensors are also v0.0.5's"),
                             ([rp.CODEC_FILE], "qwen-tokenizer-12hz-q8_0.gguf is also v0.0.5's"),
                             ([rp.CONFIG_FILE], "adapter_config.json only names the row")):
            with self.subTest(names):
                self.assertIn(f"does not show that the row is there: {words}. Check", rp.without_the_row(list(names)))
                for one in (rp.ROWS_FILE, *rp.TALKERS):
                    self.assertEqual(rp.without_the_row([*names, one]), "")


# --------------------------------------------------------------------------------------------------- the stages, for real
try:
    import apply_adapter  # noqa: E402
    import cp_requant  # noqa: E402
    import base_voice  # noqa: E402
    import gguf_backend as gb  # noqa: E402
    import row_choice as ch  # noqa: E402
    import test_languages as tl  # noqa: E402
    import test_row_choice as tc  # noqa: E402
    import test_train_language_rows as tr  # noqa: E402
    MISSING = "" if tl.CONVERTER.is_file() else f"no converter at {tl.CONVERTER}"
except ImportError as e:
    MISSING = f"{e.name} is not installed"

TINY = {**SMALL, "use": 16}
CODEC = b"a stand-in: no stage here decodes a sound"


def in_process(self, stage, cmd, cwd=None, env=None):
    """Recipe.run without a process of its own: the same script, the same arguments, the stand-ins in force."""
    if self.dry:
        return print("$", *cmd)
    script, args = Path(cmd[1]).name, [str(x) for x in cmd[2:]]
    main = {"apply_adapter.py": lambda: apply_adapter.main(), "gguf_backend.py": lambda: gb.main(), "row_lines.py": lambda: rl.main(),
            "row_clips.py": lambda: rc.main(), "row_package.py": lambda: rp.main(), "base_voice.py": lambda: base_voice.main(), "row_choice.py": lambda: ch.main(), "train_language_rows.py": lambda: tr.R.main(args),
            "cp_requant.py": lambda: cp_requant.main(args) and None}[script]          # it returns how many tensors it changed
    with mock.patch.object(sys, "argv", [script, *args]):
        if code := main():
            raise SystemExit(f"{stage}: exit {code} from {script}")


@unittest.skipIf(MISSING, MISSING)
class WholeRun(Case):
    """One folder for the class: the base, a v0.0.5 adapter for it, the archive, and a run whose hashes are the release's."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.at = Path(tmp.name)
        cls.inputs()
        cls.config = cls.first = cls.first_config()
        # The first run knows only what has to be right from the start. What it makes is the release from here on.
        cls.first_error = cls.whole(cls.config, "first")
        if "stopped at row-verify" not in cls.first_error:
            raise AssertionError(f"{cls.first_error}\n{cls.said[-3000:]}")
        cls.config = cls.released_config("first")

    @classmethod
    def inputs(cls):
        import torch
        from safetensors.torch import load_file, save_file
        cls.base = tl.tiny_checkpoint(cls.at / "base")
        cls.adapter = cls.at / "adapter"
        cls.adapter.mkdir()
        w = load_file(cls.base / "model.safetensors")
        g, lora = torch.Generator().manual_seed(3), {}
        for k in [k for k in w if k.startswith("talker.") and k.endswith("q_proj.weight")]:
            stem = "base_model.model." + k[:-len(".weight")]
            lora[f"{stem}.lora_A.weight"] = 0.1 * torch.randn(2, w[k].shape[1], generator=g)
            lora[f"{stem}.lora_B.weight"] = 0.1 * torch.randn(w[k].shape[0], 2, generator=g)
        save_file(lora, cls.adapter / "adapter_model.safetensors")
        save_file({f"{rp.TABLE}::rows": torch.tensor([3000, 3001], dtype=torch.int32),
                   f"{rp.TABLE}::values": torch.randn(2, tl.D, generator=g).bfloat16().float()}, cls.adapter / "extra_tensors.safetensors")
        (cls.adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2, "base_model_name_or_path": "somewhere",
            "_target_config": {"tts_model_type": "custom_voice", "talker_config.spk_id": {"hk_voice_343": 3000, "hk_voice_777": 3001},
                               "talker_config.spk_is_dialect": {"hk_voice_343": False, "hk_voice_777": False}}}, indent=2))
        cls.archive = archive(cls.at / "cv.tar.gz", WRITTEN + COLLOQUIAL)
        cls.cache = cls.at / "gguf"
        cls.cache.mkdir()
        (cls.cache / gb.CODEC_NAME).write_bytes(CODEC)

    @classmethod
    def first_config(cls) -> dict:
        cfg = copy.deepcopy(CONFIG)
        cfg["language_row"].update(clips=TINY, lines=LINES, min_free_mib=0)
        cfg["language_row"]["train"].update(steps=6, warmup=2, checkpoint_every=2, batch_size=2, max_opening_loss=100.0)
        prof = cfg["profile"]["v0_0_6"]
        prof["released"] = ""                                            # both candidates, whichever was released
        prof["run"] = [s for s in prof["run"] if s != "check"]           # it only prints what is installed
        prof["pins"].update(start_sha256="0" * 64, sentences_sha256=rl.sha(rl.body_of(ROWS)),
                            codec_sha256=rp.sha256(cls.cache / gb.CODEC_NAME))
        prof["pins"]["clips"].update(clips_sha256="0" * 64, train_sha256="0" * 64, dev_sha256="0" * 64, made=30)
        adapter = {n: rp.sha256(cls.adapter / n) for n in rp.WEIGHT_FILES}
        for c, step in zip(prof["candidates"].values(), (4, 6)):
            c["step"], c["sha256"] = step, {**dict.fromkeys(c["sha256"], "0" * 64), **adapter}
        voice = cls.at / "voice"
        with mock.patch.object(sys, "argv", ["x", "--base", str(cls.base), "--adapter", str(cls.adapter), "--out", str(voice),
                                             "--voice-only"]):
            silent(apply_adapter.main)
        prof["pins"]["base_voice_sha256"] = rp.sha256(voice / "model.safetensors")
        return cfg

    @classmethod
    def released_config(cls, name) -> dict:
        cfg, work = copy.deepcopy(cls.config), cls.at / name
        prof = cfg["profile"]["v0_0_6"]
        rec = lambda s: json.loads((work / "records" / f"{s}.json").read_text(encoding="utf-8"))  # noqa: E731
        prof["pins"]["start_sha256"] = rec("row-start")["start_sha256"]
        clips = rec("row-clips")["clips"]
        prof["pins"]["clips"].update(made=clips["rendered"], clips_sha256=clips["clips_sha256"], kept=["f" * 8],
                                     **{f"{p}_sha256": clips["files"][p]["sha256"] for p in ("train", "dev")})
        for n, rows in rec("row-verify")["candidates"].items():
            prof["candidates"][n]["sha256"] = {x["file"]: x["sha256"] for x in rows}
        return cfg

    @classmethod
    def recipe(cls, cfg, work, dry=False, **paths) -> recipe.Recipe:
        f = cls.at / f"{work}.json"
        f.write_text(json.dumps(cfg), encoding="utf-8")
        with mock.patch.object(recipe.tomllib, "loads", json.loads):
            r = recipe.Recipe(f, dry, "v0_0_6")
        r.paths.update({"work": str(cls.at / work), "store": str(cls.at / work / "store"), "base_model": str(cls.base),
                        "v005_adapter": str(cls.adapter), "zhhk_mdc_archive": str(cls.archive), "row_start": "", **paths})
        return r

    @classmethod
    @contextlib.contextmanager
    def stand_ins(cls, cache=None):
        fake = type("Fake", (InProcess,), {"calls": []})
        with mock.patch.object(recipe.Recipe, "run", in_process), mock.patch.object(rc, "Machine", fake), \
             mock.patch.object(gb, "GGUF_CACHE", cache or cls.cache), mock.patch.object(gb, "require", lambda: None), \
             mock.patch.dict(os.environ, {"QWEN_TTS_GGUF_CACHE": str(cache or cls.cache)}), \
             mock.patch.object(tl.M, "Qwen3TTSTokenizer", tl.StubTokenizer):
            yield

    @classmethod
    def whole(cls, cfg, work, **paths) -> str:
        """`run --profile v0_0_6`. Returns the error it stopped with, or "" and keeps what it said."""
        said = io.StringIO()
        with cls.stand_ins(), contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                recipe.run_all(cls.recipe(cfg, work, **paths))
                error = ""
            except SystemExit as e:
                error = str(e)
        cls.said = said.getvalue()
        return error

    def stage(self, name, work, cfg=None, *a, **paths):
        with self.stand_ins():
            return silent(recipe.STAGES[name], self.recipe(cfg or self.config, work, **paths), *a)[1]

    def copy_of(self, work, to) -> Path:
        shutil.copytree(self.at / work, self.at / to, symlinks=True)
        self.addCleanup(shutil.rmtree, self.at / to)
        return self.at / to

    def test_1_without_the_release_s_hashes_it_is_not_the_same(self):
        self.assertIn("run stopped at row-verify: not the same", self.first_error)
        self.assertIn("candidate a: " + ", ".join(rp.PACKAGE_FILES[2:3]), self.first_error)
        self.assertIn("the first step that differs is row-start", self.first_error)
        # Asked for again, as the page says to do after a stop, it does not turn into a run that is finished.
        for _ in range(2):
            self.assertEqual(self.whole(self.first, "first"), self.first_error)
            self.assertEqual((self.said.count("finished already"), self.said.count("every stage finished")), (6, 0))

    def test_2_a_second_run_from_nothing_is_the_same(self):
        shutil.rmtree(self.cache)
        self.cache.mkdir()
        (self.cache / gb.CODEC_NAME).write_bytes(CODEC)
        self.assertEqual(self.whole(self.config, "second"), "", self.said[-3000:])
        self.assertIn("the clips are the release's, code for code", self.said)
        self.assertIn("the package builds the model the row was exported into, bit for bit", self.said)
        self.assertEqual(self.said.count("the same, but for row 2087 and its names cmn, mandarin"), 2)
        self.assertIn("same, as a candidate: recipe.toml names no released one", self.said)
        names = json.loads((self.at / "second" / "row" / "model-a" / "config.json").read_text())["talker_config"]["codec_language_id"]
        self.assertEqual((names["cmn"], names["mandarin"], names["chinese"]), (2087, 2087, 2055))
        # The same hashes twice would not show a wrong seed or step, so each row is held against its own run's file.
        from safetensors.torch import load_file
        rows = {}
        for n, c in self.config["profile"]["v0_0_6"]["candidates"].items():
            work = self.at / "second" / "row"
            self.assertEqual(json.loads((work / f"run-{n}" / tr.R.RUN_JSON).read_text())["settings"]["seed"], c["seed"])
            rows[n] = load_file(work / f"package-{n}" / rp.ROWS_FILE)[f"{rp.TABLE}.2087"].float()
            at = {s: load_file(work / f"run-{n}" / f"step-{s:06d}" / tr.R.STATE_FILE)["rows"] for s in (2, 4, 6)}
            same = [s for s, held in at.items() if held.reshape(-1).bfloat16().equal(rows[n].reshape(-1).bfloat16())]
            self.assertEqual(same, [c["step"]])
        self.assertFalse(rows["a"].equal(rows["b"]))
        self.assertTrue((self.at / "second" / "row" / "start" / "speech_tokenizer").is_symlink())
        self.assertFalse((self.at / "second" / "row" / "rebuilt-a").exists())
        self.assertTrue((self.base / "speech_tokenizer" / "config.json").is_file())
        # Asked for again, nothing is made again, and the files are checked again.
        self.assertEqual(self.whole(self.config, "second"), "")
        self.assertEqual(self.said.count("finished already"), 6)
        self.assertIn("same, as a candidate", self.said)
        self.assertNotIn("The stage was not made again", self.said)
        # One bit of one file, changed after that file had passed.
        f = Path(json.loads((self.at / "second" / "records" / "row-convert.json").read_text())["talkers"]["a"]["q8_0"])
        whole = f.read_bytes()
        middle = len(whole) // 2
        f.write_bytes(whole[:middle] + bytes([whole[middle] ^ 1]) + whole[middle + 1:])
        try:
            for _ in range(2):
                self.assertIn("run stopped at row-verify: not the same: candidate a: q8_0 (log", self.whole(self.config, "second"))
        finally:
            f.write_bytes(whole)
        # Another setting is not taken up by a finished folder, and the run says so.
        self.assertEqual(self.whole(self.config, "second", row_start=str(self.at / "first" / "row" / "start")), "")
        self.assertEqual(self.said.count("The stage was not made again"), 1)
        self.assertIn("NOTE it started from the v0.0.5 put together here, and [paths].row_start is now ", self.said)
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["train"]["lr"] *= 2
        self.assertEqual(self.whole(cfg, "second"), "")
        self.assertEqual(self.said.count("NOTE second.json has changed since. The stage was not made again"), 6)

    def test_3_the_last_check_refuses_every_changed_file(self):
        """AC4. Each fault is the smallest one: one bit, or one byte, of a file that was right."""
        r = self.recipe(self.config, "first")
        self.assertIn("same, as a candidate", self.stage("row-verify", "first"))
        talkers = json.loads((r.work / "records" / "row-convert.json").read_text())["talkers"]["b"]
        package = r.work / "row" / "package-b"
        files = {n: package / n for n in rp.PACKAGE_FILES} | {k: Path(v) for k, v in talkers.items()}
        for name, f in files.items():
            whole = f.read_bytes()
            for what, data in (("one bit", whole[:-1] + bytes([whole[-1] ^ 1])), ("one byte more", whole + b" "), ("gone", None)):
                with self.subTest(name, what=what):
                    f.unlink() if data is None else f.write_bytes(data)
                    try:
                        error = self.refused("not the same: candidate b", self.stage, "row-verify", "first")
                    finally:
                        f.write_bytes(whole)
                    # The row's own numbers changed with the file's last bit, and not with a byte put after them.
                    self.assertEqual(error, f"not the same: candidate b: {name}" + (", row" if (name, what) == (rp.ROWS_FILE, "one bit") else ""))
        self.assertIn("same, as a candidate", self.stage("row-verify", "first"))

    def test_4_files_you_name(self):
        r = self.recipe(self.config, "first")
        package = {n: r.work / "row" / f"package-{n}" for n in "ab"}
        talkers = json.loads((r.work / "records" / "row-convert.json").read_text())["talkers"]
        rows = {n: package[n] / rp.ROWS_FILE for n in "ab"}
        self.assertIn("candidate b", self.stage("row-verify", "first", None, [rows["b"], Path(talkers["b"]["q4_0"])]))
        self.refused("not the same", self.stage, "row-verify", "first", None, [rows["a"], Path(talkers["b"]["q8_0"])])   # of two candidates
        start = self.cache / "v0.0.6-start" / "qwen-talker-v0.0.6-start-q8_0.gguf"
        self.refused("not the same", self.stage, "row-verify", "first", None, [start])                                    # v0.0.5's
        self.refused("not the same", self.stage, "row-verify", "first", None, [self.at / "adapter_config.json"])          # not there
        # Everything a reader has in the folder of converted files, the sound codec too.
        codec = self.cache / gb.CODEC_NAME
        self.assertIn("same, as a candidate", self.stage("row-verify", "first", None, [*map(Path, talkers["a"].values()), codec]))
        # Files that v0.0.5 has as well are right, and that is all.
        for some in ([self.adapter / n for n in rp.WEIGHT_FILES], [codec]):
            said = self.stage("row-verify", "first", None, some)
            self.assertIn("candidate a and b (recipe.toml names no released one)", said)
            self.assertEqual(said.count("  also v0.0.5's\n"), len(some))
            self.assertRegex(said.splitlines()[-1], "^right, but this does not show that the row is there: .* also v0.0.5's. Check ")
        with open(codec, "ab") as fh:
            fh.write(b" ")
        try:
            self.refused(f"not the same: candidate a and b: {gb.CODEC_NAME}", self.stage, "row-verify", "first", None, [codec])
        finally:
            codec.write_bytes(CODEC)
        cfg = copy.deepcopy(self.config)
        cfg["profile"]["v0_0_6"]["released"] = "a"
        self.assertIn("(the released one)", said := self.stage("row-verify", "first", cfg, [rows["a"]]))
        self.assertTrue(said.rstrip().endswith("\nsame"), said)
        self.refused("not the same", self.stage, "row-verify", "first", cfg, [rows["b"]])
        said = self.stage("row-verify", "first", cfg)
        self.assertNotIn("candidate b", said)

    def test_5_each_stage_refuses_a_wrong_input(self):
        cfg = copy.deepcopy(self.config)
        cfg["profile"]["v0_0_6"]["pins"]["base_voice_sha256"] = "1" * 64
        self.refused("MISMATCH", self.stage, "row-start", "x1", cfg)
        other = self.at / "other-adapter"
        shutil.copytree(self.adapter, other)
        with open(other / "extra_tensors.safetensors", "ab") as fh:
            fh.write(b" ")
        self.refused("is not the published v0.0.5's", self.stage, "row-start", "x1", None, v005_adapter=str(other))
        changed = archive(self.at / "changed.tar.gz", WRITTEN[1:] + COLLOQUIAL)
        self.refused("not the release's sentences", self.stage, "row-lines", "x1", None, zhhk_mdc_archive=str(changed))
        self.assertFalse((self.at / "x1" / "row" / "sentences.jsonl").exists())
        for stage, needs in (("row-clips", "row-start"), ("row-train", "row-clips"), ("row-package", "row-train"),
                             ("row-convert", "row-package"), ("row-verify", "row-convert")):
            self.refused(f"run `recipe.py {needs} --profile v0_0_6` first", self.stage, stage, "x2")

    def test_5_the_card_stages_refuse_a_card_that_is_in_use(self):
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["min_free_mib"] = CONFIG["language_row"]["min_free_mib"]
        work = self.copy_of("first", "x6")
        for stage, made in (("row-clips", "clips"), ("row-train", "run-a")):
            before = {f: f.stat().st_mtime_ns for f in (work / "row" / made).rglob("*")}
            with mock.patch.object(recipe.card_memory(), "nvidia_smi_mib", lambda: 8999):
                self.refused("REFUSING: 8999 MiB free on the card (nvidia-smi), [language_row].min_free_mib 9000", self.stage, stage,
                             "x6", cfg)
            self.assertEqual({f: f.stat().st_mtime_ns for f in (work / "row" / made).rglob("*")}, before)

    def test_6_a_run_that_starts_from_a_model_you_give(self):
        self.copy_of("first", "x3")
        for stage in ("row-start", "row-train", "row-package"):
            (self.at / "x3" / "records" / f"{stage}.json").unlink()
        given = str(self.at / "first" / "row" / "start")
        said = self.stage("row-start", "x3", None, row_start=given)
        self.assertIn("v0.0.5 is given at", said)
        self.assertNotIn("NOTE this v0.0.5 is not bit for bit", said)

    def test_6_the_first_step_that_differs_is_named(self):
        work = self.copy_of("first", "x5")
        r = self.recipe(self.config, "x5")
        self.assertIsNone(recipe.row_first_difference(r))
        f = work / "records" / "row-clips.json"
        rec = json.loads(f.read_text(encoding="utf-8"))
        for change, words in ((lambda c: c["files"]["dev"].update(sha256="x"), "the training rows are not the release's"),
                              (lambda c: c.update(clips_sha256="x"), "the clips are not the release's")):
            change(rec["clips"])
            f.write_text(json.dumps(rec), encoding="utf-8")
            self.assertIn(words, recipe.row_first_difference(r))
        r.prof["pins"]["start_sha256"] = "x"
        self.assertIn("nothing has to be wrong", recipe.row_first_difference(r))

    def test_7_clips_that_were_cut_are_refused_by_the_trainer(self):
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["train"]["max_opening_loss"] = 0.001
        work = self.copy_of("first", "x4")
        shutil.rmtree(work / "row" / "run-a")
        with self.assertRaises(SystemExit):
            self.stage("row-train", "x4", cfg)
        self.assertFalse((work / "row" / "run-a" / "done.json").exists())

    def test_8_a_package_that_builds_another_model_is_refused(self):
        import torch
        from safetensors.torch import load_file, save_file
        row = self.at / "first" / "row"
        export, package, again = row / "model-a", row / "package-a", self.dir / "again"
        again.mkdir()
        w, table = load_file(export / "model.safetensors"), rp.TABLE
        adapted = next(k for k in w if k.startswith("talker.") and k.endswith("q_proj.weight"))
        plain = next(k for k in w if k.endswith("norm.weight"))

        def built(change=None, cfg=None):
            x = {k: v.clone() for k, v in w.items()}
            if change:
                change(x)
            save_file(x, again / "model.safetensors")
            (again / "config.json").write_text(json.dumps({**json.loads((export / "config.json").read_text()), **(cfg or {})}))
            return rp.rebuilt_faults(export, again, package)
        self.assertEqual(built(), ([], 0.0))
        small = torch.tensor(0.001).bfloat16()
        faults, most = built(lambda x: x.update({adapted: x[adapted] * 0 + x[adapted] + small * (x[adapted].abs() < 0.01)}))
        self.assertEqual(faults, [])
        self.assertTrue(0 < most <= rp.ROUNDING)
        for what, change, cfg, words in (
                ("an adapted weight far off", lambda x: x[adapted].reshape(-1).__setitem__(0, 1.0), None, adapted),
                ("the row, by a little", lambda x: x[table][2087].__iadd__(small), None, table),
                ("a weight nothing changes", lambda x: x[plain].__imul__(1.1), None, plain),
                ("a tensor short", lambda x: x.pop(plain), None, "in one of the two only"),
                ("another size", None, {"tts_model_size": "0b6"}, "config.json: tts_model_size differs")):
            with self.subTest(what):
                self.assertIn(words, "\n".join(built(change, cfg)[0]))


def recipe_start(cache: Path) -> Path:
    return cache / "recipe-h1-row-start" / "qwen-talker-recipe-h1-row-start-q8_0.gguf"


@unittest.skipIf(MISSING, MISSING)
class OwnRow(Case):
    """`run --profile 1_7b` from the baked model to the end: no adapter, hash or list of clips of ours, and another voice than ours."""
    VOICE = "hk_voice_777"

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.at = Path(tmp.name)
        WholeRun.inputs.__func__(cls)
        cls.trained = cls.at / "trained"
        with mock.patch.object(sys, "argv", ["x", "--base", str(cls.base), "--adapter", str(cls.adapter), "--out", str(cls.trained)]):
            silent(apply_adapter.main)
        cls.there = sorted(x.name for x in cls.trained.iterdir())
        cls.config = cfg = copy.deepcopy(CONFIG)
        t = cfg["language_row"]
        t.update(clips=TINY, lines=LINES, min_free_mib=0, min_free_gb=0)
        t["train"].update(steps=6, warmup=2, checkpoint_every=2, batch_size=2, max_opening_loss=100.0)
        t["choice"].update(lines=2, lines_least=2, cut_clips=2, cut_caught=2, cantonese_lines=2)
        cfg["train"]["speaker_name"], cfg["eval"]["voices"] = cls.VOICE, [cls.VOICE]
        cfg["languages"]["min_free_mib"] = 0

    def go(self, work, cfg=None, how=None, stop_at=None, one_by_one=False, only=(), **paths):
        """The run, with the stages before `row-start` written down as finished. how: what the made-up speech of each step is.
        one_by_one: nothing was written down, and the stages are asked for by their names. only: these stages alone, by name."""
        cfg, at = cfg or self.config, self.at / work
        if not at.exists():
            (at / "train" / "spk").mkdir(parents=True)
            (at / "train" / "spk" / "final_merged").symlink_to(self.trained, target_is_directory=True)
            (at / "records").mkdir()
            for s in () if one_by_one else recipe.RUN_ORDER[1:recipe.RUN_ORDER.index("row-start")]:
                rec = {"stage": s, "profile": "1_7b", "sets": {}, "train": {}, "weights_sha256": {}}
                (at / "records" / f"{s}.json").write_text(json.dumps(rec), encoding="utf-8")
        f = self.at / f"{work}.json"
        f.write_text(json.dumps(cfg), encoding="utf-8")
        with mock.patch.object(recipe.tomllib, "loads", json.loads):
            r = recipe.Recipe(f, False, "1_7b")
        r.prof["release"] = {}
        r.paths = {"work": str(at), "store": str(at / "store"), "base_model": str(self.base), "zhhk_mdc_archive": str(self.archive), "fleurs": str(self.at), **paths}
        how = {f"qwen-talker-recipe-h1-row-step-{n}-q8_0.gguf": x for n, x in (how or {}).items()}
        fake = type("Fake", (InProcess,), {"calls": []})
        self.heard = type("Heard", (tc.Fake,), {"texts": [x["text"] for x in ROWS], "calls": [],
                                                "how": {"qwen-talker-recipe-h1-base-voice-q8_0.gguf": {"base": True}, **how}})
        self.checked, said = [], io.StringIO()

        def languages(r):
            self.checked.append([t["talker"] for t in recipe.made_files(r)])
            r.record_quiet("languages", {"not_shown": []})
        stages = {"check": lambda r: None, "languages": languages}
        if stop_at:
            stages[stop_at] = lambda r: (_ for _ in ()).throw(SystemExit("stopped"))
        with mock.patch.object(recipe.Recipe, "run", in_process), mock.patch.object(rc, "Machine", fake), mock.patch.object(ch, "Machine", self.heard), \
             mock.patch.object(gb, "GGUF_CACHE", self.cache), mock.patch.object(gb, "require", lambda: None), \
             mock.patch.object(gb, "availability", lambda: {"usable": True}), mock.patch.object(ch, "not_downloaded", lambda: {}), \
             mock.patch.object(recipe, "lacks", lambda r: ([], [])), mock.patch.dict(recipe.STAGES, stages), \
             mock.patch.dict(os.environ, {"QWEN_TTS_GGUF_CACHE": str(self.cache)}), mock.patch.object(tl.M, "Qwen3TTSTokenizer", tl.StubTokenizer), \
             contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                for s in only or ((*recipe.ROW_STAGES, "convert", "languages") if one_by_one else ()):
                    recipe.STAGES[s](r)
                if not one_by_one and not only:
                    recipe.run_all(r)
                error = ""
            except SystemExit as e:
                error = str(e)
        self.said, self.rec = said.getvalue(), lambda s: json.loads((at / "records" / f"{s}.json").read_text(encoding="utf-8"))
        return error

    def test_1_a_fresh_build_gets_its_row_and_nothing_else_changes(self):
        from safetensors.torch import load_file
        was = rp.sha256(self.trained / "model.safetensors")
        lost = {2: {"drops": lambda i: (0,)}}                       # the first saved step loses the openings
        self.assertEqual(self.go("own", how=lost), "", self.said[-3000:])
        choice = self.rec("row-choose")["choice"]
        self.assertEqual((choice["step"], choice["cantonese"]), (4, {"sentences": 2, "different": 0, "read_again": 0}))
        self.assertIn("missed the first character of 2 of 2", choice["refused"]["2"][0])
        # Every tensor but the table, and every row of the table but one, byte for byte.
        model = self.at / "own" / "row" / "model"
        before, after = (load_file(d / "model.safetensors") for d in (self.trained, model))
        self.assertEqual(list(before), list(after))
        self.assertEqual([k for k in before if not before[k].equal(after[k])], [rp.TABLE])
        self.assertEqual((before[rp.TABLE] != after[rp.TABLE]).any(dim=1).nonzero().reshape(-1).tolist(), [2087])
        self.assertEqual(rp.sha256(self.trained / "model.safetensors"), was)
        run = Path(self.rec("row-train")["runs"]["seed-1"]["run"])
        self.assertRegex(run.name, "^run-seed-1-[0-9a-f]{8}$")
        self.assertTrue(load_file(run / "step-000004" / tr.R.STATE_FILE)["rows"].reshape(-1).bfloat16().equal(after[rp.TABLE][2087].bfloat16()))
        settings = json.loads((run / tr.R.RUN_JSON).read_text())["settings"]
        self.assertEqual((settings["seed"], settings["speaker"]), (1, self.VOICE))
        names = json.loads((model / "config.json").read_text())["talker_config"]["codec_language_id"]
        self.assertEqual((names["cmn"], names["mandarin"], names["chinese"]), (2087, 2087, 2055))
        # The converted files: the 8-bit one is the build's own but for the row, and it is what `languages` is given.
        q8, q4 = self.cache / "recipe-h1" / "qwen-talker-recipe-h1-q8_0.gguf", self.cache / "recipe-h1-q4_0" / "qwen-talker-recipe-h1-q4_0.gguf"
        start = self.cache / "recipe-h1-row-start" / "qwen-talker-recipe-h1-row-start-q8_0.gguf"
        self.assertEqual(rp.only_row_faults(start, q8, 2087, {"cmn": 2087, "mandarin": 2087}), [])
        self.assertEqual(self.checked, [[str(q8), str(q4)]])
        self.assertEqual({gb.model_languages(f.parent)["cmn"] for f in (q8, q4)}, {2087})
        self.assertEqual(self.said.count("the same, but for row 2087 and its names cmn, mandarin"), 4)
        # The base that reads the clips has the build's own voice, and is the one that the language check uses.
        base = Path(self.rec("row-start")["base_voice"])
        self.assertEqual(gb._gguf_values(base, {"qwen3-tts.codec.speaker_names"})["qwen3-tts.codec.speaker_names"], [self.VOICE])
        self.assertEqual(json.loads((self.at / "own" / "languages" / "base-voice.json").read_text())["talker"], str(base))
        self.assertEqual(self.rec("row-clips")["clips"]["chosen_by"], "the rules")
        self.assertEqual({r["language"] for r in rc.read_rows(self.at / "own" / "row" / "clips" / "train.jsonl")}, {"cmn"})
        # What is only needed on the way is gone: 4 GB and 2 GB for each step.
        self.assertEqual([x for x in self.cache.iterdir() if "step" in x.name] + list((self.at / "own" / "row").glob("step-*")), [])
        # Again: nothing is made again.
        self.assertEqual(self.go("own"), "")
        self.assertEqual((self.said.count("finished already"), self.heard.calls, len(self.checked)), (12, [], 1))

    def test_2_no_step_may_be_used(self):
        lost = {n: {"drops": lambda i: (0,)} for n in (2, 4, 6)}
        for _ in range(2):                                          # asked for again, it is refused again
            said = self.go("none", how=lost)
            self.assertIn("run stopped at row-choose: NO STEP OF THE MANDARIN ROW MAY BE USED", said)
            for n in (2, 4, 6):
                self.assertIn(f"Step {n}: both recognisers missed the first character of 2 of 2 sentences", said)
            self.assertIn("Your Cantonese model is whole, in ", said)
            self.assertFalse((self.at / "none" / "records" / "row-choose.json").exists())
            self.assertFalse((self.at / "none" / "row" / "model").exists())
            self.assertEqual([x for x in self.cache.iterdir() if "step" in x.name], [])
            self.assertEqual(self.checked, [])
        # The two ways on: without the row, and with another seed.
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["add"] = False
        self.assertEqual(self.go("none", cfg), "")
        self.assertNotIn("cmn", gb.model_languages(self.cache / "recipe-h1"))
        self.assertIn("most likely lost", self.said)
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["train"]["seed"] = 2
        self.assertEqual(self.go("none", cfg), "", self.said[-2000:])
        self.assertTrue((Path(self.rec("row-train")["runs"]["seed-2"]["run"]) / "done.json").exists())
        self.assertIn("cmn", gb.model_languages(self.cache / "recipe-h1"))

    def test_3_a_stopped_run_goes_on(self):
        self.assertIn("run stopped at row-choose: stopped", self.go("stop", stop_at="row-choose"))
        self.assertEqual(self.go("stop"), "", self.said[-2000:])
        self.assertEqual(self.said.count("finished already"), 6 + 4)

    def test_5_a_model_from_somewhere_else(self):
        """docs/commands.md: a link to the model in an empty folder, then the stages one by one."""
        self.assertEqual(self.go("else", one_by_one=True), "", self.said[-2000:])
        self.assertEqual((len(self.checked), self.rec("row-choose")["choice"]["step"]), (1, 2))
        self.assertEqual(sorted(x.name for x in self.trained.iterdir()), self.there)

    def bake(self, work, again=True) -> Path:
        """`bake` writes into the export: the same folder, another vector for each voice. again=False: the first bake's vectors."""
        from safetensors.torch import load_file, save_file
        if again and not (new := self.at / "baked-again").exists():
            shutil.copytree(self.trained, new, symlinks=True)
            w = load_file(self.trained / "model.safetensors")
            w[rp.TABLE][3000:3002] += 1
            save_file(w, new / "model.safetensors", metadata={"format": "pt"})
        link = self.at / work / "train" / "spk" / "final_merged"
        link.unlink()
        link.symlink_to(self.at / "baked-again" if again else self.trained, target_is_directory=True)
        return link

    def read_by(self, work) -> set[str]:
        """The files that made the clips which the row learns from."""
        return {json.loads(f.read_text(encoding="utf-8"))["made_by"] for f in (self.at / work / "row" / "clips" / "made").glob("*.json")}

    def files(self) -> tuple[Path, Path]:
        return self.cache / "recipe-h1" / "qwen-talker-recipe-h1-q8_0.gguf", self.cache / "recipe-h1-q4_0" / "qwen-talker-recipe-h1-q4_0.gguf"

    def seed(self, n, **row) -> dict:
        cfg = copy.deepcopy(self.config)
        cfg["language_row"].update(row)
        cfg["language_row"]["train"]["seed"] = n
        return cfg

    STOPS = staticmethod(lambda *a: (_ for _ in ()).throw(SystemExit("stopped")))

    def damage(self, f):
        whole = f.read_bytes()
        f.write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
        return whole

    def test_a_stopped_convert_or_a_changed_file_is_not_taken_for_finished(self):
        self.assertEqual(self.go("half"), "", self.said[-2000:])
        good = [f.read_bytes() for f in self.files()]

        def whole_again(what):
            with self.subTest(what):
                self.assertEqual(self.go("half"), "", self.said[-2000:])
                self.assertNotIn("=== convert: finished", self.said)
                self.assertEqual([f.read_bytes() for f in self.files()], good)
                for f in self.files():
                    self.assertIn(f"{rp.sha256(f)}  {f.name}", (self.files()[0].parent / "SHA256SUMS").read_text())
        for what, cfg in (("without the row", self.seed(1, add=False)), ("another seed", self.seed(2))):
            with mock.patch.object(cp_requant, "main", self.STOPS):             # after the 8-bit file, before the 4-bit one
                self.assertIn("run stopped at convert: stopped", self.go("half", cfg))
            self.assertNotEqual(self.files()[0].read_bytes(), good[0])
            whole_again(what)
        for f in self.files():
            f.unlink()
            whole_again(f"{f.name} is gone")
            self.damage(f)                                                      # one bit, and the converter's own note still fits
            whole_again(f"{f.name} is damaged")
        self.assertEqual((self.go("half"), self.said.count("finished already")), ("", 12))
        # A damaged file of the training or of row-start is made again when something needs it, not used.
        run = Path(self.rec("row-train")["runs"]["seed-1"]["run"])
        state, start = run / "step-000004" / tr.R.STATE_FILE, recipe_start(self.cache)
        was = self.damage(state), self.damage(start)
        self.assertEqual((self.go("half"), self.said.count("finished already")), ("", 12))
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["choice"]["seed_word"] = "another"
        self.assertEqual(self.go("half", cfg), "", self.said[-2000:])
        self.assertEqual((state.read_bytes(), start.read_bytes()), was)

    def test_b_the_clips_are_read_by_the_base_that_is_asked_for_now(self):
        # BASE_VOICE_GGUF named a trained model by mistake, and is then taken away.
        self.go("given", stop_at="row-lines")
        base = rp.sha256(Path(self.rec("row-start")["base_voice"]))
        (wrong := self.at / "wrong").mkdir()
        shutil.copy(recipe_start(self.cache), wrong)
        self.go("given", stop_at="row-choose", base_voice_gguf=str(wrong))
        self.assertEqual(self.read_by("given"), {rp.sha256(recipe_start(self.cache))})
        self.assertEqual(self.go("given"), "", self.said[-2000:])
        self.assertEqual(self.read_by("given"), {base})
        # row-start of a second bake is stopped after its first file, and the first bake comes back.
        self.bake("given")
        with mock.patch.object(base_voice, "main", self.STOPS):
            self.assertIn("run stopped at row-start: stopped", self.go("given"))
        self.bake("given", again=False)
        self.assertEqual(self.go("given", self.seed(2)), "", self.said[-2000:])
        self.assertIn("=== row-start\n", self.said)
        self.assertEqual(self.read_by("given"), {base})

    def test_c_two_builds_in_one_folder_of_converted_files(self):
        self.assertIn("run stopped at row-clips: stopped", self.go("first-build", stop_at="row-clips"))
        base = rp.sha256(Path(self.rec("row-start")["base_voice"]))
        self.go("second-build", stop_at="row-start")
        self.bake("second-build")
        self.assertEqual(self.go("second-build"), "", self.said[-2000:])
        two = self.files()[0].read_bytes()
        self.assertIn("the files of row-start are gone, or are no longer the ones that it made", self.go("first-build", only=("row-clips",)))
        self.assertEqual(self.go("first-build", only=("row-start",)), "")                # by hand, as that says
        self.assertEqual(self.go("first-build"), "", self.said[-2000:])
        self.assertEqual(self.read_by("first-build"), {base})
        one = self.files()[0].read_bytes()
        self.assertNotEqual(one, two)
        for work, own in (("second-build", two), ("first-build", one)):                          # each gets its own file back
            self.assertEqual(self.go(work), "", self.said[-2000:])
            self.assertEqual(self.files()[0].read_bytes(), own)

    def test_d_a_build_that_an_earlier_version_finished_stays_finished(self):
        """Its records have no hashes of the row's files and no settings of `convert` in `made_of`. The model is a link here."""
        self.assertEqual(self.go("old", one_by_one=True), "", self.said[-2000:])
        for s in (*recipe.ROW_STAGES, "convert"):
            rec = self.rec(s)
            for k in ("files", "settings_sha256"):
                rec.pop(k, None)
            for k in ("BASE_VOICE_GGUF", "base with your voice", "key", "quant", "q4_0"):
                rec["made_of"].pop(k, None)
            (self.at / "old" / "records" / f"{s}.json").write_text(json.dumps(rec), encoding="utf-8")
        note = self.at / "old" / "languages" / "base-voice.json"
        note.write_text(json.dumps({k: v for k, v in json.loads(note.read_text()).items() if k != "sha256"}))
        for s in recipe.RUN_ORDER[1:recipe.RUN_ORDER.index("row-start")]:
            (self.at / "old" / "records" / f"{s}.json").write_text(json.dumps({"stage": s, "profile": "1_7b", "sets": {}, "train": {}, "weights_sha256": {}}))
        self.assertEqual((self.go("old"), self.said.count("finished already")), ("", 12))
        self.assertEqual(self.go("old", self.seed(2)), "", self.said[-2000:])     # and it can still be changed
        self.assertEqual((self.go("old", self.seed(2)), self.said.count("finished already")), ("", 12))

    def test_e_another_key_in_the_same_folder(self):
        self.assertEqual(self.go("key"), "", self.said[-2000:])
        was, cfg = self.files()[0].read_bytes(), copy.deepcopy(self.config)
        cfg["convert"]["key"] = "mine"
        self.assertEqual(self.go("key", cfg), "", self.said[-2000:])            # what `convert` compares with is filed under the key too
        self.assertEqual([x for x in recipe.ROW_STAGES if f"=== {x}\n" in self.said], ["row-start"])
        self.assertIn("cmn", gb.model_languages(self.cache / "mine"))
        self.assertEqual((self.go("key", cfg), self.said.count("finished already")), ("", 12))
        self.assertEqual((self.go("key"), self.files()[0].read_bytes()), ("", was))

    def test_6_after_another_bake_the_new_voice_is_what_is_converted(self):
        from safetensors.torch import load_file
        self.assertEqual(self.go("bake"), "", self.said[-2000:])
        old = Path(self.rec("row-train")["runs"]["seed-1"]["run"])
        w = load_file(self.bake("bake") / "model.safetensors")
        self.assertIn("row-choose was made for something else", self.go("bake", only=("convert",)))
        self.assertEqual(self.go("bake"), "", self.said[-2000:])
        self.assertTrue(load_file(self.at / "bake" / "row" / "model" / "model.safetensors")[rp.TABLE][3000:3002].equal(w[rp.TABLE][3000:3002]))
        self.assertNotEqual(Path(self.rec("row-train")["runs"]["seed-1"]["run"]), old)
        base = rp.sha256(Path(self.rec("row-start")["base_voice"]))
        self.assertEqual(self.read_by("bake"), {base})                      # none is left of the old voice
        self.assertEqual(self.go("bake", one_by_one=True), "", self.said[-2000:])

    def test_7_the_files_of_row_start_may_be_deleted(self):
        self.assertEqual(self.go("gone"), "", self.said[-2000:])
        for x in ("recipe-h1-row-start", "recipe-h1-base-voice"):
            shutil.rmtree(self.cache / x)
        self.assertEqual((self.go("gone"), self.said.count("finished already")), ("", 12))
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["train"]["seed"] = 2
        self.assertEqual(self.go("gone", cfg), "", self.said[-2000:])
        self.assertIn("=== row-start\n", self.said)

    def test_8_a_check_that_stops_leaves_no_step_files_and_has_a_way_on(self):
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["choice"]["cut_caught"] = 99
        said = self.go("checks", cfg)
        self.assertIn("openings that were cut off", said)
        self.assertIn("change seed_word under [language_row.choice]", said)
        self.assertEqual([x for x in self.cache.iterdir() if "step" in x.name] + list((self.at / "checks" / "row").glob("step-*")), [])
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["choice"]["seed_word"] = "another"
        self.assertEqual(self.go("checks", cfg), "", self.said[-2000:])
        # `row-choose` that is stopped has no record: its model is half made.
        with mock.patch.object(recipe, "weights_sha256", lambda d: (_ for _ in ()).throw(SystemExit("stopped"))):
            self.go("checks", cfg, only=("row-choose",))
        self.assertFalse((self.at / "checks" / "records" / "row-choose.json").exists())

    def test_9_a_linked_model_with_other_voices_is_refused_at_once(self):
        shutil.copytree(self.trained, one := self.at / "one-voice", symlinks=True)
        c = json.loads((one / "config.json").read_text())
        c["talker_config"]["spk_id"] = {self.VOICE: 3001}
        (one / "config.json").write_text(json.dumps(c))
        (at := self.at / "one" / "train" / "spk").mkdir(parents=True)
        (at / "final_merged").symlink_to(one, target_is_directory=True)
        (self.at / "one" / "records").mkdir()
        said = self.go("one", only=("row-start",))
        self.assertIn("Give the voices that it has, with their rows, as `voices` under [bake]", said)
        self.assertNotIn("run `recipe.py bake`", said)

    def test_4_wrong_inputs_are_refused(self):
        cfg = copy.deepcopy(self.config)
        cfg["language_row"]["voice"] = "nobody"
        self.assertIn("has no voice 'nobody'", self.go("x1", cfg))
        (self.at / "x2" / "train" / "spk").mkdir(parents=True)
        shutil.copytree(self.trained, model := self.at / "x2" / "train" / "spk" / "final_merged", symlinks=True)
        c = json.loads((model / "config.json").read_text())
        c["talker_config"]["codec_language_id"]["cmn"] = 2087
        (model / "config.json").write_text(json.dumps(c))
        (self.at / "x2" / "records").mkdir()
        for s in recipe.RUN_ORDER[1:7]:
            (self.at / "x2" / "records" / f"{s}.json").write_text(json.dumps({"profile": "1_7b", "sets": {}, "train": {}, "weights_sha256": {}}))
        self.assertIn("has a language cmn already: set [language_row].add = false", self.go("x2"))


class Profile(Case):
    def recipe(self, change, dry=True):
        cfg = copy.deepcopy(CONFIG)
        change(cfg["profile"]["v0_0_6"])
        (self.dir / "c.json").write_text(json.dumps(cfg), encoding="utf-8")
        with mock.patch.object(recipe.tomllib, "loads", json.loads):
            return recipe.Recipe(self.dir / "c.json", dry, "v0_0_6")

    def test_a_gap_is_refused_by_name(self):
        for words, change in (("start_sha256", lambda p: p["pins"].pop("start_sha256")), ("clips.kept", lambda p: p["pins"]["clips"].pop("kept")),
                              ("candidates.b.seed", lambda p: p["candidates"]["b"].pop("seed")),
                              ("is not one of its candidates", lambda p: p.update(released="c"))):
            with self.subTest(words):
                self.refused(words, recipe.check_pins, self.recipe(change))
        self.refused("another", recipe.check_pins, self.recipe(lambda p: p["pins"].update(runtime_pin="another")))
        with mock.patch.object(recipe.tomllib, "loads", lambda t: copy.deepcopy(CONFIG)):
            r = recipe.Recipe(ROOT / "recipe.toml", True, "1_7b")
        self.refused("needs --profile v0_0_6", recipe.STAGES["row-package"], r)      # its row is made and judged by other stages

    def test_the_sound_codec_is_v0_0_5_s(self):
        self.assertEqual(CONFIG["profile"]["v0_0_6"]["pins"]["codec_sha256"], CONFIG["profile"]["1_7b"]["release"][rp.CODEC_FILE])
        self.refused("leaves out codec_sha256", recipe.check_pins, self.recipe(lambda p: p["pins"].pop("codec_sha256")))

    def test_the_kept_clips_in_the_profile(self):
        clips = CONFIG["profile"]["v0_0_6"]["pins"]["clips"]
        self.assertEqual(sum(rc.bits(clips["kept"], clips["made"])), 646)
        self.assertGreaterEqual(646, RULES["use"])

    def test_the_candidates_are_whole(self):
        c = CONFIG["profile"]["v0_0_6"]["candidates"]
        for n, x in c.items():
            self.assertEqual(set(x["sha256"]), {*rp.PACKAGE_FILES, "row", *rp.TALKERS}, n)
            self.assertTrue(all(len(h) == 64 for h in x["sha256"].values()), n)
        same = [k for k in c["a"]["sha256"] if c["a"]["sha256"][k] == c["b"]["sha256"][k]]
        self.assertEqual(sorted(same), ["adapter_config.json", "adapter_model.safetensors", "extra_tensors.safetensors"])


if __name__ == "__main__":
    unittest.main()

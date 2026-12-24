"""apply_adapter.py on a small made-up base and package: the normal build, the voice-only build, and what its check
refuses. Needs torch and safetensors, no GPU and no model files.

    python scripts/test_apply_adapter.py
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

import apply_adapter as aa

TABLE = "talker.model.codec_embedding.weight"
LORA = "talker.model.layers.0.self_attn.q_proj.weight"
OTHER = "talker.model.norm.weight"
ENCODER = "speaker_encoder.fc.weight"


class ApplyAdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base, self.pkg = self.dir / "base", self.dir / "pkg"
        g = torch.Generator().manual_seed(1)
        rnd = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
        (self.base / "speech_tokenizer").mkdir(parents=True)
        (self.base / "speech_tokenizer" / "config.json").write_text("{}", encoding="utf-8")
        (self.base / "vocab.json").write_text("{}", encoding="utf-8")
        save_file({TABLE: rnd(8, 4).bfloat16(), LORA: rnd(4, 4).bfloat16(), OTHER: rnd(4).bfloat16(),
                   ENCODER: rnd(3).bfloat16()}, str(self.base / "model.safetensors"))
        (self.base / "config.json").write_text(json.dumps(
            {"tts_model_size": "1b7", "tts_model_type": "base", "talker_config": {"spk_id": {}, "hidden_size": 4,
             "codec_language_id": {"chinese": 1, "english": 2}}}), encoding="utf-8")
        self.pkg.mkdir()
        stem = "base_model.model." + LORA[:-len(".weight")]
        self.A, self.B = rnd(2, 4), rnd(4, 2)
        save_file({f"{stem}.lora_A.weight": self.A, f"{stem}.lora_B.weight": self.B},
                  str(self.pkg / "adapter_model.safetensors"))
        self.rows = rnd(2, 4).bfloat16().float()         # as published: float32 that bfloat16 holds exactly
        save_file({f"{TABLE}::rows": torch.tensor([5, 6], dtype=torch.int32), f"{TABLE}::values": self.rows},
                  str(self.pkg / "extra_tensors.safetensors"))
        (self.pkg / "adapter_config.json").write_text(json.dumps(
            {"r": 2, "lora_alpha": 4, "_target_config": {"tts_model_type": "custom_voice",
             "talker_config.spk_id": {"v": 5, "w": 6}, "talker_config.spk_is_dialect": {"v": False, "w": False}}}),
            encoding="utf-8")
        for doc in ("README.md", "LICENSE"):
            (self.pkg / doc).write_text(doc, encoding="utf-8")

    def run_script(self, *args) -> tuple[int, str]:
        said = io.StringIO()
        argv = ["apply_adapter.py", "--base", str(self.base), "--adapter", str(self.pkg), *map(str, args)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                rc = aa.main()
            except SystemExit as e:
                rc = e.code
        return rc, said.getvalue()

    def build(self, name, *args) -> Path:
        out = self.dir / name
        rc, said = self.run_script("--out", out, *args)
        self.assertEqual(rc, 0, said)
        return out

    def weights(self, d: Path) -> dict:
        return load_file(str(d / "model.safetensors"))

    def test_normal_build_applies_the_weight_change_the_rows_and_the_config(self):
        base, out = self.weights(self.base), self.build("full")
        w = self.weights(out)
        self.assertEqual(set(w), {TABLE, LORA, OTHER})
        self.assertTrue(torch.equal(w[LORA], (base[LORA].float() + (self.B @ self.A) * 2.0).bfloat16()))
        self.assertTrue(torch.equal(w[OTHER], base[OTHER]))
        self.assertTrue(torch.equal(w[TABLE][5:7].float(), self.rows))
        self.assertTrue((out / "README.md").exists())

    def test_voice_only_changes_the_two_rows_and_nothing_else(self):
        base, full, out = self.weights(self.base), self.build("full"), self.build("voice", "--voice-only")
        w = self.weights(out)
        self.assertEqual(set(w), {TABLE, LORA, OTHER})
        for k in (LORA, OTHER):
            self.assertTrue(torch.equal(w[k], base[k]), k)
        changed = [r for r in range(8) if not torch.equal(w[TABLE][r], base[TABLE][r])]
        self.assertEqual(changed, [5, 6])
        self.assertTrue(torch.equal(w[TABLE], self.weights(full)[TABLE]))
        self.assertEqual((out / "config.json").read_bytes(), (full / "config.json").read_bytes())
        self.assertTrue((out / "speech_tokenizer" / "config.json").exists())
        self.assertFalse((out / "README.md").exists())      # it describes the Cantonese model
        self.assertTrue((out / "LICENSE").exists())

    def test_voice_only_does_not_read_the_weight_changes(self):
        (self.pkg / "adapter_model.safetensors").unlink()
        self.build("voice", "--voice-only")

    def test_a_linked_speech_tokenizer_is_left_as_the_link(self):
        out = self.dir / "voice"
        out.mkdir()
        try:
            (out / "speech_tokenizer").symlink_to(self.base / "speech_tokenizer", target_is_directory=True)
        except OSError:
            self.skipTest("no permission to make a link here")
        self.build("voice", "--voice-only")
        self.assertTrue((out / "speech_tokenizer").is_symlink())

    def test_refusals_before_building(self):
        rc, said = self.run_script("--out", self.dir / "x", "--voice-only", "--trainable")
        self.assertEqual(rc, 2, said)
        rc, said = self.run_script("--voice-only")
        self.assertIn("--out is required", said)
        (self.pkg / "extra_tensors.safetensors").unlink()
        rc, said = self.run_script("--out", self.dir / "x", "--voice-only")
        self.assertEqual(rc, 2, said)
        self.assertFalse((self.dir / "x").exists())

    def check(self, d: Path) -> tuple[int, str]:
        return self.run_script("--check-voice-only", d)

    def test_a_package_whose_config_names_no_voice(self):
        """An empty or null voice list says as little as a missing one, and the answer is about the config, not the rows."""
        voice = self.build("voice", "--voice-only")
        f = self.pkg / "adapter_config.json"
        cfg = json.loads(f.read_text(encoding="utf-8"))
        for how, speakers in (("missing", ...), ("empty", {}), ("null", None)):
            cfg["_target_config"].pop("talker_config.spk_id", None)
            if speakers is not ...:
                cfg["_target_config"]["talker_config.spk_id"] = speakers
            f.write_text(json.dumps(cfg), encoding="utf-8")
            with self.subTest(how, build="voice only"):
                rc, said = self.run_script("--out", self.dir / "x", "--voice-only")
                self.assertEqual((rc, said.strip()), (1, aa.NO_TARGET))
            with self.subTest(how, build="checked later"):
                rc, said = self.check(voice)
                self.assertEqual(rc, 1, said)
                self.assertIn(aa.NO_TARGET, said)
                self.assertNotIn("carries no voice rows", said)
            with self.subTest(how, build="normal"):
                rc, said = self.run_script("--out", self.dir / "x")
                self.assertEqual(rc, 1, said)
                self.assertIn("row 5 is carried and no voice or language name points at it", said)
            with self.subTest(how, build="normal, without the rows"):
                rows = (self.pkg / "extra_tensors.safetensors").read_bytes()
                (self.pkg / "extra_tensors.safetensors").unlink()
                rc, said = self.run_script("--out", self.dir / "x")
                self.assertEqual((rc, said.strip()), (1, aa.NO_TARGET))
                (self.pkg / "extra_tensors.safetensors").write_bytes(rows)
            self.assertFalse((self.dir / "x").exists())

    def test_check_passes_a_voice_only_build_and_writes_nothing(self):
        out = self.build("voice", "--voice-only")
        before = {p: p.stat().st_mtime_ns for p in self.dir.rglob("*")}
        rc, said = self.check(out)
        self.assertEqual(rc, 0, said)
        self.assertIn("2 tensors identical to the base, 1 speaker-encoder tensors dropped", said)
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.dir.rglob("*")}, before)

    def test_check_refuses_every_planted_fault_and_names_it(self):
        def last_bit(t, i):                              # the smallest change a bfloat16 weight can carry
            t.view(torch.int16).reshape(-1)[i] ^= 1

        def other_voice(w):
            w[TABLE][5] = w[TABLE][4]

        plants = {
            "one weight off by its last bit": (lambda w: last_bit(w[OTHER], 0), f"{OTHER}: differs from the base"),
            "a weight change applied": (lambda w: w[LORA].add_(1.0), f"{LORA}: differs from the base"),
            "another vector at the voice row": (other_voice, f"{TABLE} row 5: not the released row"),
            "a voice row off by its last bit": (lambda w: last_bit(w[TABLE], 6 * 4), f"{TABLE} row 6: not the released"),
            "a third row changed": (lambda w: last_bit(w[TABLE], 2 * 4), f"{TABLE}: 1 other row(s) differ"),
            "a tensor missing": (lambda w: w.pop(OTHER), f"{OTHER}: missing"),
            "the speaker encoder kept": (lambda w: w.update({ENCODER: torch.zeros(3).bfloat16()}), f"{ENCODER}: not in"),
            "another precision": (lambda w: w.update({OTHER: w[OTHER].float()}), f"{OTHER}: (4,) torch.float32"),
        }
        out = self.build("voice", "--voice-only")
        clean = (out / "model.safetensors").read_bytes()
        for what, (plant, says) in plants.items():
            with self.subTest(plant=what):
                (out / "model.safetensors").write_bytes(clean)
                w = {k: v.clone() for k, v in self.weights(out).items()}
                plant(w)
                save_file(w, str(out / "model.safetensors"))
                rc, said = self.check(out)
                self.assertEqual(rc, 1, said)
                self.assertEqual(said.count("FAULT"), 1, said)
                self.assertIn(says, said)

    def test_check_refuses_a_config_that_does_not_name_the_voices(self):
        out = self.build("voice", "--voice-only")
        cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
        cfg["talker_config"]["spk_id"] = {"v": 5}
        (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        rc, said = self.check(out)
        self.assertEqual(rc, 1, said)
        self.assertIn("differs at talker_config.spk_id", said)

    def test_check_refuses_the_normal_build(self):
        rc, said = self.check(self.build("full"))
        self.assertEqual(rc, 1, said)
        self.assertIn(f"{LORA}: differs from the base", said)

    def test_a_build_the_check_refuses_does_not_report_success(self):
        with mock.patch.object(aa, "voice_only_faults", return_value=["planted"]):
            rc, said = self.run_script("--out", self.dir / "voice", "--voice-only")
        self.assertEqual(rc, 1, said)
        self.assertIn("is NOT the base", said)

    # ------------------------------------------------------------------ a package that trained a language's row
    NAMES = {"chinese": 1, "english": 2, "yue": 1, "cmn": 3}

    def merged(self) -> tuple[dict, dict]:
        """The checkpoint such a package came from: the normal build, with row 1 trained and row 3 the base's row 1."""
        base, out = self.weights(self.base), self.build("before-languages")
        w, cfg = self.weights(out), json.loads((out / "config.json").read_text(encoding="utf-8"))
        w[TABLE][3], w[TABLE][1] = base[TABLE][1], torch.tensor([0.5, -0.25, 1.5, 2.0])
        cfg["talker_config"]["codec_language_id"] = dict(self.NAMES)
        return w, cfg

    def say_names(self, names) -> None:
        f = self.pkg / "adapter_config.json"
        cfg = json.loads(f.read_text(encoding="utf-8"))
        cfg["_target_config"]["talker_config.codec_language_id"] = names
        f.write_text(json.dumps(cfg), encoding="utf-8")

    def write_file(self, rows, names=None, rel="lora_adapter/language_rows.safetensors") -> None:
        """The rows as the trainer saves them beside its adapter."""
        (self.pkg / rel).parent.mkdir(exist_ok=True)
        save_file({f"{TABLE}.{r}": v.clone() for r, v in rows.items()}, str(self.pkg / rel),
                  metadata={"codec_language_id": json.dumps(self.NAMES if names is None else names)})

    def write_extra(self, rows) -> None:
        """The rows among the voices', as a package recovered from the merged model has them."""
        rows = {5: self.rows[0], 6: self.rows[1], **rows}
        save_file({f"{TABLE}::rows": torch.tensor(sorted(rows), dtype=torch.int32),
                   f"{TABLE}::values": torch.stack([rows[r].float() for r in sorted(rows)])},
                  str(self.pkg / "extra_tensors.safetensors"))

    def write_report(self, rows, rel="docs/recovery_report.json") -> None:
        """recover_lora.py's record of the rows that training changed."""
        (self.pkg / rel).parent.mkdir(exist_ok=True)
        (self.pkg / rel).write_text(json.dumps({"unexplained": [{"tensor": OTHER, "carried_as": "NOT CARRIED"},
                                                                {"tensor": TABLE, "changed_rows": rows}]}), encoding="utf-8")

    def packages(self, rows):
        """Every way a package can hold the rows, one after the other: (what, the files it takes them from)."""
        extra = (self.pkg / "extra_tensors.safetensors").read_bytes()
        cfg = (self.pkg / "adapter_config.json").read_bytes()
        for what, rel, names in (("beside the adapter", "lora_adapter/language_rows.safetensors", False),
                                 ("at the top", "language_rows.safetensors", False),
                                 ("beside the adapter, named twice", "lora_adapter/language_rows.safetensors", True)):
            self.write_file(rows, rel=rel)
            if names:
                self.say_names(self.NAMES)
            yield what, [rel]
            (self.pkg / rel).unlink()
        self.write_extra(rows)
        yield "among the voices' rows", []
        (self.pkg / "extra_tensors.safetensors").write_bytes(extra)
        (self.pkg / "adapter_config.json").write_bytes(cfg)

    def test_language_rows_and_names_give_the_merged_checkpoint(self):
        want, cfg = self.merged()
        row = lambda r: hashlib.sha256(want[TABLE][r].view(torch.int16).numpy().tobytes()).hexdigest()  # noqa: E731
        for i, (what, files) in enumerate(self.packages({1: want[TABLE][1], 3: want[TABLE][3]})):
            with self.subTest(what):
                out = self.build(f"lang{i}")
                got = self.weights(out)
                self.assertEqual(got.keys(), want.keys())
                for k in want:
                    self.assertEqual(got[k].dtype, want[k].dtype, k)
                    self.assertTrue(torch.equal(got[k], want[k]), k)
                self.assertEqual(json.loads((out / "config.json").read_text(encoding="utf-8")), cfg)
                record = json.loads((out / "language_rows.json").read_text(encoding="utf-8"))
                self.assertEqual(record["rows"], {"1": {"names": ["chinese", "yue"], "sha256": row(1)},
                                                  "3": {"names": ["cmn"], "sha256": row(3)}})
                self.assertEqual(record["package_files_sha256"],
                                 {f: hashlib.sha256((self.pkg / f).read_bytes()).hexdigest() for f in files})

    def test_a_package_without_a_target_config_is_refused_for_that(self):
        want, _ = self.merged()
        f = self.pkg / "adapter_config.json"
        cfg = json.loads(f.read_text(encoding="utf-8"))
        del cfg["_target_config"]
        f.write_text(json.dumps(cfg), encoding="utf-8")
        rc, said = self.run_script("--out", self.dir / "x")
        self.assertEqual(rc, 1, said)
        self.assertIn("carries no _target_config", said)
        self.assertNotIn("no voice or language name points at it", said)
        self.assertFalse((self.dir / "x").exists(), "refused before anything is written")
        for left in ({}, {"tts_model_type": "custom_voice"}):  # the voices' rows are there, and their names are not
            f.write_text(json.dumps({**cfg, "_target_config": left}), encoding="utf-8")
            rc, said = self.run_script("--out", self.dir / "x", "--voice-only")
            self.assertEqual((rc, "carries no _target_config that names the voices" in said), (1, True), said)
            self.assertFalse((self.dir / "x").exists())
        f.write_text(json.dumps(cfg), encoding="utf-8")
        self.build("trainable", "--trainable")           # needs no voice names, and built before language rows existed
        # One row in the languages' file, the other among the voices' rows: the names reach both.
        self.write_file({3: want[TABLE][3]}, self.NAMES)
        self.write_extra({1: want[TABLE][1]})
        self.assertTrue(torch.equal(self.weights(self.build("both", "--trainable"))[TABLE], want[TABLE]))
        self.assertEqual(sorted(json.loads((self.dir / "both" / "language_rows.json").read_text())["rows"]), ["1", "3"])

    def test_the_trainable_build_keeps_the_languages(self):
        want, _ = self.merged()
        self.write_file({1: want[TABLE][1], 3: want[TABLE][3]})
        out = self.build("trainable", "--trainable")
        cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["tts_model_type"], cfg["talker_config"]["codec_language_id"]), ("base", self.NAMES))
        self.assertTrue(torch.equal(self.weights(out)[TABLE], want[TABLE]))
        self.assertIn(ENCODER, self.weights(out))

    def test_a_package_without_language_rows_says_nothing_about_them(self):
        out = self.build("full")
        self.assertFalse((out / "language_rows.json").exists())
        self.assertEqual(json.loads((out / "config.json").read_text(encoding="utf-8"))["talker_config"]
                         ["codec_language_id"], {"chinese": 1, "english": 2})

    def test_language_rows_that_do_not_add_up_are_refused_by_name(self):
        want, _ = self.merged()
        both = {1: want[TABLE][1], 3: want[TABLE][3]}
        extra, cfg = [(self.pkg / n).read_bytes() for n in ("extra_tensors.safetensors", "adapter_config.json")]
        only = lambda r: {r: both[r]}  # noqa: E731
        wrong_key = lambda: save_file({OTHER: both[1]}, str(self.pkg / "language_rows.safetensors"))  # noqa: E731
        plants = {
            "the file left out": (lambda: self.say_names(self.NAMES), ["'cmn' is row 3", "'yue' is row 1"]),
            "a row left out of the file": (lambda: self.write_file(only(1)), ["'cmn' is row 3, and the package does not"]),
            "an alias of a row that is not there": (lambda: self.write_file(only(3)), ["'yue' is row 1, and the package"]),
            "a row left out of the voices' file": (lambda: (self.write_extra(only(1)), self.say_names(self.NAMES)),
                                                   ["'cmn' is row 3"]),
            "a row no name reaches": (lambda: self.write_file(both, {"yue": 1}), ["row 3 is carried and no voice or"]),
            "a row among the voices' that no name reaches": (lambda: self.write_extra(only(3)), ["row 3 is carried and no"]),
            "the file and the names left out": (lambda: self.write_report([1, 3, 5, 6]), ["training changed row 1 (",
                                                                                         "training changed row 3 ("]),
            "two rows for one name": (lambda: (self.write_file(both), self.say_names({**self.NAMES, "cmn": 1})),
                                      ["'cmn' is row 1 and, in lora_adapter/language_rows.safetensors, row 3"]),
            "two values for one row": (lambda: (self.write_file(both), self.write_extra({1: both[3]})),
                                       ["row 1 has two different values, the second in extra_tensors"]),
            "another tensor in the file": (wrong_key, [f"{OTHER} is not a row of"]),
        }
        for what, (plant, says) in plants.items():
            with self.subTest(plant=what):
                plant()
                for args in ((), ("--trainable",)):
                    rc, said = self.run_script("--out", self.dir / "x", *args)
                    self.assertEqual(rc, 1, said)
                    self.assertIn("refusing to build", said)
                    for x in says:
                        self.assertIn(x, said)
                    self.assertFalse((self.dir / "x").exists())
            for rel in (*aa.LANGUAGE_FILES, *aa.REPORTS):
                (self.pkg / rel).unlink(missing_ok=True)
            (self.pkg / "extra_tensors.safetensors").write_bytes(extra)
            (self.pkg / "adapter_config.json").write_bytes(cfg)

    def test_a_report_that_agrees_changes_nothing(self):
        want, _ = self.merged()
        plain = self.build("plain")
        self.write_report([5, 6])
        self.assertEqual((self.build("again") / "model.safetensors").read_bytes(), (plain / "model.safetensors").read_bytes())
        self.write_report([1, 3, 5, 6])
        self.write_file({1: want[TABLE][1], 3: want[TABLE][3]})
        self.assertTrue(torch.equal(self.weights(self.build("rows"))[TABLE], want[TABLE]))
        self.write_report([5, 6], "recovery_report.json")     # a new report, not packaged yet, beside an older package's
        (self.pkg / "lora_adapter" / "language_rows.safetensors").unlink()
        self.build("new-report")

    def test_voice_only_leaves_out_a_row_without_a_name(self):
        plain = self.build("voice", "--voice-only")
        self.write_extra({3: torch.ones(4)})
        out = self.build("voice3", "--voice-only")
        self.assertEqual((out / "model.safetensors").read_bytes(), (plain / "model.safetensors").read_bytes())

    def test_voice_only_leaves_the_languages_out(self):
        """The untouched base keeps its own languages, however the package holds the trained ones."""
        want, _ = self.merged()
        plain = self.build("voice", "--voice-only")
        for i, (what, _) in enumerate(self.packages({1: want[TABLE][1], 3: want[TABLE][3]})):
            with self.subTest(what):
                out = self.build(f"voice{i}", "--voice-only")
                for name in ("model.safetensors", "config.json"):
                    self.assertEqual((out / name).read_bytes(), (plain / name).read_bytes(), name)
                self.assertFalse((out / "language_rows.json").exists())
                self.assertEqual(self.check(out)[0], 0)
                rc, said = self.check(self.build(f"full{i}"))
                self.assertEqual(rc, 1, said)
                self.assertIn(f"{TABLE}: 2 other row(s) differ from the base, first [1, 3]", said)
                self.assertIn("talker_config.codec_language_id", said)


if __name__ == "__main__":
    unittest.main()

"""apply_adapter.py on a small made-up base and package: the normal build, the voice-only build, and what its check
refuses. Needs torch and safetensors, no GPU and no model files.

    python scripts/test_apply_adapter.py
"""
import contextlib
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
            {"tts_model_size": "1b7", "tts_model_type": "base", "talker_config": {"spk_id": {}, "hidden_size": 4}}),
            encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()

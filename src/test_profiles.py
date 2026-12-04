"""The profiles and the one-command run, on the CPU: every profile resolves and dry-runs, an unpinned or mismatched
input is refused by name, and verify names the first stage that differs. No GPU, model or data is touched.

    python src/test_profiles.py
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe.py"
sys.path.insert(0, str(ROOT))
import recipe  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:                     # Python 3.10
    import tomli as tomllib

CONFIG = tomllib.loads((ROOT / "recipe.toml").read_text(encoding="utf-8"))
PROFILES = sorted(CONFIG.get("profile", {}))


def run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("RECIPE_", "TTS_BASE"))}
    e.update(env or {}, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(RECIPE), *args], capture_output=True, text=True, encoding="utf-8",
                          env=e)


class Profiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def config(self, edit):
        """recipe.toml with one textual edit, written to a temporary file."""
        text = (ROOT / "recipe.toml").read_text(encoding="utf-8")
        new = edit(text)
        self.assertNotEqual(new, text, "the edit did not apply")
        p = self.dir / "recipe.toml"
        p.write_text(new, encoding="utf-8")
        return p

    def test_there_is_a_profile(self):
        self.assertIn("1_7b", PROFILES)

    def test_every_profile_dry_runs_every_stage(self):
        for name in PROFILES:
            with self.subTest(profile=name):
                r = run("run", "--profile", name, "--dry-run")
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                stages = re.findall(r"^=== (\S+)", r.stdout, re.M)
                self.assertEqual(tuple(stages), recipe.RUN_ORDER)
                self.assertIn("trainer/sft_12hz_lora_mlflow.py".replace("/", os.sep), r.stdout)
                self.assertIn("cp_requant.py", r.stdout)

    def test_a_profile_overrides_only_what_it_names(self):
        cfg, prof = recipe.load_profile({"train": {"seed": 1, "lr": "1e-4"}, "profile": {"x": {
            "train": {"seed": 7}, "pins": {"runtime_pin": "abc"}}}}, "x")
        self.assertEqual(cfg["train"], {"seed": 7, "lr": "1e-4"})
        self.assertNotIn("pins", cfg)
        self.assertEqual(prof["pins"], {"runtime_pin": "abc"})

    def test_an_unpinned_input_is_refused_by_name(self):
        cfg = self.config(lambda t: re.sub(r'^runtime_pin = .*\n', "", t, flags=re.M))
        r = run("run", "--profile", "1_7b", "--dry-run", "--config", str(cfg))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unpinned: runtime_pin", r.stderr)

    def test_an_unpinned_selection_is_refused_by_name(self):
        cfg = self.config(lambda t: t.replace('zhhk = "record", ', ""))
        r = run("run", "--profile", "1_7b", "--dry-run", "--config", str(cfg))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("selection_sha256.zhhk", r.stderr)

    def test_another_trainer_is_refused(self):
        cfg = self.config(lambda t: re.sub(r'trainer_sha256 = "[0-9a-f]+"', 'trainer_sha256 = "' + "0" * 64 + '"', t))
        r = run("run", "--profile", "1_7b", "--dry-run", "--config", str(cfg))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("another trainer", r.stderr)

    def test_another_runtime_pin_is_refused(self):
        cfg = self.config(lambda t: re.sub(r'runtime_pin = "[0-9a-f]+"', 'runtime_pin = "' + "1" * 40 + '"', t))
        r = run("run", "--profile", "1_7b", "--dry-run", "--config", str(cfg))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("build_gguf_runtime.sh builds", r.stderr)


class Verify(unittest.TestCase):
    """verify against a made-up build: SHA256SUMS and stage records written by hand."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        self.work, self.cache = d / "work", d / "gguf"
        (self.work / "records").mkdir(parents=True)
        (self.cache / "k").mkdir(parents=True)
        self.sets = {"select": {"sets": {"language": {"transcripts_sha256": "a"}}},
                     "sets": {"train": {"language": {"sha256": "b"}}},
                     "train-lang": {"weights_sha256": {"model.safetensors": "c"}},
                     "train-spk": {"weights_sha256": {"model.safetensors": "d"}},
                     "bake": {"weights_sha256": {"model.safetensors": "e"}}}
        for stage, rec in self.sets.items():
            (self.work / "records" / f"{stage}.json").write_text(json.dumps({**rec, "profile": "t"}), encoding="utf-8")
        (self.cache / "k" / "SHA256SUMS").write_text("11  talker-q8_0.gguf\n22  talker-q4_0.gguf\n", encoding="utf-8")

    def config(self, release, stages):
        digest = lambda s, rec: recipe.stage_digest(s, rec)
        st = {s: digest(s, rec) for s, rec in self.sets.items()}
        st.update(stages)
        body = (ROOT / "recipe.toml").read_text(encoding="utf-8")
        body = body.replace('key = "recipe-h1"', 'key = "k"')
        body += "\n[profile.t]\n[profile.t.release]\n" + "".join(f'"{k}" = "{v}"\n' for k, v in release.items())
        body += "[profile.t.stages]\n" + "".join(f'"{k}" = "{v}"\n' for k, v in st.items())
        p = Path(self.tmp.name) / "recipe.toml"
        p.write_text(body, encoding="utf-8")
        return p

    def verify(self, cfg):
        return run("verify", "--profile", "t", "--config", str(cfg),
                   env={"RECIPE_WORK": str(self.work), "QWEN_TTS_GGUF_CACHE": str(self.cache)})

    def test_a_matching_build_passes(self):
        r = self.verify(self.config({"talker-q8_0.gguf": "11", "talker-q4_0.gguf": "22"}, {}))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rec = json.loads((self.work / "records" / "verify.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["matches_release"])

    def test_an_unrecorded_release_is_not_a_match(self):
        r = self.verify(self.config({"talker-q8_0.gguf": "", "talker-q4_0.gguf": "22"}, {}))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("not recorded", r.stdout)
        rec = json.loads((self.work / "records" / "verify.json").read_text(encoding="utf-8"))
        self.assertFalse(rec["matches_release"])

    def test_a_mismatch_names_the_first_stage_that_differs(self):
        cfg = self.config({"talker-q8_0.gguf": "11", "talker-q4_0.gguf": "99"}, {"train-spk": "f" * 64})
        r = self.verify(cfg)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("MISMATCH", r.stdout)
        self.assertIn("first stage that differs from the release build: train-spk", r.stdout)
        rec = json.loads((self.work / "records" / "verify.json").read_text(encoding="utf-8"))
        self.assertEqual(rec["first_differing_stage"], "train-spk")

    def test_stage_digest_changes_with_the_output(self):
        a = recipe.stage_digest("bake", {"weights_sha256": {"m": "1"}})
        b = recipe.stage_digest("bake", {"weights_sha256": {"m": "2"}})
        self.assertNotEqual(a, b)
        self.assertIsNone(recipe.stage_digest("cleanup", {}))


if __name__ == "__main__":
    unittest.main()

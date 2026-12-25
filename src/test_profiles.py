"""The profiles and the one-command run, on the CPU: every profile resolves and dry-runs, an unpinned or mismatched
input is refused by name, and verify names the first stage that differs. No GPU, model or data is touched.

    python src/test_profiles.py
"""
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
                own = CONFIG["profile"][name].get("run")
                self.assertEqual(tuple(stages), tuple(own or recipe.RUN_ORDER))
                for trainer in ("train_language_rows.py", *(() if own else ("sft_12hz_lora_mlflow.py",))):
                    self.assertIn(f"trainer/{trainer}".replace("/", os.sep), r.stdout)
                self.assertIn("cp_requant.py", r.stdout)

    def test_a_fresh_build_uses_no_list_and_no_hash_of_ours(self):
        out = run("run", "--profile", "1_7b", "--dry-run").stdout.partition("=== row-start")[2]
        self.assertIn("--release '{}'", out)
        self.assertIn("--expect-sha256 ''", out)
        kept = CONFIG["profile"]["v0_0_6"]["pins"]["clips"]["kept"][0]
        self.assertNotIn(kept, out)
        self.assertIn(kept, run("run", "--profile", "v0_0_6", "--dry-run").stdout)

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


class Languages(unittest.TestCase):
    """[train.languages] and replay_share through run --profile: the shipped lines, uncommented."""
    setUp, config = Profiles.setUp, Profiles.config
    LINES = ("replay_share = 0.15", "[train.languages]", "names = {", "copy = {", 'train = ["chinese"]',
             'primary_language = "chinese"', "primary_untagged_share = 0.25")

    def on(self, pin=None):
        def edit(text):
            for x in self.LINES:
                self.assertEqual(text.count("# " + x), 1, x)
                text = text.replace("# " + x, x)
            return text.replace('runtime_pin = "', f'replay_sha256 = "{pin}"\nruntime_pin = "', 1) if pin else text
        return self.config(edit)

    def replay(self):
        f = self.dir / "replay.jsonl"
        f.write_text('{"language": "cmn"}\n', encoding="utf-8")
        return f

    def dry(self, cfg, **env):
        return run("run", "--profile", "1_7b", "--dry-run", "--config", str(cfg), env=env)

    def test_off_no_command_names_a_language(self):
        """The two long phases train one language. The Mandarin row comes after them, in stages of its own."""
        out = run("run", "--profile", "1_7b", "--dry-run").stdout.partition("=== row-start")[0]
        self.assertIn("--init_model_path", out)
        self.assertNotIn("--language_plan", out)
        self.assertNotIn("--replay", out)
        self.assertNotIn("languages.py", out)

    def test_on_both_phases_and_the_check_get_the_plan(self):
        r = self.dry(self.on("record"), REPLAY_SET=str(self.replay()), RECIPE_WORK=str(self.dir / "work"))
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        stages = dict(zip(*[iter(re.split(r"^=== (\S+).*\n", r.stdout, flags=re.M)[1:])] * 2))
        for stage in ("train-lang", "train-spk"):
            cmd = stages[stage]
            self.assertRegex(cmd, r"--language_plan \S*language-plan.json")
            self.assertRegex(cmd, r"--replay_jsonl \S*replay.jsonl\S* --replay_share 0.15")
        self.assertRegex(stages["check"], r"languages\.py \S*language-plan.json")
        self.assertFalse((self.dir / "work").exists(), "a dry run writes nothing")

    def test_an_unpinned_or_changed_replay_set_is_refused_by_name(self):
        f = self.replay()
        r = self.dry(self.on(), REPLAY_SET=str(f))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unpinned: replay_sha256", r.stderr)
        r = self.dry(self.on("0" * 64), REPLAY_SET=str(f))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pins.replay_sha256 is " + "0" * 64, r.stderr)
        r = self.dry(self.on(hashlib.sha256(f.read_bytes()).hexdigest()), REPLAY_SET=str(f))
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])

    def test_the_tokenizer_copy_is_asked_for_in_both_phases(self):
        on = self.config(lambda t: t.replace("copy_speech_tokenizer = false", "copy_speech_tokenizer = true"))
        for cfg, n in ((RECIPE.with_name("recipe.toml"), 0), (on, 2)):
            r = self.dry(cfg)
            self.assertEqual((r.returncode, r.stdout.count("--copy_speech_tokenizer")), (0, n), r.stderr[-2000:])

    def test_a_share_without_a_plan_is_refused(self):
        cfg = self.config(lambda t: t.replace("# replay_share = 0.15", "replay_share = 0.15"))
        r = run("train-lang", "--dry-run", "--config", str(cfg))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("needs a [train.languages] table", r.stderr)

    def test_the_speaker_phase_takes_the_language_phases_plan(self):
        r = recipe.Recipe(self.on(), dry=False)
        r.paths["work"] = str(self.dir / "work")
        rec = self.dir / "work" / "records" / "train-lang.json"
        rec.parent.mkdir(parents=True)
        recipe.same_languages(r)                                    # no record yet: nothing to compare
        rec.write_text(json.dumps({"languages": {"plan": r.cfg["train"]["languages"]}}), encoding="utf-8")
        recipe.same_languages(r)
        for was in ({}, {"languages": {"plan": {}}}):
            rec.write_text(json.dumps(was), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "both phases take the same plan"):
                recipe.stage_train_spk(r)
        off = recipe.Recipe(RECIPE.with_name("recipe.toml"), dry=False)
        off.paths["work"] = r.paths["work"]
        rec.write_text(json.dumps({"languages": {"plan": {}}}), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "both phases take the same plan"):
            recipe.stage_train_spk(off)
        rec.write_text("{}", encoding="utf-8")
        recipe.same_languages(off)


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

    def test_a_repeated_run_checks_again(self):
        """A run that ended at verify and is given again: verify is not a finished stage, whatever its record says."""
        def again(cfg):
            r = recipe.Recipe(cfg, dry=False, profile="t")
            r.paths["work"] = str(self.work)
            r.prof["run"] = ["bake", "verify"]
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(recipe, "check_pins", lambda r: []), \
                 mock.patch.dict(os.environ, {"QWEN_TTS_GGUF_CACHE": str(self.cache)}):
                recipe.run_all(r)
        good, bad = {"talker-q8_0.gguf": "11", "talker-q4_0.gguf": "22"}, {"talker-q8_0.gguf": "11", "talker-q4_0.gguf": "99"}
        for _ in range(2):
            with self.assertRaisesRegex(SystemExit, "run stopped at verify: verify: the build does not match"):
                again(self.config(bad, {}))
        for _ in range(2):
            again(self.config(good, {}))
        with self.assertRaisesRegex(SystemExit, "run stopped at verify"):
            again(self.config(bad, {}))

    def test_stage_digest_changes_with_the_output(self):
        a = recipe.stage_digest("bake", {"weights_sha256": {"m": "1"}})
        b = recipe.stage_digest("bake", {"weights_sha256": {"m": "2"}})
        self.assertNotEqual(a, b)
        self.assertIsNone(recipe.stage_digest("cleanup", {}))


if __name__ == "__main__":
    unittest.main()

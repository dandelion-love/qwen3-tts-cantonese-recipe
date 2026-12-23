# SPDX-License-Identifier: Apache-2.0
"""Training one language row of a finished model: what trains, what must not, a resume, the export, and the GGUF.

    python trainer/test_train_language_rows.py

CPU only, nothing to download: the tiny random Qwen3-TTS of test_languages.py, given two baked voices. The real train()
and export() run on it from the command line's arguments down. The GGUF part needs the runtime's converter and skips
without it. Set APPLY_ADAPTER to a copy of scripts/apply_adapter.py that reads language_rows.safetensors to check that
the release build takes the row too; it skips without one.

Every rule is shown both ways: the real code passes, and a planted fault is refused or seen.
"""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import languages as lg  # noqa: E402
import test_languages as tl  # noqa: E402  (sets the CPU-only environment first)
import train_language_rows as R  # noqa: E402

M, TABLE = tl.M, tl.TABLE
PLAN = {"names": {"cmn": 2087, "mandarin": 2087}, "copy": {"cmn": "chinese"}, "train": ["cmn"]}
VOICES = {"voice_a": 3000, "voice_b": 3001}
APPLY = os.environ.get("APPLY_ADAPTER") or str(Path(__file__).resolve().parents[1] / "scripts" / "apply_adapter.py")


def finished_model(base: Path, path: Path) -> Path:
    """`base` as a finished fine-tune: other weights, two baked voices, no speaker encoder, and its `chinese` row the
    base's."""
    shutil.copytree(base, path)
    sd = {k: v for k, v in load_file(base / "model.safetensors").items() if not k.startswith("speaker_encoder.")}
    torch.manual_seed(11)
    for k in [k for k in sd if k.endswith("q_proj.weight")]:
        sd[k] = sd[k] + 0.01 * torch.randn_like(sd[k])
    for r in VOICES.values():
        sd[TABLE][r] = torch.randn(tl.D).to(sd[TABLE].dtype)
    save_file(sd, path / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((base / "config.json").read_text())
    cfg["tts_model_type"] = "custom_voice"
    cfg["talker_config"]["spk_id"] = dict(VOICES)
    cfg["talker_config"]["spk_is_dialect"] = {v: False for v in VOICES}
    (path / "config.json").write_text(json.dumps(cfg, indent=1))
    return path


def data_rows(n: int, first: int, language="cmn") -> list:
    out = []
    for i in range(first, first + n):
        rng = np.random.default_rng(i)
        out.append({"text": f"line {i} " + "y" * (i % 4), "audio": f"clip{i}.flac", "language": language,
                    "audio_codes": rng.integers(0, 40, size=(4 + i % 6, 16)).tolist()})
    return out


class Work(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.base = tl.tiny_checkpoint(cls.dir / "base")
        cls.start = finished_model(cls.base, cls.dir / "start")
        cls.plan = cls.dir / "plan.json"
        cls.plan.write_text(json.dumps(PLAN))
        cls.train_set = tl.write_jsonl(cls.dir / "train.jsonl", data_rows(11, 0))
        cls.dev_set = tl.write_jsonl(cls.dir / "dev.jsonl", data_rows(4, 100))
        cls.run_a, cls.said = cls.dir / "run-a", ""
        cls.said = cls.go(cls.run_a)
        cls.made = cls.dir / "made"
        cls.exported = json.loads(cls.ship(cls.run_a, 8, cls.made).splitlines()[-1])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def call(cls, *argv) -> str:
        text = io.StringIO()
        with mock.patch.object(M, "Qwen3TTSTokenizer", tl.StubTokenizer), contextlib.redirect_stdout(text):
            R.main([str(a) for a in argv])
        return text.getvalue()

    @classmethod
    def go(cls, out, *extra, **changed) -> str:
        args = {"start": cls.start, "language_plan": cls.plan, "speaker": "voice_a", "train_jsonl": cls.train_set,
                "dev_jsonl": cls.dev_set, "out": out, "steps": 8, "batch_size": 2, "accumulate": 2, "lr": 0.02,
                "warmup": 2, "checkpoint_every": 2, "seed": 1, **changed}
        return cls.call("train", *[x for k, v in args.items() for x in (f"--{k}", v)], *extra)

    @classmethod
    def ship(cls, run, step, out, start=None) -> str:
        return cls.call("export", "--start", start or cls.start, "--run", run, "--step", step, "--out", out)

    def refused(self, words: str, fn, *a, **k):
        with self.assertRaises(SystemExit) as got:
            fn(*a, **k)
        self.assertIn(words, str(got.exception))

    def log(self, run, kind="step") -> list:
        return [e for e in map(json.loads, (run / R.LOG).read_text().splitlines()) if e["kind"] == kind]


class Training(Work):
    def test_the_loss_falls_and_only_the_row_moves(self):
        dev = self.log(self.run_a, "dev")
        self.assertEqual([d["step"] for d in dev], [0, 2, 4, 6, 8])
        long = self.dir / "long"
        self.go(long, steps=60, checkpoint_every=60, batch_size=4)
        losses = [e["talker"] for e in self.log(long)]
        self.assertLess(np.mean(losses[-10:]), np.mean(losses[:5]))
        new, old = load_file(self.made / "model.safetensors"), load_file(self.start / "model.safetensors")
        self.assertEqual(new.keys(), old.keys())
        self.assertEqual([k for k in new if R.raw(new[k]) != R.raw(old[k])], [TABLE])
        self.assertEqual((new[TABLE] != old[TABLE]).any(1).nonzero().flatten().tolist(), [2087])
        self.assertFalse(torch.equal(new[TABLE][2087], old[TABLE][2055]), "the row trained")
        self.assertEqual(R.steps_saved(self.run_a), [0, 2, 4, 6, 8])

    def test_step_0_is_the_copy(self):
        out = self.dir / "zero"
        self.ship(self.run_a, 0, out)
        t = load_file(out / "model.safetensors")[TABLE]
        self.assertTrue(torch.equal(t[2087], t[2055]))

    def test_the_prompt_is_the_renderers(self):
        """The embeddings of the first positions, against those qwen_tts sends its talker for the baked voice."""
        langs = R.plan_for(self.plan, self.start)
        with mock.patch.object(M, "Qwen3TTSTokenizer", tl.StubTokenizer):
            model, processor = R.loaded(self.start, "cpu")
            q = tl.Qwen3TTSModel.from_pretrained(str(self.made), dtype=torch.bfloat16)
        row = json.loads(self.train_set.read_text().splitlines()[3])
        table = model.talker.model.codec_embedding
        param = lg.attach_rows(table, [2087])
        with torch.no_grad():
            param.copy_(load_file(self.made / "model.safetensors")[TABLE][2087][None].float())
        data = R.RowDataset([row], processor, model.config, languages=langs)
        ours = R.embeddings(model, data.collate_fn([data[0]]), VOICES["voice_a"])
        got = []

        def capture(*a, **k):
            got.append(k["inputs_embeds"])
            raise tl.Killed

        def rendered(**k):
            got.clear()
            q.model.talker.generate = capture
            with contextlib.suppress(tl.Killed):
                q.generate_custom_voice(text=row["text"], non_streaming_mode=True, **k)
            return tl.differs_at(ours, got[0][0])

        self.assertEqual(rendered(speaker="voice_a", language="cmn"), [])
        self.assertEqual(rendered(speaker="voice_a", language="chinese"), [5], "PLANT: another language's row")
        self.assertEqual(rendered(speaker="voice_b", language="cmn"), [7], "PLANT: another voice")

    def test_a_split_batch_is_the_same_step(self):
        whole = self.dir / "whole"
        self.go(whole, batch_size=4, accumulate=1, steps=2, warmup=1)
        split = self.dir / "split"
        self.go(split, batch_size=2, accumulate=2, steps=2, warmup=1)
        a, b = self.log(whole)[0], self.log(split)[0]
        self.assertAlmostEqual(a["talker"], b["talker"], delta=0.02)        # bf16 weights: padding moves the last bits
        self.assertAlmostEqual(a["grad"] / b["grad"], 1, delta=0.05)

    def test_no_weight_decay_and_one_parameter(self):
        seen, real = [], torch.optim.AdamW

        def make(params, **k):
            seen.append((list(params), k))
            return real(seen[-1][0], **k)

        with mock.patch.object(torch.optim, "AdamW", make):
            self.go(self.dir / "optim", steps=1, warmup=1)
        (params, k), = seen
        self.assertEqual((len(params), tuple(params[0].shape), k["weight_decay"]), (1, (1, tl.D), 0.0))

    def test_the_bound(self):
        """A huge learning rate: held to the longest named row; without the bound it runs away."""
        longest = load_file(self.start / "model.safetensors")[TABLE][sorted(tl.BASE_LANGUAGES.values())].float().norm(dim=1).max()
        self.go(self.dir / "held", lr=1.0)
        self.go(self.dir / "free", lr=1.0, max_row_norm=0)
        held, free = self.log(self.dir / "held"), self.log(self.dir / "free")
        self.assertLessEqual(max(e["norm"] for e in held), float(longest) * 1.0001)
        self.assertTrue(any(e["bounded"] for e in held))
        self.assertGreater(free[-1]["norm"], 2 * float(longest))
        self.assertFalse(any(e["bounded"] for e in free))

    def test_the_code_predictor_loss_counts_when_asked(self):
        self.go(self.dir / "sub", steps=2, warmup=1, sub_talker_weight=0.3)
        self.assertIn("sub", self.log(self.dir / "sub")[0])
        self.assertNotIn("sub", self.log(self.run_a)[0])
        a, b = (R.read_step(R.step_dir(self.dir / d, 2), R.read_json(self.dir / d / R.RUN_JSON)["fingerprint"])["rows"]
                for d in ("sub", "run-a"))
        self.assertFalse(torch.equal(a, b))

    def test_the_opening_loss_is_the_first_frames(self):
        """In one padded batch, against each clip scored alone, frame by frame, from the logits. Asking changes no step."""
        rows = [json.loads(x) for x in self.dev_set.read_text().splitlines()]
        with mock.patch.object(M, "Qwen3TTSTokenizer", tl.StubTokenizer):
            model, processor = R.loaded(self.start, "cpu")
        model = model.float()                                               # bf16: padding moves the last bits
        data = R.RowDataset(rows, processor, model.config, languages=R.plan_for(self.plan, self.start))
        batch, each = data.collate_fn([data[i] for i in range(len(rows))]), []
        with torch.no_grad():
            lg.attach_rows(model.talker.model.codec_embedding, [2087])
            for i, r in enumerate(rows):
                one = data.collate_fn([data[i]])
                x = R.embeddings(model, one, VOICES["voice_a"])[:, :-1]
                logp = model.talker(inputs_embeds=x, attention_mask=one["attention_mask"][:, :-1]).logits[0].log_softmax(-1)
                at, codes = (one["codec_0_labels"][0, 1:] != -100).nonzero().flatten(), [f[0] for f in r["audio_codes"]]
                self.assertEqual(one["codec_0_labels"][0, at + 1].tolist()[:-1], codes)
                each.append([-float(logp[k, c]) for k, c in zip(at.tolist(), codes)])
            mean = lambda n: float(np.mean([v for c in each for v in c[:n]]))
            for n in (1, 2, 3):
                got = R.losses(model, batch, VOICES["voice_a"], False, n)
                self.assertEqual(got["opening_n"], n * len(rows))
                self.assertAlmostEqual(float(got["opening"]) / got["opening_n"], mean(n), places=4)
            self.assertNotIn("opening", R.losses(model, batch, VOICES["voice_a"], False))
        self.assertGreater(min(abs(mean(1) - mean(2)), abs(mean(2) - mean(3))), 1e-3, "the check could not tell them apart")
        asked, plain = self.dir / "opening2", self.dir / "opening0"
        self.go(asked, steps=2, warmup=1, opening_frames=2)
        self.go(plain, steps=2, warmup=1)
        self.assertEqual(["opening" in self.log(r, "dev")[0] for r in (asked, plain)], [True, False])
        row = lambda r: R.read_step(R.step_dir(r, 2), R.read_json(r / R.RUN_JSON)["fingerprint"])["rows"]
        self.assertTrue(torch.equal(row(plain), row(asked)))

    def test_the_logged_opening_loss(self):
        """Over all held-out clips, in batches of different sizes: the sum of every frame asked for by their number. One clip is
        shorter than the frames asked for, so its count is its own."""
        rows = [json.loads(x) for x in self.dev_set.read_text().splitlines()] + data_rows(1, 200)
        rows[-1]["audio_codes"] = rows[-1]["audio_codes"][:2]
        dev, real, got = tl.write_jsonl(self.dir / "dev5.jsonl", rows), R.losses, []

        def seen(model, batch, speaker, sub, opening=0):
            out = real(model, batch, speaker, sub, opening)
            if opening:
                got.append((float(out["opening"]), out["opening_n"], out["talker_n"]))
            return out
        with mock.patch.object(R, "losses", seen):
            self.go(self.dir / "logged", steps=1, warmup=1, opening_frames=4, dev_jsonl=dev)
        first = got[:3]                                                     # step 0: clips 1 and 2, 3 and 4, and 5
        self.assertEqual([n for _, n, _ in first], [8, 8, 3])               # two frames and the end of the clip
        said = self.log(self.dir / "logged", "dev")[0]["opening"]
        want = sum(v for v, *_ in first) / 19
        self.assertAlmostEqual(said, want, places=5)
        for wrong in (first[-1][0] / first[-1][1], sum(v for v, *_ in first) / len(rows), sum(v for v, *_ in first) / sum(n for *_, n in first)):
            self.assertGreater(abs(wrong - want), 1e-2, "the check could not tell them apart")

    def test_a_run_from_before_the_opening_options_resumes(self):
        """Its settings are what a run is known by, so the options are not among them when they are off."""
        self.assertEqual(set(R.read_json(self.run_a / R.RUN_JSON)["settings"]), {
            "format", "plan", "trained_rows", "codec_language_id", "start_sha256", "copy_from_sha256", "speaker", "speaker_row",
            "train_sha256", "dev_sha256", "steps", "batch_size", "accumulate", "lr", "warmup", "seed", "max_row_norm",
            "sub_talker_weight", "checkpoint_every"})
        self.refused("Different: opening_frames", self.go, self.run_a, opening_frames=2)
        asked = {"steps": 2, "warmup": 1, "opening_frames": 2}
        self.go(self.dir / "limit", max_opening_loss=1e6, **asked)
        self.refused("Different: max_opening_loss", self.go, self.dir / "limit", max_opening_loss=2e6, **asked)

    def test_a_starting_vector_from_another_checkpoint(self):
        other = self.dir / "other"
        shutil.copytree(self.base, other)
        sd = load_file(other / "model.safetensors")
        sd[TABLE][2055] = sd[TABLE][2050]
        save_file(sd, other / "model.safetensors", metadata={"format": "pt"})
        self.go(self.dir / "from", copy_from=other, steps=1, warmup=1)
        self.ship(self.dir / "from", 0, self.dir / "from0")
        t = load_file(self.dir / "from0" / "model.safetensors")[TABLE]
        self.assertTrue(torch.equal(t[2087], sd[TABLE][2050]))


class Draw(Work):
    def test_every_row_once_an_epoch(self):
        seen = [i for s in range(11) for i in R.picks(5, 11, 4, s)]
        self.assertEqual([sorted(seen[k:k + 11]) for k in (0, 11, 22, 33)], [list(range(11))] * 4)
        self.assertNotEqual(seen[:11], seen[11:22])
        self.assertNotEqual(R.picks(5, 11, 4, 0), R.picks(6, 11, 4, 0))

    def test_a_killed_run_ends_as_the_whole_one(self):
        out, real = self.dir / "killed", R.save_step

        def dying(run, step, *a):
            real(run, step, *a)
            if step == 4:
                raise tl.Killed

        with mock.patch.object(R, "save_step", dying), self.assertRaises(tl.Killed):
            self.go(out)
        with open(out / R.LOG, "a") as fh:                          # what a kill in the middle of step 6 leaves
            fh.write('{"kind": "step", "step": 5, "talker": 0}\n{"kind": "st')
        self.assertIn("RESUMED at step 4", self.go(out))
        for n in (0, 2, 4, 6, 8):
            self.assertEqual((R.step_dir(out, n) / R.STATE_FILE).read_bytes(),
                             (R.step_dir(self.run_a, n) / R.STATE_FILE).read_bytes(), n)
        self.assertEqual((out / R.LOG).read_text(), (self.run_a / R.LOG).read_text())
        self.assertIn("is finished", self.go(out))
        # PLANT: the optimizer's state left out of the resume is another run.
        lost = self.dir / "lost"
        shutil.copytree(out, lost)
        for p in [lost / R.DONE]:
            p.unlink()
        for n in (6, 8):
            shutil.rmtree(R.step_dir(lost, n))
        read = R.read_step

        def forgets(*a):
            s = read(*a)
            return s | {"exp_avg": s["exp_avg"] * 0, "exp_avg_sq": s["exp_avg_sq"] * 0}

        with mock.patch.object(R, "read_step", forgets):
            self.go(lost)
        self.assertNotEqual((R.step_dir(lost, 8) / R.STATE_FILE).read_bytes(),
                            (R.step_dir(self.run_a, 8) / R.STATE_FILE).read_bytes())

    def test_another_seed_is_another_run(self):
        self.go(self.dir / "seed2", seed=2)
        self.assertNotEqual((R.step_dir(self.dir / "seed2", 8) / R.STATE_FILE).read_bytes(),
                            (R.step_dir(self.run_a, 8) / R.STATE_FILE).read_bytes())
        self.refused("Different: seed", self.go, self.run_a, seed=2)

    def test_a_damaged_or_foreign_checkpoint_is_refused(self):
        out = self.dir / "damaged"
        shutil.copytree(self.run_a, out)
        (out / R.DONE).unlink()
        f = R.step_dir(out, 8) / R.STATE_FILE
        b = bytearray(f.read_bytes())
        b[-1] ^= 1
        f.write_bytes(b)
        self.refused("damaged", self.go, out)
        s = R.read_json(R.step_dir(out, 8) / R.STATE_JSON) | {"fingerprint": "x"}
        R.write_json(R.step_dir(out, 8) / R.STATE_JSON, s)
        self.refused("another run", self.ship, out, 8, self.dir / "never")


class Refusals(Work):
    def planned(self, plan) -> Path:
        p = self.dir / "bad-plan.json"
        p.write_text(json.dumps(plan))
        return p

    def test_plans(self):
        out = self.dir / "refused"
        for words, plan in (
                ("name new rows only", {**PLAN, "train": ["chinese"]}),
                ("name new rows only", {**PLAN, "train": ["cmn", "chinese"]}),
                ("name new rows only", {**PLAN, "train": []}),
                ("one starting vector", {**PLAN, "copy": {"cmn": "chinese", "2090": "english"}}),
                ("copies nothing", {**PLAN, "copy": {}}),
                ("in use", {**PLAN, "names": {"cmn": 2087}}),
                ("which nothing trains", {**PLAN, "names": {**PLAN["names"], "wuu": 2090}}),
                ("unknown key", {**PLAN, "lr": 3})):
            with self.subTest(words=words, plan=plan):
                if words == "in use":           # an unnamed row that holds something
                    sd = load_file(self.start / "model.safetensors")
                    sd[TABLE][2087] = sd[TABLE][2050]
                    used = self.dir / "used"
                    shutil.copytree(self.start, used)
                    save_file(sd, used / "model.safetensors", metadata={"format": "pt"})
                    self.refused(words, self.go, out, start=used)
                else:
                    self.refused(words, self.go, out, language_plan=self.planned(plan))
        self.refused("already carries", self.go, out, start=self.made)

    def test_data(self):
        out, f = self.dir / "refused", self.dir / "bad.jsonl"
        rows = data_rows(4, 0)
        for words, bad in (("not in a trained language", rows + data_rows(1, 9, "english")),
                           ("not in a trained language", rows + [{k: v for k, v in rows[0].items() if k != "language"}]),
                           ("unknown language", rows + data_rows(1, 9, "klingon")),
                           ("no text or no audio codes", rows + [dict(rows[0], audio_codes=[])]),
                           ("no rows", [])):
            with self.subTest(words=words):
                self.refused(words, self.go, out, train_jsonl=tl.write_jsonl(f, bad))
        spaced = [{**rows[0], "text": rows[0]["text"].upper() + " !"}]
        self.refused("also trained on", self.go, out, dev_jsonl=tl.write_jsonl(self.dir / "dup.jsonl", spaced))

    def test_the_rest(self):
        out = self.dir / "refused"
        self.refused("not a baked voice", self.go, out, speaker="nobody")
        self.refused("--warmup is between", self.go, out, warmup=9)
        self.refused("--lr is over 0", self.go, out, lr=0)
        out.mkdir(exist_ok=True)
        (out / "note.txt").write_text("someone's file")
        self.refused("is not empty", self.go, out)
        with mock.patch.dict(os.environ, {"QWEN_ALLOW_CPU_TRAIN": "0"}):
            self.refused("no GPU", self.go, self.dir / "cpu")

    def test_clips_that_begin_elsewhere(self):
        """The limit is on the opening alone, the refused run trains no step, and asking without the parts is refused."""
        self.go(self.dir / "seen", steps=1, warmup=1, opening_frames=2)
        dev = self.log(self.dir / "seen", "dev")[0]
        cut = self.dir / "cut"
        self.refused("Were their first frames cut off?", self.go, cut, opening_frames=2, max_opening_loss=dev["opening"] - 0.05)
        self.assertEqual((self.log(cut), R.steps_saved(cut)), ([], []))
        # Mended clips are other clips: the refused folder is not theirs, and the message has said what to do with it.
        words = f"give a new --out or delete {cut}"
        self.refused(words, self.go, cut, opening_frames=2, max_opening_loss=dev["opening"] - 0.05)
        self.refused("holds another run. Different: dev_sha256", self.go, cut, opening_frames=2, max_opening_loss=dev["opening"] - 0.05,
                     dev_jsonl=tl.write_jsonl(self.dir / "mended.jsonl", data_rows(4, 300)))
        self.refused("Were their first frames cut off?", self.go, self.dir / "sub-cut", opening_frames=2, max_opening_loss=dev["opening"] - 0.05, sub_talker_weight=0.3)
        self.go(self.dir / "whole", steps=1, warmup=1, opening_frames=2, max_opening_loss=dev["opening"] + 0.05)
        self.assertEqual(len(self.log(self.dir / "whole")), 1)
        real = R.losses
        with mock.patch.object(R, "losses", lambda *a: {**real(*a), "opening": float("nan")}):
            self.refused("Were their first frames cut off?", self.go, self.dir / "nan", opening_frames=2, max_opening_loss=1e9)
        for extra in ({"max_opening_loss": 3.0}, {"opening_frames": -1}, {"opening_frames": 2, "max_opening_loss": -1.0}):
            self.refused("--max_opening_loss needs --opening_frames", self.go, self.dir / "asked", **extra)
        argv = ["train", "--start", self.start, "--language_plan", self.plan, "--speaker", "voice_a", "--train_jsonl", self.train_set,
                "--out", self.dir / "asked", "--steps", 1, "--warmup", 1, "--seed", 1, "--opening_frames", 2, "--max_opening_loss", 3]
        self.refused("--dev_jsonl", self.call, *argv)

    def test_a_gradient_that_reaches_something_else_stops_the_run(self):
        real = R.loaded

        def open_weight(*a):
            model, processor = real(*a)
            model.talker.model.norm.weight.requires_grad_(True)
            return model, processor

        with mock.patch.object(R, "loaded", open_weight):
            self.refused("something other than the language row", self.go, self.dir / "leak")

    def test_a_frozen_weight_that_moves_stops_the_run(self):
        real = R.bound

        def moves(param, longest):
            with torch.no_grad():
                self.model.talker.model.norm.weight[0] += 0.5
            return real(param, longest)

        load = R.loaded

        def keep(*a):
            self.model, processor = load(*a)
            return self.model, processor

        with mock.patch.object(R, "bound", moves), mock.patch.object(R, "loaded", keep):
            self.refused("a frozen weight changed", self.go, self.dir / "moved")
        self.assertFalse((self.dir / "moved" / R.DONE).exists())


class Export(Work):
    def test_what_is_in_it(self):
        cfg, was = (json.loads((d / "config.json").read_text()) for d in (self.made, self.start))
        self.assertEqual(cfg["talker_config"]["codec_language_id"], {**tl.BASE_LANGUAGES, **PLAN["names"]})
        cfg["talker_config"]["codec_language_id"] = was["talker_config"]["codec_language_id"]
        self.assertEqual(cfg, was)
        rows = load_file(self.made / lg.ROWS_FILE)
        table = load_file(self.made / "model.safetensors")[TABLE]
        self.assertEqual(list(rows), [f"{TABLE}.2087"])
        self.assertTrue(torch.equal(rows[f"{TABLE}.2087"], table[2087]))
        self.assertTrue((self.made / "speech_tokenizer").is_symlink())
        self.assertEqual(self.exported["names"], PLAN["names"])
        self.assertFalse(list(self.dir.glob("*.partial")))

    def faults(self, change) -> list:
        """The export's own check, on a copy of a good export with one thing changed."""
        bad = Path(tempfile.mkdtemp(dir=self.dir)) / "bad"
        shutil.copytree(self.made, bad, symlinks=True)
        change(bad)
        langs = lg.Languages(PLAN, json.loads((self.start / "config.json").read_text()))
        return R.export_faults(self.start, bad, langs, load_file(self.made / "model.safetensors")[TABLE][2087][None])

    def weights_changed(self, edit):
        def change(bad):
            sd = load_file(bad / "model.safetensors")
            edit(sd)
            save_file(sd, bad / "model.safetensors", metadata={"format": "pt"})
        return change

    def test_the_check_sees_every_other_change(self):
        self.assertEqual(self.faults(lambda bad: None), [])
        other = next(k for k in load_file(self.start / "model.safetensors") if k.endswith("q_proj.weight"))

        def bump(key, row):
            def edit(sd):
                t = sd[key] = sd[key].clone()
                t[row, 0] = t[row, 0] * 1.01 + 0.01
            return edit

        def config(edit):
            def change(bad):
                c = json.loads((bad / "config.json").read_text())
                edit(c)
                (bad / "config.json").write_text(json.dumps(c))
            return change

        def relink(bad):
            (bad / "speech_tokenizer").unlink()
            shutil.copytree(self.base / "speech_tokenizer", bad / "speech_tokenizer")

        for words, change in (
                ("outside the trained rows", self.weights_changed(bump(TABLE, 2055))),
                ("outside the trained rows", self.weights_changed(bump(TABLE, 2086))),
                ("outside the trained rows", self.weights_changed(bump(TABLE, 3000))),
                ("outside the trained rows", self.weights_changed(bump(other, 0))),
                ("outside the trained rows", self.weights_changed(lambda sd: sd.pop(other))),
                ("is not the trained vector", self.weights_changed(bump(TABLE, 2087))),
                ("does not carry the new names", config(lambda c: c["talker_config"]["codec_language_id"].pop("cmn"))),
                ("more than the new names", config(lambda c: c["talker_config"]["codec_language_id"].update(chinese=2087))),
                ("more than the new names", config(lambda c: c["talker_config"]["spk_id"].update(x=3002))),
                ("files differ", lambda bad: (bad / "vocab.json").unlink()),
                ("files differ", lambda bad: (bad / "extra.txt").write_text("x")),
                ("merges.txt differs", lambda bad: (bad / "merges.txt").write_text("#version: 0.3\n")),
                ("not the starting model's folder", relink)):
            with self.subTest(words=words):
                self.assertIn(words, "\n".join(self.faults(change)))

    def test_a_bad_export_is_removed(self):
        real = lg.Languages.write_config
        with mock.patch.object(lg.Languages, "write_config", lambda s, c: real(s, c) | {"tts_model_size": "0b6"}):
            self.refused("more than the new names", self.ship, self.run_a, 8, self.dir / "bad-export")
        self.assertFalse((self.dir / "bad-export").exists())
        self.assertFalse(list(self.dir.glob("*.partial")))

    def test_refusals(self):
        self.refused("already there", self.ship, self.run_a, 8, self.made)
        self.refused("has no step 7", self.ship, self.run_a, 7, self.dir / "x")
        self.refused("is not the model this run started from", self.ship, self.run_a, 8, self.dir / "x", start=self.base)


@unittest.skipUnless(tl.CONVERTER.is_file(), f"no converter at {tl.CONVERTER}")
class Gguf(Work):
    def read(self, checkpoint: Path, kind: str) -> tuple[dict, dict]:
        import gguf
        out = self.dir / f"{checkpoint.name}-{kind}.gguf"
        subprocess.run([sys.executable, str(tl.CONVERTER), "-i", str(checkpoint), "-o", str(out), "-t", kind], check=True,
                       capture_output=True)
        g = gguf.GGUFReader(out)
        text = lambda k: [str(bytes(g.fields[k].parts[i]), "utf-8") for i in g.fields[k].data]
        ids = [int(g.fields["qwen3-tts.codec.language_ids"].parts[i][0]) for i in g.fields["qwen3-tts.codec.language_ids"].data]
        return dict(zip(text("qwen3-tts.codec.language_names"), ids)), {t.name: t for t in g.tensors}

    def test_every_other_byte_is_the_same_quantised_or_not(self):
        for kind in ("f16", "q8_0"):
            with self.subTest(kind=kind):
                names, new = self.read(self.made, kind)
                old_names, old = self.read(self.start, kind)
                self.assertEqual(names, {**old_names, **PLAN["names"]})
                self.assertEqual(new.keys(), old.keys())
                changed = [k for k in new if new[k].tensor_type != old[k].tensor_type
                           or np.asarray(new[k].data).tobytes() != np.asarray(old[k].data).tobytes()]
                self.assertEqual(len(changed), 1, changed)
                a, b = (np.asarray(t[changed[0]].data).reshape(3072, -1) for t in (new, old))
                self.assertEqual(sorted({i for i in range(3072) if a[i].tobytes() != b[i].tobytes()}), [2087])


def adapter_module():
    if not Path(APPLY).is_file() or "LANGUAGE_FILES" not in Path(APPLY).read_text(encoding="utf-8"):
        return None
    spec = importlib.util.spec_from_file_location("apply_adapter_under_test", APPLY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(adapter_module(), "no scripts/apply_adapter.py that reads language_rows.safetensors")
class ReleaseBuild(Work):
    def test_the_package_builder_takes_the_row(self):
        """The file the export writes, put in a package: the builder finds the row, its names, and nothing to refuse."""
        A = adapter_module()
        pkg = self.dir / "package"
        pkg.mkdir()
        shutil.copy(self.made / lg.ROWS_FILE, pkg)
        cfg = json.loads((self.base / "config.json").read_text())
        got = A.Languages(copy.deepcopy(cfg), pkg, {}, {})
        self.assertEqual((got.faults, got.added, list(got.rows)), ([], PLAN["names"], [2087]))
        self.assertTrue(torch.equal(got.rows[2087], load_file(self.made / "model.safetensors")[TABLE][2087]))
        # PLANT: the names without the row.
        (pkg / lg.ROWS_FILE).unlink()
        got = A.Languages(cfg, pkg, {A.LANGUAGE_IDS: PLAN["names"]}, {})
        self.assertIn("does not carry row 2087", "\n".join(got.faults))


if __name__ == "__main__":
    unittest.main(verbosity=1)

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
import random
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
        cls.lengths = load_file(cls.start / "model.safetensors")[TABLE][sorted(tl.BASE_LANGUAGES.values())].float().norm(dim=1)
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
        """`changed`: options of the command; None leaves one out."""
        args = {"start": cls.start, "language_plan": cls.plan, "speaker": "voice_a", "train_jsonl": cls.train_set,
                "dev_jsonl": cls.dev_set, "out": out, "steps": 8, "batch_size": 2, "accumulate": 2, "lr": 0.02,
                "warmup": 2, "checkpoint_every": 2, "seed": 1, **changed}
        return cls.call("train", *[x for k, v in args.items() if v is not None for x in (f"--{k}", v)], *extra)

    @classmethod
    def ship(cls, run, step, out, start=None) -> str:
        return cls.call("export", "--start", start or cls.start, "--run", run, "--step", step, "--out", out)

    def refused(self, words: str, fn, *a, **k):
        with self.assertRaises(SystemExit) as got:
            fn(*a, **k)
        self.assertIn(words, str(got.exception))

    def log(self, run, kind="step") -> list:
        return [e for e in map(json.loads, (run / R.LOG).read_text().splitlines()) if e["kind"] == kind]

    def step(self, run, n) -> dict:
        return R.read_step(R.step_dir(run, n), R.read_json(run / R.RUN_JSON)["fingerprint"])

    def same_steps(self, a, b, steps):
        for n in steps:
            for f in (R.STATE_FILE, R.STATE_JSON):
                self.assertEqual((R.step_dir(a, n) / f).read_bytes(), (R.step_dir(b, n) / f).read_bytes(), (n, f))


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

    def test_the_whole_input_is_the_main_trainers(self):
        """What the talker reads, audio frames and all their codebooks included, against the main trainer's train() on the same
        rows. Only the voice slot may differ: it holds the clip's own voice there and a baked one here."""
        rows = tl.make_rows(self.dir, ["cmn"] * 3)
        with contextlib.redirect_stdout(io.StringIO()):
            _, seen = tl.trainer(self.dir / "main", self.base, tl.write_jsonl(self.dir / "main.jsonl", rows),
                                 "--gradient_accumulation_steps", len(rows), plan=PLAN)
        self.assertEqual(len(seen), len(rows))
        with mock.patch.object(M, "Qwen3TTSTokenizer", tl.StubTokenizer):
            model, processor = R.loaded(self.base, "cpu")
        table = model.talker.model.codec_embedding
        with torch.no_grad():
            lg.attach_rows(table, [2087]).copy_(table.weight[2055][None].float())
        data = R.RowDataset(rows, processor, model.config, languages=R.plan_for(self.plan, self.base))

        def differ(rows_read) -> list:
            """Per row, the positions where it is unlike the main trainer's input that is nearest to it."""
            batch = data.collate_fn(rows_read)
            ours, long = R.embeddings(model, batch, VOICES["voice_a"]), batch["attention_mask"].sum(1).tolist()
            return [min(((x[0] != o[:n - 1]).any(1).nonzero().flatten().tolist() for x in seen if x.size(1) == n - 1), key=len)
                    for o, n in zip(ours, long)]

        clips = [data[i] for i in range(3)]
        self.assertEqual(differ(clips), [[7]] * 3)
        clips[1] = {**clips[1], "audio_codes": clips[1]["audio_codes"].clone()}
        clips[1]["audio_codes"][2, 15] += 1
        got = differ(clips)
        self.assertEqual((got[0], got[2], len(got[1])), ([7], [7], 2), "PLANT: one code of the last codebook")

    def test_the_voice_that_is_asked_for(self):
        """train() hands the talker the row of --speaker's voice, for both voices."""
        real, trained = R.embeddings, []
        for voice, row in VOICES.items():
            read = set()

            def seen(model, batch, speaker):
                read.add(speaker)
                return real(model, batch, speaker)
            with mock.patch.object(R, "embeddings", seen):
                self.go(self.dir / voice, steps=1, warmup=1, speaker=voice)
            self.assertEqual(read, {row})
            trained.append(self.step(self.dir / voice, 1)["rows"])
        self.assertFalse(torch.equal(*trained))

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
        """A huge learning rate: held to the longest named row, and no shorter; without the bound it runs away."""
        longest = float(self.lengths.max())
        self.assertGreater(longest, float(self.lengths.min()) + 0.05, "the check could not tell the two apart")
        self.go(self.dir / "held", lr=1.0)
        self.go(self.dir / "free", lr=1.0, max_row_norm="inf")
        self.go(self.dir / "short", lr=1.0, max_row_norm=0.5)
        held, free, short = (self.log(self.dir / d) for d in ("held", "free", "short"))
        self.assertLessEqual(max(e["norm"] for e in held), longest * 1.0001)
        self.assertAlmostEqual(held[-1]["norm"], longest, places=4)
        self.assertAlmostEqual(R.read_json(self.dir / "held" / R.DONE)["longest_row"], longest, places=5)
        self.assertAlmostEqual(short[-1]["norm"], 0.5, places=4)
        self.assertTrue(any(e["bounded"] for e in held))
        self.assertGreater(free[-1]["norm"], 2 * longest)
        self.assertFalse(any(e["bounded"] for e in free))
        # Runs from before inf was a choice said 0 for it, and their folders go on.
        self.assertEqual(R.read_json(self.dir / "free" / R.RUN_JSON)["settings"]["max_row_norm"], 0.0)

    def test_the_learning_rate_of_every_step(self):
        want = [0.01, 0.02, 0.02, 0.02 * 5 / 6, 0.02 * 4 / 6, 0.02 * 3 / 6, 0.02 * 2 / 6, 0.02 / 6]     # and then 0
        np.testing.assert_allclose([e["lr"] for e in self.log(self.run_a)], want)

    def first_gradient(self, name, **asked) -> tuple:
        """(what step 1 gave the optimizer, its length before it was clipped). After one step exp_avg is a tenth of it."""
        self.go(self.dir / name, steps=1, warmup=1, **asked)
        return self.step(self.dir / name, 1)["exp_avg"] / 0.1, self.log(self.dir / name)[0]["grad"]

    def test_the_gradient_is_clipped_and_the_code_predictor_weighed(self):
        """Weights this large because the code predictor hardly reaches the row in a random model."""
        (none, a), (some, b), (twice, c) = (self.first_gradient(f"w{w}", sub_talker_weight=w) for w in (0, 100, 200))
        self.assertLess(max(a, b, c), 1, "this part needs gradients that are not clipped")
        for got, long in ((none, a), (some, b), (twice, c)):
            self.assertAlmostEqual(float(got.norm()), long, places=5)
        added = float((twice - none).norm())
        self.assertGreater(added, 1e-2)
        self.assertLess(float((2 * (some - none) - (twice - none)).norm()), 0.05 * added)
        big, long = self.first_gradient("w100000", sub_talker_weight=1e5)
        self.assertGreater(long, 2)
        self.assertAlmostEqual(float(big.norm()), 1, places=4)

    def test_a_loss_or_a_gradient_that_is_not_a_number_stops_the_run(self):
        real = R.losses

        def loss(*a):
            got = real(*a)
            return {**got, "talker": got["talker"] * float("nan")} if torch.is_grad_enabled() else got

        def loss_alone(*a):                                         # its gradient is as it should be
            got = real(*a)
            return {**got, "talker": got["talker"] + float("nan")} if torch.is_grad_enabled() else got

        def gradient(*a):
            got = real(*a)
            if torch.is_grad_enabled():
                got["talker"].register_hook(lambda g: g * float("nan"))
            return got

        for fault in (loss, loss_alone, gradient):
            out = self.dir / f"nan-{fault.__name__}"
            with self.subTest(fault.__name__), mock.patch.object(R, "losses", fault):
                self.refused("is not a number. Train with a lower --lr", self.go, out)
                self.assertEqual((self.log(out), R.steps_saved(out)), ([], [0]))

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

    def test_the_opening_is_always_measured(self):
        """Without the options too, on the held-out clips and on training clips, and no step or random number changes for it."""
        self.go(self.dir / "asked2", steps=1, warmup=1, opening_frames=2)
        (said,), asked = self.log(self.run_a, "opening"), self.log(self.dir / "asked2", "dev")[0]
        self.assertEqual({k: said[k] for k in ("step", "frames", "train_clips")}, {"step": 0, "frames": 2, "train_clips": 11})
        self.assertEqual(said["dev"], asked["opening"])
        self.assertIn("WARNING: the first 2 frames of the clips cost the starting row", self.said)      # a random model
        langs = R.plan_for(self.plan, self.start)
        with mock.patch.object(M, "Qwen3TTSTokenizer", tl.StubTokenizer):
            model, processor = R.loaded(self.start, "cpu")
        lg.attach_rows(model.talker.model.codec_embedding, [2087])
        with torch.no_grad():
            model.talker.model.codec_embedding.language_rows.copy_(R.starting_table(langs, self.start)[[2087]].float())
            data = R.RowDataset([json.loads(x) for x in self.train_set.read_text().splitlines()], processor, model.config, languages=langs)
            got = R.losses(model, data.collate_fn([data[i] for i in range(11)]), VOICES["voice_a"], False, 2)
        self.assertAlmostEqual(said["train"], float(got["opening"]) / 22, delta=0.02)       # bf16: padding moves the last bits

        drawn, real, save = [], R.losses, R.save_step
        state = lambda: (torch.get_rng_state().numpy().tobytes(), random.getstate(), np.random.get_state()[1].tobytes())

        def before(*a):
            drawn.append(state())
            return real(*a)

        def after(run, step, *a):
            drawn.append(state())
            return save(run, step, *a)
        with mock.patch.object(R, "losses", before), mock.patch.object(R, "save_step", after):
            self.go(self.dir / "drawn")
        self.assertEqual(len(set(drawn)), 1)
        with mock.patch.object(R, "OPENING_SAMPLE", 1):
            self.go(self.dir / "one")
        self.assertEqual(self.log(self.dir / "one", "opening")[0]["train_clips"], 1)
        for d in ("drawn", "one"):
            self.same_steps(self.dir / d, self.run_a, (0, 2, 4, 6, 8))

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

    def test_a_stop_at_step_0_without_held_out_clips(self):
        whole, real = self.dir / "no-dev", R.save_step
        self.go(whole, dev_jsonl=None)
        self.assertEqual((self.log(whole, "dev"), self.log(whole, "opening")[0].keys() & {"dev", "train"}), ([], {"train"}))

        def dying(*a):
            real(*a)
            raise tl.Killed

        for name in ("with its log", "without a log"):              # as this file leaves it, and as it was left before
            out = self.dir / name
            with self.subTest(name):
                with mock.patch.object(R, "save_step", dying), self.assertRaises(tl.Killed):
                    self.go(out, dev_jsonl=None)
                self.assertEqual(R.steps_saved(out), [0])
                if name == "without a log":
                    (out / R.LOG).unlink()
                self.assertIn("RESUMED at step 0", self.go(out, dev_jsonl=None))
                self.same_steps(out, whole, (0, 2, 4, 6, 8))
                self.assertEqual(self.log(out), self.log(whole))

    def test_a_stop_before_run_json_is_there(self):
        out, real = self.dir / "early", os.replace

        def dying(src, dst):
            if Path(dst).name == R.RUN_JSON:
                raise tl.Killed
            real(src, dst)

        with mock.patch.object(os, "replace", dying), self.assertRaises(tl.Killed):
            self.go(out)
        self.assertEqual([p.name for p in out.iterdir()], [R.RUN_JSON + ".tmp"])
        os.symlink(out, out / R.LINK_CHECK)                          # what a stop in the link check leaves
        self.go(out)
        self.same_steps(out, self.run_a, (0, 2, 4, 6, 8))
        self.assertFalse(os.path.lexists(out / R.LINK_CHECK))

    def two(self) -> dict:
        """What a run in two new languages asks for. Clip 11 of 12 is the only one in the second."""
        plan = self.dir / "two.json"
        plan.write_text(json.dumps({"names": {"cmn": 2087, "wuu": 2090}, "copy": {"cmn": "chinese", "wuu": "chinese"},
                                    "train": ["cmn", "wuu"]}))
        clips = data_rows(11, 0) + data_rows(1, 50, "wuu")
        return {"language_plan": plan, "train_jsonl": tl.write_jsonl(self.dir / "two.jsonl", clips), "dev_jsonl": None}

    def test_two_languages_at_once(self):
        """Most steps hold one language only: the first step, and the step after a stop. Both rows end trained."""
        drawn = lambda seed: [11 in R.picks(seed, 12, 2, s) for s in range(8)]
        seed = next(s for s in range(1, 99) if not any(drawn(s)[n] for n in (0, 1, 6)))      # none in steps 1, 2 and 7
        asked, held = self.two() | {"accumulate": 1, "seed": seed}, drawn(seed)
        whole, out = self.dir / "two", self.dir / "two-stopped"
        self.go(whole, **asked)
        shutil.copytree(whole, out)
        (out / R.DONE).unlink()
        shutil.rmtree(R.step_dir(out, 8))
        self.assertIn("RESUMED at step 6", self.go(out, **asked))
        self.same_steps(out, whole, (0, 2, 4, 6, 8))
        moved = (self.step(whole, 8)["rows"] != self.step(whole, 0)["rows"]).any(dim=1)
        self.assertEqual(moved.tolist(), [True, True])
        idle = [n for n in (2, 4, 6, 8) if not any(held[:n])]        # no clip of the second language was drawn yet
        self.assertEqual((idle[:1], 8 in idle), ([2], False), "clip 11 comes once in the first six steps, after step 2")
        for n in idle:
            self.refused(f'no step up to {n} trained on a clip in "wuu"', self.ship, whole, n, self.dir / "idle")
        self.assertFalse((self.dir / "idle").exists())
        for n in (0, 8):                                             # step 0 is the copy, and says so
            self.assertEqual(json.loads(self.ship(whole, n, self.dir / f"two-{n}").splitlines()[-1])["rows"], [2087, 2090])

    def test_the_first_step_of_two_languages(self):
        """The gradient is held to the languages of all the step's clips: the real code passes each kind of step, and a clip that
        goes to another row is refused, at the first step and at the first after a stop."""
        real, runs = R.RowDataset.__getitem__, iter(range(99))

        def go(wrong=None, out=None, **changed):
            """`wrong`: {clip: the row it goes to}."""
            item = lambda data, i: real(data, i) | ({"language_id": wrong[i]} if wrong and i in wrong else {})
            with mock.patch.object(R.RowDataset, "__getitem__", item):
                return self.go(out or self.dir / f"first{next(runs)}", **{**self.two(), "steps": 1, "warmup": 1, **changed})

        def seed(size, fits) -> int:
            return next(s for s in range(1, 999) if fits(R.picks(s, 12, size, 0)))

        late = seed(4, lambda ix: 11 in ix[2:])                      # the second language in the second half of a split batch
        early = seed(4, lambda ix: 11 in ix[:2])
        alone = seed(1, lambda ix: ix == [11])
        without = seed(2, lambda ix: 11 not in ix)
        one = {"batch_size": 1, "accumulate": 1}
        for asked in ({"seed": late}, {"seed": early}, {"seed": alone, **one}, {"seed": without, "accumulate": 1}):
            with self.subTest(asked=asked):
                self.assertIn("DONE", go(**asked))
        self.refused("[2087, 2090], and nothing else; it reached [2087].", go, {11: 2087}, seed=late)
        self.refused("[2090], and nothing else; it reached [2087].", go, {11: 2087}, seed=alone, **one)
        first = R.picks(without, 12, 2, 0)[0]
        self.refused("[2087], and nothing else; it reached [2087, 2090].", go, {first: 2090}, seed=without, accumulate=1)
        whole = self.dir / "first-whole"                             # and after a stop
        go(out=whole, steps=3, seed=late, checkpoint_every=1)
        (whole / R.DONE).unlink()
        for n in (2, 3):
            shutil.rmtree(R.step_dir(whole, n))
        self.refused("step 2: the gradient must reach", go, dict.fromkeys(range(12), 2055), out=whole, steps=3, seed=late,
                     checkpoint_every=1)

    def test_a_language_without_a_clip_is_refused(self):
        both = tl.write_jsonl(self.dir / "both.jsonl", data_rows(1, 80) + data_rows(1, 90, "wuu"))      # held out: no help
        begun = self.dir / "begun"                                   # nor is a folder that is already there
        begun.mkdir()
        for clips, name in ((data_rows(4, 0), "wuu"), (data_rows(4, 0, "wuu"), "cmn")):
            for more in ({}, {"dev_jsonl": both}, {"copy_from": self.start}, {"out": begun}):
                with self.subTest(name, **more), mock.patch.object(R, "loaded", side_effect=AssertionError("the model loads")):
                    alone = tl.write_jsonl(self.dir / "alone.jsonl", clips)
                    self.refused(f'no clip in "{name}", which the plan trains', self.go,
                                 **{"out": self.dir / "alone", **self.two(), "train_jsonl": alone, **more})
        plan = self.dir / "aliases.json"                             # any name of a row will do
        plan.write_text(json.dumps({**PLAN, "names": {"wuu": 2090, **PLAN["names"]}, "train": ["cmn", "wuu"],
                                    "copy": {"cmn": "chinese", "wuu": "chinese"}}))
        clips = tl.write_jsonl(self.dir / "aliases.jsonl", data_rows(2, 0, "mandarin") + data_rows(2, 50, "wuu"))
        self.assertIn("DONE", self.go(self.dir / "aliases", language_plan=plan, train_jsonl=clips, steps=1, warmup=1))
        self.refused('not in a trained language, "cmn" and "wuu"', self.go, self.dir / "alone", **self.two() | {
            "train_jsonl": tl.write_jsonl(self.dir / "alone.jsonl", data_rows(4, 0, "chinese"))})
        self.assertFalse((self.dir / "alone").exists())

    def test_another_seed_is_another_run(self):
        self.go(self.dir / "seed2", seed=2)
        self.assertNotEqual((R.step_dir(self.dir / "seed2", 8) / R.STATE_FILE).read_bytes(),
                            (R.step_dir(self.run_a, 8) / R.STATE_FILE).read_bytes())
        self.refused("Different: seed", self.go, self.run_a, seed=2)

    def test_a_damaged_or_foreign_checkpoint_is_refused(self):
        """And what the refusal says to do makes it anew, the last step of a killed run or an earlier one of a finished run."""
        def flip(folder):
            b = bytearray((folder / R.STATE_FILE).read_bytes())
            b[-1] ^= 1
            (folder / R.STATE_FILE).write_bytes(b)

        def foreign(folder):
            R.write_json(folder / R.STATE_JSON, R.read_json(folder / R.STATE_JSON) | {"fingerprint": "x"})

        for name, words, damage in (("flipped", "it is damaged", flip), ("foreign", "written by another run", foreign),
                                    ("gone", "it is damaged", lambda d: (d / R.STATE_FILE).unlink()),
                                    ("cut", "is not valid JSON", lambda d: (d / R.STATE_JSON).write_text('{"step": 8')),
                                    ("list", "it is damaged", lambda d: (d / R.STATE_JSON).write_text("[]"))):
            with self.subTest(name):
                out = self.dir / name
                shutil.copytree(self.run_a, out)
                (out / R.DONE).unlink()
                damage(R.step_dir(out, 8))
                self.refused(words, self.go, out)
                self.refused(f"Delete {R.step_dir(out, 8)} and give the same train command again", self.go, out)
                shutil.rmtree(R.step_dir(out, 8))
                self.assertIn("RESUMED at step 6", self.go(out))
                damage(R.step_dir(out, 4))
                self.refused(words, self.ship, out, 4, self.dir / "never")
                self.assertIn("is finished", self.go(out))
                shutil.rmtree(R.step_dir(out, 4))
                self.assertIn("RESUMED at step 2", self.go(out))
                self.same_steps(out, self.run_a, (0, 2, 4, 6, 8))

    def test_a_folder_that_is_no_checkpoint_or_no_run(self):
        out = self.dir / "extra"
        shutil.copytree(self.run_a, out)
        for name in ("step-extra", "step-7", "step-8"):
            shutil.copytree(R.step_dir(out, 8), out / name)
        self.assertEqual(R.steps_saved(out), [0, 2, 4, 6, 8])
        self.assertIn("is finished", self.go(out))
        whole = json.loads((out / R.RUN_JSON).read_text())
        for words in ("{}", "[]", '{"settings": 1, "fingerprint": "x"}', '{"settings": {}, "fingerprint": "x"}',
                      json.dumps({"settings": whole["settings"]}),
                      *(json.dumps({**whole, "settings": {k: v for k, v in whole["settings"].items() if k != gone}})
                        for gone in ("plan", "start_sha256"))):
            with self.subTest(words):
                (out / R.RUN_JSON).write_text(words)
                self.refused(f"does not say what was trained. Delete {out} and train again", self.go, out)
                self.refused("Give the --out of a train command as --run", self.ship, out, 8, self.dir / "never")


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

    def test_input_is_checked_before_the_model_loads(self):
        """Every refusal says what to do. Loading the model instead would be an AssertionError."""
        d, out, rows = self.dir, self.dir / "checked", data_rows(4, 0)

        def text(name, words) -> Path:
            (d / name).write_text(words)
            return d / name

        def clips(change) -> Path:
            r = json.loads(json.dumps(rows))
            change(r[2])
            return tl.write_jsonl(d / f"clips{len(list(d.glob('clips*.jsonl')))}.jsonl", r)

        def model(name, change) -> Path:
            shutil.copytree(self.start, d / name)
            change(d / name)
            return d / name

        codes = lambda edit: clips(lambda r: r.update(audio_codes=edit(r["audio_codes"])))
        named = 'not in a trained language, "cmn". If a clip is in one, give that name as its "language"'
        form = 'A row is a JSON object with "text", "language" (such as "cmn") and "audio_codes"'
        turn, scope = "Then write list(zip(*audio_codes))", "is not between 0 and 2047. Make the codes again"
        whole = "Give the folder of a finished merged model"
        file = text("a-file", "x")
        for words, changed in (
                ("no-plan.json: No such file or directory. A plan looks like", {"language_plan": d / "no-plan.json"}),
                ("is not valid JSON", {"language_plan": text("broken.json", '{"names": ')}),
                ("is not a plan", {"language_plan": text("list.json", '{"names": ["cmn"]}')}),
                ("Give the folder of such a model", {"start": d / "nowhere"}),
                ("Give the folder of such a model", {"copy_from": d / "nowhere"}),
                (whole, {"start": model("no-config", lambda m: (m / "config.json").unlink())}),
                (whole, {"start": model("bad-config", lambda m: (m / "config.json").write_text("{}"))}),
                ("Build or download it again", {"start": model("cut-model", lambda m: os.truncate(m / "model.safetensors", 9999))}),
                ("Give a UTF-8 file with one JSON row a line", {"train_jsonl": d / "no-clips.jsonl"}),
                ("Give a UTF-8 file with one JSON row a line", {"dev_jsonl": d / "no-clips.jsonl"}),
                ("line 2 is not valid JSON", {"train_jsonl": text("cut.jsonl", json.dumps(rows[0]) + '\n{"text": ')}),
                ("(first: line 1) are not JSON objects", {"train_jsonl": text("numbers.jsonl", "[1]\n")}),
                (form, {"train_jsonl": clips(lambda r: r.pop("audio_codes"))}),
                ("1 of 4 rows (first: line 3) have no text", {"dev_jsonl": clips(lambda r: r.pop("text"))}),
                ('Add "language" to each row that is in one: "cmn"', {"train_jsonl": clips(lambda r: r.pop("language"))}),
                (named, {"train_jsonl": clips(lambda r: r.update(language="english"))}),
                (named, {"train_jsonl": clips(lambda r: r.update(language="chinese"))}),
                ("1 of 2 rows (first: line 3) have no text",
                 {"train_jsonl": text("blank.jsonl", json.dumps(rows[0]) + '\n\n{"language": "cmn"}\n')}),
                (turn, {"train_jsonl": codes(lambda c: list(zip(*c)))}),
                (turn, {"train_jsonl": codes(lambda c: c[:1] + [c[1][:15]] + c[2:])}),
                (turn, {"train_jsonl": codes(lambda c: [c[0] + [0]] + c[1:])}),
                (turn, {"train_jsonl": codes(lambda c: [[0.5] * 16])}),
                (turn, {"train_jsonl": codes(lambda c: c[0])}),
                (scope, {"train_jsonl": codes(lambda c: c + [[0] * 15 + [2048]])}),
                (scope, {"train_jsonl": codes(lambda c: c + [[-1] + [0] * 15])}),
                ("is a file. Give a folder", {"out": file}),
                ("Give another --out", {"out": file / "run"}),
                ("give inf for no bound", {"max_row_norm": -1}),
                ("give inf for no bound", {"max_row_norm": 0}),
                ("give inf for no bound", {"max_row_norm": "nan"}),
                ("Give one of ['voice_a', 'voice_b']", {"speaker": "nobody"}),
                ("--warmup is between", {"warmup": 9}),
                ("--lr is over 0", {"lr": 0})):
            with self.subTest(words=words, changed=changed), \
                    mock.patch.object(R, "loaded", side_effect=AssertionError("the model loads")):
                self.refused(words, self.go, changed.get("out", out), **{k: v for k, v in changed.items() if k != "out"})
        self.assertFalse(out.exists(), "a refusal leaves no folder")

    def test_a_byte_order_mark_is_read_over(self):
        """Some Windows editors put one in front of the text."""
        plan, clips = self.dir / "bom.json", self.dir / "bom.jsonl"
        for new, old in ((plan, self.plan), (clips, self.train_set)):
            new.write_bytes(b"\xef\xbb\xbf" + Path(old).read_bytes())
        self.assertEqual(R.read_json(plan), PLAN)
        langs = R.plan_for(plan, self.start)
        self.assertEqual(R.read_rows(clips, langs, 2048), R.read_rows(self.train_set, langs, 2048))

    def test_the_rest(self):
        out = self.dir / "refused"
        out.mkdir(exist_ok=True)
        (out / "note.txt").write_text("someone's file")
        self.refused("is not empty and holds no run.json. Give another --out", self.go, out)
        with mock.patch.dict(os.environ, {"QWEN_ALLOW_CPU_TRAIN": "0"}):
            self.refused("no GPU", self.go, self.dir / "cpu")

    def test_a_disk_without_links(self):
        """Said before the training, and before an export copies the model. A run that has begun goes on."""
        no_links = mock.patch.object(os, "symlink", side_effect=OSError(1, "Operation not permitted"))
        words = "Operation not permitted), and an export links to"
        with no_links, mock.patch.object(R, "loaded", side_effect=AssertionError("the model loads")):
            self.refused(words, self.go, self.dir / "linkless")
        self.assertEqual(list((self.dir / "linkless").iterdir()), [])
        with no_links, mock.patch.object(shutil, "copytree", side_effect=AssertionError("the model is copied")):
            self.refused(words, self.ship, self.run_a, 8, self.dir / "linkless-export")
        with mock.patch.object(os, "symlink", side_effect=PermissionError(13, "Permission denied")):
            self.refused("Give an --out in a folder you can write to", self.go, self.dir / "locked")
        half = self.dir / "half"
        shutil.copytree(self.run_a, half)
        shutil.rmtree(R.step_dir(half, 8))
        with no_links:
            self.assertIn("RESUMED at step 6", self.go(half))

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
        for extra in ({"max_opening_loss": 3.0}, {"opening_frames": -1}, {"opening_frames": 2, "max_opening_loss": -1.0},
                      {"opening_frames": 2, "max_opening_loss": 3.0, "dev_jsonl": None}):
            self.refused("--max_opening_loss needs --opening_frames", self.go, self.dir / "asked", **extra)

    def test_cut_clips_in_either_set(self):
        """A clip that begins with code 1999 stands for a cut one, at a loss of 22.8. Both sets are looked at, the message names
        the set, and only the limit refuses."""
        real, first = R.losses, lambda rows: [dict(r, audio_codes=[[1999] * 16] + r["audio_codes"]) for r in rows]
        sets = {"train_jsonl": data_rows(11, 0), "dev_jsonl": data_rows(4, 100)}
        cut = {k: tl.write_jsonl(self.dir / f"cut-{k}", first(v)) for k, v in sets.items()}

        def losses(model, batch, *a):
            got = real(model, batch, *a)
            if "opening" in got:
                got["opening"] = (22.8 if (batch["codec_ids"] == 1999).any() else 0.47) * got["opening_n"]
            return got

        with mock.patch.object(R, "losses", losses):
            for i, bad in enumerate(((), ("dev_jsonl",), ("train_jsonl",), ("dev_jsonl", "train_jsonl"))):
                with self.subTest(bad=bad):
                    asked = {"steps": 1, "warmup": 1, **{k: cut[k] for k in bad}}
                    said = self.go(self.dir / f"warned{i}", **asked)
                    self.assertEqual([f"22.8 a frame in --{k}" in said for k in sets], [k in bad for k in sets])
                    self.assertEqual("WARNING" in said, bool(bad))
                    self.assertEqual(len(self.log(self.dir / f"warned{i}")), 1, "a warning stops nothing")
                    asked |= {"opening_frames": 2, "max_opening_loss": 3}
                    if bad:
                        self.refused(" and ".join(f"22.8 a frame in --{k}" for k in bad), self.go, self.dir / f"limit{i}", **asked)
                        self.assertEqual(R.steps_saved(self.dir / f"limit{i}"), [])
                    else:
                        self.assertNotIn("WARNING", self.go(self.dir / f"limit{i}", **asked))
            said = self.go(self.dir / "alone", steps=1, warmup=1, train_jsonl=cut["train_jsonl"], dev_jsonl=None)
            self.assertIn("WARNING: the first 2 frames of the clips cost the starting row 22.8 a frame in --train_jsonl", said)
            # The training clips are sampled from the whole file, so its last part is looked at too.
            late = tl.write_jsonl(self.dir / "late.jsonl", data_rows(40, 400) + first(data_rows(40, 440)))
            self.assertIn("a frame in --train_jsonl", self.go(self.dir / "late", steps=1, warmup=1, train_jsonl=late))

    def test_a_gradient_that_reaches_something_else_stops_the_run(self):
        real = R.loaded

        def open_weight(*a):
            model, processor = real(*a)
            model.talker.model.norm.weight.requires_grad_(True)
            return model, processor

        with mock.patch.object(R, "loaded", open_weight):
            self.refused("something other than the language row", self.go, self.dir / "leak")

        def closed_row(*a):                                         # the clips go to the model as `chinese`: no row trains
            return real_item(*a) | {"language_id": tl.BASE_LANGUAGES["chinese"]}

        real_item = R.RowDataset.__getitem__
        with mock.patch.object(R.RowDataset, "__getitem__", closed_row):
            self.refused("languages, [2087], and nothing else; it reached []", self.go, self.dir / "closed")
        real_losses = R.losses

        def leaking(model, *a):                                     # a weight that opens after the first look
            model.talker.model.norm.weight.requires_grad_(True)
            return real_losses(model, *a)

        with mock.patch.object(R, "losses", leaking):
            self.refused("it reached [2087, 'talker.model.norm.weight']", self.go, self.dir / "late-leak")

    def test_a_frozen_weight_that_moves_stops_the_run(self):
        """For good: the same command and an export are refused too, until the folder is gone. The codec table is frozen as
        well: another language's row, a code's, and the one the trained row stands in for."""
        real, load = R.bound, R.loaded

        def keep(*a):
            self.model, processor = load(*a)
            return self.model, processor

        def moves(where):
            def bound(param, longest):
                with torch.no_grad():
                    where(self.model.talker.model)[0] += 0.5
                return real(param, longest)
            return bound

        for i, where in enumerate((lambda m: m.norm.weight, lambda m: m.codec_embedding.weight[2055],
                                   lambda m: m.codec_embedding.weight[5], lambda m: m.codec_embedding.weight[2087])):
            out = self.dir / f"moved{i}"
            with self.subTest(i):
                with mock.patch.object(R, "bound", moves(where)), mock.patch.object(R, "loaded", keep):
                    self.refused("a frozen weight changed", self.go, out)
                self.assertFalse((out / R.DONE).exists())
                words = "cannot be used: a frozen weight changed during its training"
                self.refused(words, self.go, out)
                self.refused(words, self.ship, out, 8, self.dir / "never")
                self.refused(f"Delete {out} and give the train command again", self.go, out)
        shutil.rmtree(out)
        self.go(out)
        self.same_steps(out, self.run_a, (0, 8))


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

        def rows_file(edit, names=None):
            def change(bad):
                rows, ids = load_file(bad / lg.ROWS_FILE), {**tl.BASE_LANGUAGES, **PLAN["names"]}
                edit(rows)
                save_file(rows, bad / lg.ROWS_FILE, metadata={"codec_language_id": json.dumps(ids if names is None else names)})
            return change

        def relink(bad):
            (bad / "speech_tokenizer").unlink()
            shutil.copytree(self.base / "speech_tokenizer", bad / "speech_tokenizer")

        for words, change in (
                ("outside the trained rows", self.weights_changed(bump(TABLE, 2055))),
                ("outside the trained rows", self.weights_changed(bump(TABLE, 2086))),          # the rows beside the trained one
                ("outside the trained rows", self.weights_changed(bump(TABLE, 2088))),
                ("outside the trained rows", self.weights_changed(bump(TABLE, 3000))),
                ("outside the trained rows", self.weights_changed(bump(other, 0))),
                ("outside the trained rows", self.weights_changed(lambda sd: sd.pop(other))),
                ("is not the trained vector", self.weights_changed(bump(TABLE, 2087))),
                ("does not carry the new names", config(lambda c: c["talker_config"]["codec_language_id"].pop("cmn"))),
                ("more than the new names", config(lambda c: c["talker_config"]["codec_language_id"].update(chinese=2087))),
                ("more than the new names", config(lambda c: c["talker_config"]["spk_id"].update(x=3002))),
                ("files differ", lambda bad: (bad / "vocab.json").unlink()),
                ("files differ", lambda bad: (bad / "extra.txt").write_text("x")),
                ("does not hold rows [2087]", rows_file(lambda r: r[f"{TABLE}.2087"].neg_())),
                ("does not hold rows [2087]", rows_file(lambda r: r.update({f"{TABLE}.2055": r[f"{TABLE}.2087"].clone()}))),
                ("does not hold rows [2087]", rows_file(lambda r: r.update({f"{TABLE}.2087": r[f"{TABLE}.2087"].float()}))),
                ("language names", rows_file(lambda r: None, names=tl.BASE_LANGUAGES)),
                ("cannot be read back", lambda bad: (bad / lg.ROWS_FILE).unlink()),
                ("cannot be read back", lambda bad: os.truncate(bad / lg.ROWS_FILE, 50)),
                ("merges.txt differs", lambda bad: (bad / "merges.txt").write_text("#version: 0.3\n")),
                ("not the starting model's folder", relink)):
            with self.subTest(words=words):
                self.assertIn(words, "\n".join(self.faults(change)))

    def test_the_starting_models_own_rows_are_kept(self):
        """A row that only its own file tells of: one the public base names too."""
        start, row = self.dir / "own", tl.BASE_LANGUAGES["english"]
        shutil.copytree(self.start, start, symlinks=True)
        langs = R.plan_for(self.plan, start)
        self.assertEqual(R.package_rows(start, langs), [2087])
        save_file({f"{TABLE}.{row}": load_file(start / "model.safetensors")[TABLE][row].clone()}, start / lg.ROWS_FILE)
        self.assertEqual(R.package_rows(start, langs), sorted([row, 2087]))

    def test_a_bad_export_is_removed(self):
        real = lg.Languages.write_config
        with mock.patch.object(lg.Languages, "write_config", lambda s, c: real(s, c) | {"tts_model_size": "0b6"}):
            self.refused("more than the new names", self.ship, self.run_a, 8, self.dir / "bad-export")
        write = R.save_file
        with mock.patch.object(R, "save_file", lambda rows, *a, **k: write({n: t * 0 for n, t in rows.items()}, *a, **k)):
            self.refused("does not hold rows [2087]", self.ship, self.run_a, 8, self.dir / "bad-export")
        self.assertFalse((self.dir / "bad-export").exists())
        self.assertFalse(list(self.dir.glob("*.partial")))

    def test_refusals(self):
        self.refused("already there. Give another --out", self.ship, self.run_a, 8, self.made)
        self.refused("has no step 7. Give one of [0, 2, 4, 6, 8]", self.ship, self.run_a, 7, self.dir / "x")
        self.refused("is not the model this run started from", self.ship, self.run_a, 8, self.dir / "x", start=self.base)
        self.refused("Give the --out of a train command as --run", self.ship, self.dir / "no-run", 8, self.dir / "x")
        self.refused("Give the folder of such a model", self.ship, self.run_a, 8, self.dir / "x", start=self.dir / "nowhere")
        (self.dir / "file").write_text("x")
        self.refused("Give another --out", self.ship, self.run_a, 8, self.dir / "file" / "x")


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

    def test_a_second_language_keeps_the_first(self):
        """Wu is added to the model that has gained Mandarin. The builder takes both rows from the one file."""
        A, plan = adapter_module(), {"names": {"wuu": 2090}, "copy": {"wuu": "cmn"}, "train": ["wuu"]}
        cfg = json.loads((self.base / "config.json").read_text())
        (self.dir / "wuu.json").write_text(json.dumps(plan))
        clips = tl.write_jsonl(self.dir / "wuu.jsonl", data_rows(4, 0, "wuu"))
        bare = self.dir / "bare"                                    # a model built from a package has the names and no such file
        shutil.copytree(self.made, bare, symlinks=True)
        (bare / lg.ROWS_FILE).unlink()

        def built(folder) -> "A.Languages":
            pkg = Path(tempfile.mkdtemp(dir=self.dir))
            shutil.copy(folder / lg.ROWS_FILE, pkg)
            return A.Languages(copy.deepcopy(cfg), pkg, {}, {})

        for start in (self.made, bare):
            with self.subTest(start.name):
                run, two = self.dir / f"wuu-{start.name}", self.dir / f"two-{start.name}"
                self.go(run, start=start, language_plan=self.dir / "wuu.json", train_jsonl=clips, dev_jsonl=None, steps=1, warmup=1)
                self.ship(run, 1, two, start=start)
                got, table = built(two), load_file(two / "model.safetensors")[TABLE]
                self.assertEqual((got.faults, got.added, sorted(got.rows)), ([], {**PLAN["names"], "wuu": 2090}, [2087, 2090]))
                for r in (2087, 2090):
                    self.assertTrue(torch.equal(got.rows[r], table[r]))
                self.assertTrue(torch.equal(table[2087], load_file(self.made / "model.safetensors")[TABLE][2087]))
                # PLANT: the new row alone. The builder refuses it, and so does the export's own check.
                rows = load_file(two / lg.ROWS_FILE)
                del rows[f"{TABLE}.2087"]
                save_file(rows, two / lg.ROWS_FILE, metadata={"codec_language_id": json.dumps(got.names)})
                self.assertIn("does not carry row 2087", "\n".join(built(two).faults))
                langs = lg.Languages(plan, json.loads((start / "config.json").read_text()))
                self.assertIn("does not hold rows [2087, 2090]", "\n".join(R.export_faults(start, two, langs, table[2090][None])))


if __name__ == "__main__":
    unittest.main(verbosity=1)

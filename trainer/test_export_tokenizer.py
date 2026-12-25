# SPDX-License-Identifier: Apache-2.0
"""An export's speech tokenizer: a link to the one real folder, a copy when asked, a refusal before the training.

    python trainer/test_export_tokenizer.py

CPU, seconds, no model. trainer/test_languages.py checks the same through whole training runs and the GGUF converter.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["QWEN_ALLOW_CPU_TRAIN"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_12hz_lora_mlflow as T  # noqa: E402

NO_LINKS = mock.patch.object(os, "symlink", side_effect=OSError(1, "Operation not permitted"))


class Export(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base = self.dir / "base"
        for name, text in (("config.json", "{}"), ("model.safetensors", "weights"),
                           ("speech_tokenizer/model.safetensors", "codec"), ("extra/speech_tokenizer/x", "not it")):
            f = self.base / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        self.real = os.path.realpath(self.base / "speech_tokenizer")

    def files(self, d: Path) -> dict:
        return {str(Path(r, n).relative_to(d)): Path(r, n).read_text()
                for r, _, names in os.walk(d, followlinks=True) for n in names}

    def test_a_link_to_the_real_folder_through_a_chain_of_exports(self):
        one, two = self.dir / "one", self.dir / "two"
        T.start_export(str(self.base), str(one))
        T.start_export(str(one), str(two))
        for export in (one, two):
            self.assertEqual(os.readlink(export / "speech_tokenizer"), self.real)
            self.assertEqual(self.files(export), self.files(self.base))
        self.assertFalse((one / "extra" / "speech_tokenizer").is_symlink(), "only the checkpoint's own folder")
        shutil.rmtree(one)                                         # an export can go; the folder and the next stay
        self.assertEqual(self.files(two), self.files(self.base))

    def test_an_export_written_again(self):
        out = self.dir / "out"
        other = self.dir / "other"
        other.mkdir()
        (other / "model.safetensors").write_text("another codec")
        for copy in (False, True):
            T.start_export(str(self.base), str(out), copy)          # again, over what the last round left
            (out / "speech_tokenizer").is_symlink() or shutil.rmtree(out / "speech_tokenizer")
            with contextlib.suppress(FileNotFoundError):
                os.unlink(out / "speech_tokenizer")
            os.symlink(other, out / "speech_tokenizer")             # a link to somebody else's folder
            T.start_export(str(self.base), str(out), copy)
            self.assertEqual((out / "speech_tokenizer").is_symlink(), not copy)
            self.assertEqual(self.files(out), self.files(self.base))
            self.assertEqual((other / "model.safetensors").read_text(), "another codec", "nothing is written through it")
        # A real folder from an earlier export is brought up to date and stays a folder.
        (out / "speech_tokenizer" / "model.safetensors").write_text("stale")
        T.start_export(str(self.base), str(out))
        self.assertFalse((out / "speech_tokenizer").is_symlink())
        self.assertEqual(self.files(out), self.files(self.base))

    def test_a_link_to_nothing_is_refused_by_name(self):
        out = self.dir / "out"
        T.start_export(str(self.base), str(out))
        os.rename(self.base, self.dir / "moved")
        with self.assertRaisesRegex(SystemExit, "is a link to .*base/speech_tokenizer, which is not there"):
            T.start_export(str(out), str(self.dir / "next"))

    def test_a_checkpoint_without_one(self):
        shutil.rmtree(self.base / "speech_tokenizer")
        T.check_tokenizer_link(str(self.base), str(self.dir / "never"))
        T.start_export(str(self.base), str(self.dir / "out"))
        self.assertFalse(os.path.lexists(self.dir / "out" / "speech_tokenizer"))
        self.assertFalse((self.dir / "never").exists())

    def train(self, *extra):
        rows = self.dir / "rows.jsonl"
        rows.write_text("{}\n")
        argv = ["train", "--init_model_path", str(self.base), "--output_model_path", str(self.dir / "run"),
                "--train_jsonl", str(rows), "--mlflow_tracking_uri", f"sqlite:///{self.dir}/mlflow.db", *extra]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(T, "Accelerator", side_effect=RuntimeError("the training starts")):
            T.train()

    def test_no_links_is_refused_before_the_training_starts(self):
        with NO_LINKS, self.assertRaisesRegex(SystemExit, "cannot link .*--copy_speech_tokenizer"):
            self.train()
        self.assertEqual(list((self.dir / "run").iterdir()), [], "the check leaves nothing behind")
        with NO_LINKS, self.assertRaisesRegex(RuntimeError, "the training starts"):
            self.train("--copy_speech_tokenizer")
        with self.assertRaisesRegex(RuntimeError, "the training starts"):
            self.train()
        self.assertEqual(list((self.dir / "run").iterdir()), [])
        self.assertEqual(self.files(self.base / "speech_tokenizer"), {"model.safetensors": "codec"})

    def test_the_copy_option_needs_no_links(self):
        with NO_LINKS:
            T.start_export(str(self.base), str(self.dir / "out"), copy_tokenizer=True)
            with self.assertRaisesRegex(SystemExit, "682 MB copy"):
                T.start_export(str(self.base), str(self.dir / "linked"))
        self.assertFalse((self.dir / "out" / "speech_tokenizer").is_symlink())
        self.assertEqual(self.files(self.dir / "out"), self.files(self.base))


if __name__ == "__main__":
    unittest.main()

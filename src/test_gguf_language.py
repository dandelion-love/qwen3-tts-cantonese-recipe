"""Every language by name and by code reaches the renderer's command line, and an unknown one is refused.

The command lines are read at the process boundary (subprocess), on both render paths: the resident process and the
one process per clip. The last class runs the built renderer, on the CPU, on tiny random models made by the real
converter, and reads the prompt it sent; it is skipped where there is no build.

    python src/test_gguf_language.py
"""
import contextlib
import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gguf_backend as gb

# Stated here, not read from the module: a language missing from the module's table must fail.
TEN = {
    "chinese": "zh", "english": "en", "japanese": "ja", "korean": "ko", "german": "de",
    "french": "fr", "russian": "ru", "spanish": "es", "italian": "it", "portuguese": "pt",
}


class Stop(Exception):
    """Raised in place of the one-shot renderer, once its command line is recorded."""


def command_lines(language, call="custom_voice", texts=("line",), model=Path("/nonexistent")) -> list[list[str]]:
    """The command lines one call would start, resident path first, then one process per clip. The resident start is
    made to fail so the call falls through to the second path."""
    cmds: list[list[str]] = []

    def popen(cmd, **_):
        cmds.append(list(cmd))
        raise OSError("resident renderer not started by this test")

    def run(cmd, **_):
        cmds.append(list(cmd))
        raise Stop

    m = gb.GGUFModel(model, "test")
    texts = list(texts)
    with mock.patch.object(gb, "require"), mock.patch.object(gb, "ensure_codec", return_value="/codec.gguf"), \
         mock.patch.object(gb, "serve_supported", return_value=True), \
         mock.patch.object(gb.subprocess, "Popen", side_effect=popen), \
         mock.patch.object(gb.subprocess, "run", side_effect=run), contextlib.redirect_stdout(io.StringIO()):
        try:
            if call == "custom_voice":
                m.generate_custom_voice(text=texts, speaker="s", language=language, do_sample=False, seed=7)
            elif call == "voice_design":
                m.generate_voice_design(text=texts, instruct="a voice", language=language, do_sample=False, seed=7)
            elif call == "voice_clone":
                m.generate_voice_clone(text=texts, language=language, ref_audio="/r.flac", ref_text="r", seed=7)
            else:
                gb.render(model, texts[0], speaker="s", seed=7, language=language)
        except Stop:
            pass
    return cmds


def flags(cmd: list[str]) -> list[str]:
    """Every value given to `-l` on one command line."""
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == "-l"]


def missing_languages() -> list[str]:
    """Names and codes that do not reach the renderer as their own `-l` value on both paths."""
    out = []
    for name, code in TEN.items():
        for asked in (name, code):
            try:
                got = [flags(c) for c in command_lines(asked)]
            except ValueError as e:
                got = str(e)
            if got != [[code], [code]]:
                out.append(f"{asked}: {got}")
    return out


class LanguageTests(unittest.TestCase):
    def test_each_of_the_ten_reaches_the_renderer_by_name_and_code(self):
        self.assertEqual(missing_languages(), [])

    def test_the_check_above_fails_when_any_one_is_missing(self):
        for name in TEN:
            with self.subTest(removed=name), \
                 mock.patch.object(gb, "_LANG_MAP", {k: v for k, v in gb._LANG_MAP.items() if k != name}):
                self.assertEqual([m.split(":")[0] for m in missing_languages()], [name])

    def test_every_entry_point_sends_it(self):
        for call, paths in (("custom_voice", 2), ("voice_design", 2), ("voice_clone", 2), ("render", 1)):
            with self.subTest(call=call):
                self.assertEqual([flags(c) for c in command_lines("japanese", call)], [["ja"]] * paths)

    def test_the_command_line_passes_it_on(self):
        for asked, sent in (([], None), (["--language", "ko"], "ko")):
            with self.subTest(asked=asked), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(sys, "argv", ["gguf_backend.py", "--key", "k", "--speaker", "s", "--text", "line", *asked]), \
                    mock.patch.object(gb, "render", return_value=([0.0], 24000, dict.fromkeys(
                        ("trimmed_seconds", "raw_seconds", "wall_seconds"), 0.0))) as render:
                self.assertEqual(gb.main(), 0)
                self.assertEqual(render.call_args.kwargs, {"speaker": "s", "language": sent})
        with mock.patch.object(sys, "argv", ["gguf_backend.py", "--key", "k", "--text", "line", "--language", "klingon"]), \
                mock.patch.object(gb, "require"), mock.patch.object(gb, "ensure_codec", return_value="/codec.gguf"), \
                self.assertRaisesRegex(SystemExit, "klingon"):        # in words, without a traceback
            gb.main()
        with mock.patch.object(sys, "argv", ["gguf_backend.py", "--key", "k", "--text", "line"]), \
                mock.patch.object(gb, "require"), mock.patch.object(gb, "render", side_effect=RuntimeError("the renderer")), \
                self.assertRaisesRegex(RuntimeError, "the renderer"):          # any other error keeps its traceback
            gb.main()

    def test_cantonese_and_chinese_still_send_zh(self):
        for asked in ("chinese", "Chinese", "cantonese", "zh", "yue", ["chinese"], ("chinese", "chinese")):
            with self.subTest(asked=asked):
                self.assertEqual([flags(c) for c in command_lines(asked)], [["zh"], ["zh"]])

    def test_no_language_sends_no_flag_and_auto_sends_auto(self):
        self.assertEqual([flags(c) for c in command_lines(None)], [[], []])
        self.assertEqual([flags(c) for c in command_lines("Auto")], [["auto"], ["auto"]])

    def assert_refused(self, language, *words, call="custom_voice"):
        cmds: list = []
        with self.assertRaises(ValueError) as e:
            cmds = command_lines(language, call)
        self.assertEqual(cmds, [])
        for w in words:
            self.assertIn(w, str(e.exception))

    def test_an_unknown_name_is_refused_with_the_accepted_ones(self):
        for asked in ("klingon", "jp", "zh-CN", ""):
            for call in ("custom_voice", "voice_design", "voice_clone", "render"):
                with self.subTest(asked=asked, call=call):
                    self.assert_refused(asked, repr(asked), *TEN, *TEN.values(), "cantonese", call=call)

    def test_mandarin_is_refused_not_sent_as_zh(self):
        for asked in ("cmn", "mandarin", "Mandarin"):
            with self.subTest(asked=asked):
                self.assert_refused(asked, "Mandarin", "zh", "Cantonese")

    def test_a_batch_naming_two_languages_is_refused(self):
        with self.assertRaises(ValueError):
            command_lines(["chinese", "japanese"], texts=("a", "b"))
        self.assertEqual([flags(c) for c in command_lines(["cantonese", "zh"], texts=("a", "b"))], [["zh"], ["zh"]])


BASE = {"chinese": 2055, "english": 2050, "german": 2053, "italian": 2070, "portuguese": 2071, "spanish": 2054,
        "japanese": 2058, "korean": 2064, "french": 2061, "russian": 2069}      # as the released models list them
RETRAINED = {**BASE, "cantonese": 2055, "yue": 2055, "cmn": 2087, "mandarin": 2087, "elvish": 2091}


def header(rows: dict | None, n_rows=None) -> bytes:
    """A GGUF file of metadata alone: one entry before the language list, the list itself, and one after it."""
    def text(s):
        return struct.pack("<Q", len(s.encode())) + s.encode()

    entries = [text("general.architecture") + struct.pack("<I", 8) + text("qwen3-tts"),
               text("a.b") + struct.pack("<IIQ3f", 9, 6, 3, 1, 2, 3)]
    if rows is not None:
        ids = list(rows.values())[:n_rows]
        entries += [text("qwen3-tts.codec.language_names") + struct.pack("<IIQ", 9, 8, len(rows))
                    + b"".join(map(text, rows)),
                    text("qwen3-tts.codec.language_ids") + struct.pack(f"<IIQ{len(ids)}i", 9, 5, len(ids), *ids)]
    entries.append(text("z") + struct.pack("<IB", 7, 1))
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries)


class ModelListTests(unittest.TestCase):
    """What the model's own list changes, read from a file that holds the list and nothing else."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def lines(self, asked, rows, call="custom_voice", patched=True, raw=None):
        (self.dir / "qwen-talker-tiny.gguf").write_bytes(header(rows) if raw is None else raw)
        with mock.patch.object(gb, "model_languages_supported", return_value=patched):
            return [flags(c) for c in command_lines(asked, call, model=self.dir)]

    def refused(self, asked, rows, **kw) -> str:
        with self.assertRaises(gb.LanguageRefused) as e:
            self.lines(asked, rows, **kw)
        return str(e.exception)

    def test_a_language_only_this_model_has_is_sent_by_its_name(self):
        for call, paths in (("custom_voice", 2), ("voice_design", 2), ("voice_clone", 2), ("render", 1)):
            with self.subTest(call=call):
                self.assertEqual(self.lines("Elvish", RETRAINED, call), [["elvish"]] * paths)
        self.assertIn("elvish on row 2091", self.refused("klingon", RETRAINED))
        self.refused("elvish", BASE)

    def test_mandarin_is_sent_when_the_model_has_a_row_for_it(self):
        self.assertEqual(self.lines("cmn", RETRAINED), [["cmn"], ["cmn"]])
        self.assertEqual(self.lines("mandarin", RETRAINED), [["mandarin"], ["mandarin"]])
        self.assertEqual(self.lines("cmn", {**BASE, "mandarin": 2087}), [["mandarin"], ["mandarin"]])
        self.assertEqual(self.lines(["cmn", "cmn"], RETRAINED), [["cmn"], ["cmn"]])
        self.refused(["cmn", "zh"], RETRAINED)
        # Cantonese moved to a row of its own and Mandarin kept Chinese's: still two languages.
        self.assertEqual(self.lines("cmn", {**BASE, "cantonese": 2087, "cmn": 2055}), [["cmn"], ["cmn"]])

    def test_mandarin_is_refused_when_its_row_is_cantonese(self):
        for rows in (BASE, None, {**BASE, "cmn": 2055}, {**RETRAINED, "cmn": 2055, "mandarin": 2055}):
            for asked in ("cmn", "mandarin"):
                with self.subTest(rows=rows, asked=asked):
                    self.assertIn("come back as Cantonese", self.refused(asked, rows))

    def test_cantonese_keeps_zh_until_the_model_moves_it(self):
        for rows in (None, BASE, RETRAINED):
            for asked in ("cantonese", "yue"):
                with self.subTest(rows=rows, asked=asked):
                    self.assertEqual(self.lines(asked, rows), [["zh"], ["zh"]])
        self.assertEqual(self.lines("yue", {**BASE, "cantonese": 2087}), [["cantonese"], ["cantonese"]])

    def test_the_ten_languages_send_what_they_always_sent(self):
        with mock.patch.object(gb, "model_languages", side_effect=AssertionError("asked the model")):
            for name, code in TEN.items():
                for asked in (name, code):
                    with self.subTest(asked=asked):
                        self.assertEqual(self.lines(asked, RETRAINED), [[code], [code]])

    def test_a_renderer_without_the_patch_is_named_before_anything_starts(self):
        for asked in ("cmn", "elvish"):
            with self.subTest(asked=asked):
                self.assertIn("build_gguf_runtime.sh", self.refused(asked, RETRAINED, patched=False))
        self.assertEqual(self.lines("cantonese", RETRAINED, patched=False), [["zh"], ["zh"]])

    def test_a_list_that_cannot_be_read_refuses(self):
        good = header(RETRAINED)
        for why, raw in (("not GGUF", b"GGML" + good[4:]), ("cut short", good[:200]), ("cut early", good[:40]),
                         ("rows missing", good.replace(b"codec.language_ids", b"codec.language_idz")),
                         ("one row short", header(RETRAINED, n_rows=len(RETRAINED) - 1))):
            with self.subTest(why=why):
                self.assertIn("cannot read which languages", self.refused("cmn", None, raw=raw))
        (self.dir / "qwen-talker-second.gguf").write_bytes(good)
        self.assertIn("2 talkers", self.refused("cmn", RETRAINED))

    def test_the_renderer_is_probed_for_the_words_the_patch_adds(self):
        cli = self.dir / "cli"
        with mock.patch.object(gb, "CLI_BIN", cli):
            for text, want in (("Language: auto,en,ru (default: auto)", False), (gb.MODEL_LANGUAGES_MARKER, True)):
                gb._cli_takes_model_languages.cache_clear()
                with self.subTest(help=text), mock.patch.object(
                        gb.subprocess, "run", return_value=mock.Mock(stdout="", stderr=text)):
                    self.assertEqual(gb.model_languages_supported(), want)
            gb._cli_takes_model_languages.cache_clear()


WIDTH = 32
TINY = {"spk": 3000, "layers": 1}


def tiny_checkpoint(path: Path, languages: dict) -> "np.ndarray":
    """A random custom-voice checkpoint of one narrow layer that says `languages` in its config. Returns its codec
    embedding table, whose rows the prompt is made of."""
    import numpy as np
    from safetensors.numpy import save_file

    rng, w = np.random.default_rng(1), {}
    layer = {"hidden_size": WIDTH, "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
             "head_dim": 16, "num_hidden_layers": TINY["layers"], "num_code_groups": 16}
    vocab = {chr(c): i for i, c in enumerate([*range(33, 127), *range(256, 418)])}     # 266 is the newline byte
    added = ["<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "assistant"]

    def put(name, *shape):
        w[name] = (rng.standard_normal(shape) * 0.1).astype(np.float32)

    def layers(prefix):
        for i in range(TINY["layers"]):
            p = f"{prefix}.layers.{i}."
            put(p + "self_attn.q_proj.weight", 32, WIDTH), put(p + "self_attn.k_proj.weight", 16, WIDTH)
            put(p + "self_attn.v_proj.weight", 16, WIDTH), put(p + "self_attn.o_proj.weight", WIDTH, 32)
            put(p + "self_attn.q_norm.weight", 16), put(p + "self_attn.k_norm.weight", 16)
            put(p + "input_layernorm.weight", WIDTH), put(p + "post_attention_layernorm.weight", WIDTH)
            put(p + "mlp.gate_proj.weight", 64, WIDTH), put(p + "mlp.up_proj.weight", 64, WIDTH)
            put(p + "mlp.down_proj.weight", WIDTH, 64)
        put(prefix + ".norm.weight", WIDTH)

    put("talker.model.codec_embedding.weight", 3072, WIDTH), put("talker.model.text_embedding.weight", 262, 16)
    put("talker.codec_head.weight", 3072, WIDTH)
    put("talker.text_projection.linear_fc1.weight", 16, 16), put("talker.text_projection.linear_fc1.bias", 16)
    put("talker.text_projection.linear_fc2.weight", WIDTH, 16), put("talker.text_projection.linear_fc2.bias", WIDTH)
    layers("talker.model"), layers("talker.code_predictor.model")
    for i in range(15):
        put(f"talker.code_predictor.model.codec_embedding.{i}.weight", 2048, WIDTH)
        put(f"talker.code_predictor.lm_head.{i}.weight", 2048, WIDTH)
    path.mkdir()
    save_file(w, path / "model.safetensors")
    config = {"tts_model_type": "custom_voice", "tts_model_size": "1b7", "im_start_token_id": 256,
              "im_end_token_id": 257, "tts_pad_token_id": 258, "tts_bos_token_id": 259, "tts_eos_token_id": 260,
              "talker_config": {**layer, "vocab_size": 3072, "text_vocab_size": 262, "text_hidden_size": 16,
                                "rope_scaling": {"interleaved": True, "mrope_section": [4, 2, 2]},
                                "codec_language_id": languages, "spk_id": {"v1": TINY["spk"]},
                                "code_predictor_config": {**layer, "vocab_size": 2048}}}
    (path / "config.json").write_text(json.dumps(config))
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps(
        {"added_tokens_decoder": {str(256 + i): {"content": t} for i, t in enumerate(added)}}))
    return w["talker.model.codec_embedding.weight"]


CONVERTER = Path(gb.CPP_ROOT) / "scripts" / "convert_tts_to_gguf.py"
CODEC = Path(gb.GGUF_CACHE) / gb.CODEC_NAME
MODES = ("one-shot", "resident", "streaming")


@unittest.skipUnless(Path(gb.CLI_BIN).exists() and CONVERTER.exists() and CODEC.exists() and
                     all(importlib.util.find_spec(m) for m in ("numpy", "torch", "safetensors", "gguf")),
                     "needs the built renderer, its converter, the shared codec, torch and safetensors")
class RendererTests(unittest.TestCase):
    """The built renderer on tiny random models made by the real converter, on the CPU. The renderer writes the
    prompt it sent the talker (QWEN3_TTS_DEBUG_DUMP_DIR); each row of it is looked up in the model's own table."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        for name, rows in (("retrained", RETRAINED), ("released", BASE), ("outside", {**BASE, "elvish": 3072}),
                           ("moved", {**BASE, "chinese": 2087})):
            cls.table = tiny_checkpoint(cls.root / f"{name}-hf", rows)
            out = cls.root / name / "qwen-talker-tiny.gguf"
            p = subprocess.run([sys.executable, str(CONVERTER), "-i", str(cls.root / f"{name}-hf"), "-o", str(out),
                                "-t", "f32"], capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(p.stderr[-2000:])
        # The converter always writes the list, so an older file and a damaged one are made by renaming keys.
        whole = (cls.root / "released" / "qwen-talker-tiny.gguf").read_bytes()
        for name, keys in (("no-list", (b"codec.language_names", b"codec.language_ids")),
                           ("half-list", (b"codec.language_ids",))):
            data = whole
            for k in keys:
                assert data.count(k) == 1
                data = data.replace(k, k[:-1] + b"z")
            (cls.root / name).mkdir()
            (cls.root / name / "qwen-talker-tiny.gguf").write_bytes(data)

    def run_cli(self, model, language, mode="one-shot"):
        """(exit code, stderr, the codec rows of the prompt or None, whether audio was written)."""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.wav"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "QWEN3_TTS_DEBUG_DUMP_DIR": d}
            cmd = [str(gb.CLI_BIN), "-m", str(self.root / model), "--codec-model", str(CODEC), "--speaker", "v1",
                   "--seed", "7", "--max-tokens", "3", "-j", "2"] + (["-l", language] if language else [])
            cmd += {"one-shot": ["-t", "ab", "-o", str(out)], "resident": ["--serve"],
                    "streaming": ["-t", "ab", "-o", str(out), "--stream"]}[mode]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60,
                               input=f"{out}\t7\tab\n" if mode == "resident" else "")
            dump = Path(d) / "prefill_embd.f32.bin"
            return p.returncode, p.stderr, self.rows(dump) if dump.exists() else None, out.exists()

    def rows(self, dump) -> list[int]:
        """The codec row at each position after the three role tokens, up to the speaker: every position there is
        one row added to the same pad vector, which the think token at the first of them gives away."""
        import numpy as np
        x = np.fromfile(dump, dtype=np.float32).reshape(-1, WIDTH)[3:]
        first = 2155 if np.abs(x[1] - x[0] - self.table[2156] + self.table[2155]).max() < 1e-4 else 2154
        pad, out = x[0] - self.table[first], []
        for v in x:
            far = np.abs(self.table + pad - v).max(axis=1)
            self.assertLess(far.min(), 1e-4)
            out.append(int(far.argmin()))
            if out[-1] == TINY["spk"]:
                return out
        self.fail(f"no speaker in {out}")

    needs_patch = unittest.skipUnless(gb.model_languages_supported(), "this renderer was built without the patch")

    @needs_patch
    def test_each_name_puts_its_own_row_in_the_prompt(self):
        for asked, row in (("cmn", 2087), ("mandarin", 2087), ("elvish", 2091), ("cantonese", 2055), ("zh", 2055)):
            for mode in MODES:
                with self.subTest(asked=asked, mode=mode):
                    rc, err, rows, audio = self.run_cli("retrained", asked, mode)
                    self.assertEqual((rc, rows, audio), (0, [2154, 2156, row, 2157, TINY["spk"]], True), err[-800:])
        for asked in ("zh", "chinese"):         # the model's row, not the built-in one
            with self.subTest(asked=asked, model="moved"):
                self.assertEqual(self.run_cli("moved", asked)[2], [2154, 2156, 2087, 2157, TINY["spk"]])

    def test_the_ten_languages_keep_their_rows(self):
        for name, code in TEN.items():
            for model in ("retrained", "released", "no-list"):
                with self.subTest(name=name, model=model):
                    rc, err, rows, _ = self.run_cli(model, code if model == "released" else name)
                    self.assertEqual((rc, rows), (0, [2154, 2156, BASE[name], 2157, TINY["spk"]]), err[-800:])
        for asked in (None, "auto"):
            self.assertEqual(self.run_cli("retrained", asked)[2], [2155, 2156, 2157, TINY["spk"]])

    def test_a_language_the_model_does_not_have_is_refused_before_rendering(self):
        cases = [("released", "cmn"), ("released", "elvish"), ("no-list", "cmn"), ("retrained", "klingon")]
        if gb.model_languages_supported():
            cases += [("outside", "elvish"), ("outside", "english"), ("half-list", "chinese")]
        else:               # a renderer from before the patch refuses the new names on the new model too
            cases += [("retrained", "cmn"), ("retrained", "mandarin"), ("retrained", "elvish")]
        for model, asked in cases:
            for mode in MODES:
                with self.subTest(model=model, asked=asked, mode=mode):
                    rc, err, rows, audio = self.run_cli(model, asked, mode)
                    self.assertEqual((rc, rows, audio), (1, None, False), err[-800:])
                    self.assertIn("Error: ", err)
                    self.assertNotIn("Resident: ready", err)

    @needs_patch
    def test_a_damaged_list_still_renders_without_a_language(self):
        self.assertEqual(self.run_cli("half-list", None)[2], [2155, 2156, 2157, TINY["spk"]])

    def test_the_whole_path_from_python(self):
        for resident in (True, False):
            with self.subTest(resident=resident), tempfile.TemporaryDirectory() as d, \
                    mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "QWEN3_TTS_DEBUG_DUMP_DIR": d}):
                m = gb.GGUFModel(self.root / "retrained", "tiny", max_edge_s=None)
                m._no_serve = not resident
                call = dict(text=["ab"], speaker="v1", seed=7, max_new_tokens=3)
                if gb.model_languages_supported():
                    m.generate_custom_voice(language="cmn", **call)
                    self.assertEqual(self.rows(Path(d) / "prefill_embd.f32.bin")[2], 2087)
                else:
                    with self.assertRaisesRegex(gb.LanguageRefused, "build_gguf_runtime.sh"):
                        m.generate_custom_voice(language="cmn", **call)
                    self.assertEqual(list(Path(d).iterdir()), [])
                self.assertEqual(m._no_serve, not resident)         # the resident path did not fail and fall back
                m.close()


if __name__ == "__main__":
    unittest.main()

"""Every language by name and by code reaches the renderer's command line, and an unknown one is refused.

The command lines are read at the process boundary (subprocess), on both render paths: the resident process and the
one process per clip. No model and no GPU: the renderer never starts. One test asks the built renderer itself whether
it takes each code, and is skipped where there is no build.

    python src/test_gguf_language.py
"""
import contextlib
import io
import subprocess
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


def command_lines(language, call="custom_voice", texts=("line",)) -> list[list[str]]:
    """The command lines one call would start, resident path first, then one process per clip. The resident start is
    made to fail so the call falls through to the second path."""
    cmds: list[list[str]] = []

    def popen(cmd, **_):
        cmds.append(list(cmd))
        raise OSError("resident renderer not started by this test")

    def run(cmd, **_):
        cmds.append(list(cmd))
        raise Stop

    m = gb.GGUFModel(Path("/nonexistent"), "test")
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
                gb.render(Path("/nonexistent"), texts[0], speaker="s", seed=7, language=language)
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

    @unittest.skipUnless(Path(gb.CLI_BIN).exists(), "no built renderer on this machine")
    def test_the_built_renderer_takes_each_code_and_refuses_others(self):
        def rc(code):       # flags are parsed in order, so --help is reached only when -l was accepted
            return subprocess.run([str(gb.CLI_BIN), "-l", code, "--help"], capture_output=True, timeout=30).returncode
        for code in sorted(set(gb._LANG_MAP.values())):
            with self.subTest(code=code):
                self.assertEqual(rc(code), 0)
        self.assertNotEqual(rc("klingon"), 0)


if __name__ == "__main__":
    unittest.main()

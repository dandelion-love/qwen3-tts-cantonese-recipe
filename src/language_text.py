# SPDX-License-Identifier: Apache-2.0
"""The languages that `recipe.py languages` can test, and how a sentence is compared with what a recogniser wrote.

THE TABLE. Eleven languages: the ten that the Qwen3-TTS base speaks, and Cantonese. A model file asks for a language by a
name, and the same name can mean different things in two files: `chinese` is Mandarin in the base and Cantonese in this
recipe's voice. So `which` takes the meanings that you set ([languages.meant] in recipe.toml) before its own.

THE COMPARISON. The error is the edit distance over the scored units (words, or characters where a language is written
without spaces) divided by the length of the sentence, and never over 1. Both sides are folded the same way first. What is
folded cannot be heard:

  every language   upper and lower case, punctuation and symbols, accents that stand alone
  apostrophes      English: removed ("don't" and "dont" are one word). French and Italian: a space
  Russian          two letters that recognisers write as one
  Chinese          traditional and simplified characters (OpenCC t2s), pronouns that sound alike. Cantonese also: seven
                   characters with two spellings. A swap of two characters with one simplified form reads as right
  Japanese         spaces, and katakana to hiragana. A word written in kanji by one and in kana by the other is NOT folded,
                   because that needs a dictionary of readings (`kana_alone`)
  Korean           spaces, so spacing is not scored

Not folded, so it counts as an error although it sounds the same: French "oe" written as one letter or as two, German compounds
with or without a hyphen ("E-Mail", "Email"), a Japanese long vowel mark at the end of a loan word. The build and the model it is
compared with read the same sentences, so most of this cancels out. It adds noise.

A sentence with a number in it is never used (`refuse`): one recogniser writes "twenty" and the other "20".

WHAT NO TEXT CAN SHOW. Mandarin and Cantonese are written with the same characters, so a clip in the wrong one of the two can
be read back without an error. A third recogniser says which one was spoken (src/language_check.py).
"""
from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    fleurs: str                 # its folder in google/fleurs
    asr: str                    # what Qwen3-ASR is told to expect
    whisper: str                # what Whisper is told to expect
    words: bool                 # True: scored by words. False: by characters
    letters: tuple[str, ...]    # the scripts that a sentence may hold


LANGUAGES: dict[str, Language] = {
    "mandarin": Language("cmn_hans_cn", "Chinese", "zh", False, ("han",)),
    "english": Language("en_us", "English", "en", True, ("latin",)),
    "japanese": Language("ja_jp", "Japanese", "ja", False, ("han", "kana")),
    "korean": Language("ko_kr", "Korean", "ko", False, ("hangul",)),
    "german": Language("de_de", "German", "de", True, ("latin",)),
    "french": Language("fr_fr", "French", "fr", True, ("latin",)),
    "russian": Language("ru_ru", "Russian", "ru", True, ("cyrillic",)),
    "portuguese": Language("pt_br", "Portuguese", "pt", True, ("latin",)),
    "spanish": Language("es_419", "Spanish", "es", True, ("latin",)),
    "italian": Language("it_it", "Italian", "it", True, ("latin",)),
    "cantonese": Language("yue_hant_hk", "Cantonese", "yue", False, ("han",)),
}
# How the untouched base is asked for each of its ten languages. It has no Cantonese.
BASE_NAMES = {n: "chinese" if n == "mandarin" else n for n in LANGUAGES if n != "cantonese"}
MEANS = {**{n: n for n in LANGUAGES}, "chinese": "mandarin", "cmn": "mandarin", "yue": "cantonese"}
CHINESE = ("mandarin", "cantonese")             # the two that the text cannot tell apart


def which(name: str, meant: dict[str, str]) -> str | None:
    """The language that a file's name for one stands for, or None for a name that nobody has explained."""
    got = meant.get(name, MEANS.get(name))
    if got is not None and got not in LANGUAGES:
        raise SystemExit(f"[languages.meant].{name} = {got!r}: use one of {', '.join(LANGUAGES)}")
    return got


# -------------------------------------------------------------------------------------------------------- the folding
SPELLING = str.maketrans({"啊": "呀", "噶": "㗎", "喐": "郁", "咯": "囉", "铺": "舖", "俾": "畀", "冇": "无"})
PRONOUN = str.maketrans({"她": "他", "它": "他", "牠": "他", "祂": "他", "妳": "你"})
HAN_DIGIT = str.maketrans("0123456789", "零一二三四五六七八九")


@functools.lru_cache(maxsize=None)
def _converter():
    try:
        import opencc
    except ImportError as e:
        raise SystemExit("Mandarin and Cantonese need OpenCC (pip install opencc-python-reimplemented): without it every "
                         "traditional character would count as an error") from e
    return opencc.OpenCC("t2s")


def simplified(text: str) -> str:
    return _converter().convert(text)


def is_han(ch: str) -> bool:
    c = ord(ch)                 # numbers, not characters: some editors change a character like U+F900 into another one
    return 0x3400 <= c <= 0x9FFF or 0xF900 <= c <= 0xFAFF or 0x20000 <= c <= 0x3FFFF or c in (0x3005, 0x3007)


def _script(ch: str) -> str:
    c = ord(ch)
    if is_han(ch):
        return "han"
    if 0x3040 <= c <= 0x30FF:
        return "kana"
    if 0xAC00 <= c <= 0xD7AF or 0x1100 <= c <= 0x11FF:
        return "hangul"
    if 0x0400 <= c <= 0x04FF:
        return "cyrillic"
    return "latin" if ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN") else "other"


def units(text: str, language: str) -> list[str]:
    """The scored units of a text: words, or characters."""
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", text).casefold())
    apostrophe, out = " " if language in ("french", "italian") else "", []
    for ch in s:
        kind = unicodedata.category(ch)
        out.append(apostrophe if ch in "'’‘ʼ`´" else " " if kind[0] in "PSZC" else "" if kind == "Mn" else ch)
    s = "".join(out)
    if language == "russian":
        s = s.replace("ё", "е")
    if LANGUAGES[language].words:
        return s.split()
    if language != "korean":
        s = re.sub(r"(?<!\d)\d(?!\d)", lambda m: m.group().translate(HAN_DIGIT), s)
    if language in CHINESE:
        s = simplified(s).translate(PRONOUN)
        if language == "cantonese":
            s = s.translate(SPELLING)
        return [c for c in s if is_han(c) or c.isalnum()]       # a Latin letter that a recogniser put in stays, as an error
    if language == "japanese":
        s = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
    return [c for c in s if not c.isspace()]


def distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error(text: str, heard: str, language: str) -> float:
    """The share of the sentence that was read back otherwise, 0 to 1."""
    want = units(text, language)
    if not want:
        raise ValueError(f"{language}: nothing of the sentence is left to score")
    return min(1.0, distance(want, units(heard, language)) / len(want))


def kana_alone(text: str, heard: str, language: str) -> float | None:
    """For a Japanese sentence with kanji that a recogniser wrote in kana from end to end: the share of the sentence's own kana
    that is not there, in their order. None for every other reading.

    Such a reading gets a high error however well the sentence was spoken. Its own kana stay the same, so the share is near 0
    when the reading is this sentence and high when it is something else. It is 1 for a reading that is shorter than the
    sentence, or over twice as long. language_rule.left_out decides what follows from it."""
    if language != "japanese":
        return None
    want, got = units(text, language), units(heard, language)
    if not got or not any(map(is_han, want)) or not all(_script(c) == "kana" for c in got):
        return None
    if not len(want) <= len(got) <= 2 * len(want):
        return 1.0
    own = [c for c in want if _script(c) == "kana"]
    best = [0] * (len(got) + 1)                 # the longest run of `own` that is in `got` in order, with gaps
    for x in own:
        now = [0]
        for j, y in enumerate(got, 1):
            now.append(best[j - 1] + 1 if x == y else max(best[j], now[-1]))
        best = now
    return 1 - best[-1] / len(own) if own else 1.0


# ------------------------------------------------------------------------------------------ which sentences may be used
_NUMBER_WORDS = {
    "english": r"two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty\w*|thirty\w*|forty\w*|fifty\w*|"
               r"sixty\w*|seventy\w*|eighty\w*|ninety\w*|hundreds?|thousands?|millions?|billions?|trillions?|dozens?",
    "german": r"zwei\w*|drei\w*|vier\w*|fünf\w*|sechs\w*|sieben\w*|acht|neun\w*|zehn\w*|elf|zwölf\w*|\w+zig\w*|"
              r"\w*hundert\w*|\w*tausend\w*|million\w*|milliarde\w*",
    "french": r"deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|quatorze|quinze|seize|vingts?|trente|"
              r"quarante|cinquante|soixante|cents?|mille|millions?|milliards?",
    "spanish": r"dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|dieci\w+|veint\w+|treinta|"
               r"cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien|cientos?|\w+cient[oa]s|quinient[oa]s|mil|miles|"
               r"mill[oó]n|millones",
    "italian": r"due|tre|quattro|cinque|sei|sette|otto|nove|dieci|\w+dici|dicia\w+|dicio\w+|vent\w+|trenta\w*|quaranta\w*|"
               r"cinquanta\w*|sessanta\w*|settanta\w*|ottanta\w*|novanta\w*|cento\w*|\w+cento|mille|\w*mila|milion[ei]|"
               r"miliard[oi]",
    "portuguese": r"dois|duas|três|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|quatorze|catorze|quinze|deze\w+|"
                  r"dezoito|vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta|noventa|cem|centos?|\w+centos|\w+centas|"
                  r"mil|milhão|milhões|bilhão|bilhões",
    "russian": r"дв[ае]\w?|тр[иёе]х?|четыр\w+|пят[ьи]\w*|шест[ьи]\w*|сем[ьи]|восем\w*|девят\w*|десят\w*|\w+надцат\w*|"
               r"двадцат\w*|тридцат\w*|сорок\w*|\w+десят\w*|сто|ста|\w+сот\w*|тысяч\w*|миллион\w*|миллиард\w*",
}
_NUMBER = {k: re.compile(rf"(?<!\w)(?:{v})(?!\w)") for k, v in _NUMBER_WORDS.items()}
_HAN_NUMBER = re.compile("[二三四五六七八九十百千万萬億亿两兩〇零]")
_KOREAN_NUMBER = re.compile("(?:[일이삼사오육칠팔구십백천만억]+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\\s?"
                            "(?:년|월|일|개|명|원|퍼센트|킬로|미터|세기|분|시간|시|번|도|층|주|마일|살|마리|가지|차례|배)")
_SYMBOL = re.compile(r"[()\[\]{}<>/\\|%$€£¥°&+=@#*_~^]")


def has_number(text: str, language: str) -> bool:
    """A digit or a number word. It leaves out too much rather than too little: French "neuf" is also "new"."""
    s = unicodedata.normalize("NFKC", text).casefold()
    if any(c.isnumeric() and not is_han(c) for c in s):
        return True
    if language in ("mandarin", "cantonese", "japanese"):
        return bool(_HAN_NUMBER.search(s))
    return bool((_KOREAN_NUMBER if language == "korean" else _NUMBER[language]).search(s))


def refuse(text: str, language: str) -> str | None:
    """Why a sentence cannot be a test line, or None: a number, a symbol that can be read in more than one way, or letters of
    another script (a Latin name in a Japanese sentence has no one spelling)."""
    s = unicodedata.normalize("NFKC", text)
    if has_number(text, language):
        return "it has a number"
    if _SYMBOL.search(s):
        return "it has a symbol"
    letters = {_script(c) for c in s if c.isalpha() or is_han(c)} - {"other"}
    if not letters:
        return "it has no letters"
    return "it has letters of another script" if letters - set(LANGUAGES[language].letters) else None

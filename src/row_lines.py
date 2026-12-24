#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The sentences a Mandarin row is trained on, chosen from Common Voice zh-HK.

    python recipe.py row-lines --profile v0_0_6

It reads the text tables of the Mozilla Data Collective archive (no sound), applies [data.zhhk]'s own filters, and keeps
the lines that are standard written Chinese. The same archive and settings always give the same file, and the profile has
its sha256: any other list is refused. The file holds Common Voice sentences, so it stays outside this repository, and
what is printed is counts and hashes, never a sentence.

WHICH LINES. Hong Kong people wrote them, and most are Cantonese. The base model reads a Cantonese line in Mandarin, and it
sounds wrong. So a line is kept when
  1. nothing in it is Cantonese alone: no such character, word or word order, and
  2. something in it is written Chinese that spoken Cantonese says another way, such as 的, 是, 在, 們, 這 or 沒,
     outside the words that both share (的士, 目的, 於是, 現在).
Lines with a number, a symbol or another script are left out, because a recogniser may write those in more than one way.
So are lines outside 10 to 40 characters, repeats, and lines that share eight characters in a row with a kept one.

THE CHECK ON THE FILTER. The lines [data.zhhk] would keep with require_colloquial = true all have a Cantonese character.
At most 1 in 100 of them may pass, or nothing is written.

THE ORDER, and what each line is for, come from a digest of the line and the word `order_word`. Half of the lines are
turned into simplified characters, because the row has to read both. One line in eight is held out of training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

COLLOQUIAL_MOST = 0.01
# Characters that standard written Chinese does not use, or uses only in names a line can do without.
CANTONESE = set("嘅喺咗哋啲嚟唔冇佢咩嘢畀俾㗎喎囉噉咁嗰瞓攞揾搵嘥掂冚啱攰嬲乸睇餸咭嗌揸啩啫吖嗱喇咯乜噃氹孖冧啊呀哎唉嘩哇喂嘞咪佬靚"
                "搞攪踎揼諗靚嚿慳瞓晒曬冧劏嗮哂孭屙嗲撳𠵱𠝹𨋢𡃁焗煲餐隻俾番黎吓"
                "啦嘛囖咧呢係仲郁揀掟黐鎅嘈癲抵")
# Words and word order that are Cantonese, or Hong Kong wording that a Mandarin reader would not write.
CANTONESE_WORDS = re.compile(
    "而家|依家|我依|依個|依度|依間|依條|點解|點樣|點做|點算|點去|點可|點會|點知|點呀|點先|邊度|邊個|邊間|邊位|邊條|邊有|邊處|"
    "幾多|幾時|幾耐|幾好|幾大|幾錢|聽日|尋日|琴日|成日|成個|成間|好似|鍾意|鐘意|得閒|得意|返|放工|家姐|細佬|細路|細個|大佬|媽咪|爹|"
    "阿媽|阿爸|阿哥|阿妹|老豆|老母|傾|食飯|食完|食過|食到|食得|食咗|有得|飲茶|飲水|飲酒|行街|行路|行過|行去|行開|落車|落雨|落街|"
    "落去|落樓|搭|泊|士多|雪櫃|好多|好好|好大|好快|好難|好貴|好耐|好遠|好近|好細|好少|好高|好靜|好彩|話你|話我|話比|話佢|同你|同我|"
    "同埋|同個|埋單|埋嚟|走先|去先|食先|得去|有無|都無|無人|無錢|無得|無事|冇|至得|先至|住先|屋企|比我|比你|唯有|求其|即刻|一齊|一陣|"
    "今晚|今朝|聽朝|聽晚|尋晚|琴晚|晏|朝早|夜晚|夜晚黑|講|知唔|勁|執|掉|冧|扮|唔|日日|晚晚|人哋|識得|識講|好過|大過|多過|快過|"
    "緊(?=[^張急要密接迫縮湊閉貼鄰握追跟抱繃])|過嚟|過去食|黐線|傻仔|傻佬|衰|叻|鬼|畫畀|斟|睇|瞓|企(?![業圖劃鵝及盼求望管])|"
    "係(?<!關係)(?!數)|先生你|得啦|得喇|唞|攞|好唔|都係|邊|乘搭|轉車|巴士站|的士站|小巴|公仔|仔(?![細])|妹妹仔|嗎你|未(?=[。，？！]|$)|"
    "架(?=[。，？！]|$)|先(?=[。，？！]|$)|添(?=[。，？！]|$)|多謝晒|唔該|麻煩你|請問|頭先|平時我|幫襯|冷氣|攰|啱|冚|畀|"
    "周圍|四圍|隔籬|隔離|樓上|樓下|落嚟|嗰|車長|巴士|的士|士巴|左轉|右轉|左手邊|右手邊")
# Ordinary written words that hold one of the pieces above.
SHARED = re.compile("旁邊|身邊|邊緣|邊境|海邊|一邊|兩邊|周邊|邊界|無邊|這邊|那邊|裡邊|外邊|前邊|後邊|左邊|右邊|關係|演講|講座|講究|講話|"
                    "講解|講述|魔鬼|執行|執照|執法|執政|執着|執著|固執|爭執|往返|返回|返港|衰落|衰退|衰弱|衰老|盛衰|傾向|傾斜|"
                    "傾聽|傾訴|傾倒|丟掉|忘掉|扔掉|失掉|除掉|改掉|吃掉|死掉|得意洋洋|成個體|無人機|無事生非|無事可做|晚餐|早餐|午餐|"
                    "餐廳|餐桌|餐館|中餐|西餐|聚餐|呢喃|抵達|抵抗|抵制|抵擋|抵消|大抵|抵押|參加|仲裁|仲介|番茄|三番|隻身|船隻|"
                    "公斤|車站|仔細")
# Function words of written Chinese, and the shared words that hold one.
WRITTEN = set("的了是在這那們他她沒不也很和被把著着說給些什麼吧還與")
NOT_WRITTEN = re.compile("的士|目的|的確|不過|不如|不停|不斷|差不多|是否|是但|於是|是非|現在|存在|所在|實在|自在|在場|了解|為了|未來|"
                         "和平|平和|和記|其他|他人|小說|說話|說明|傳說|給予|也門|什錦|與其|參與|還原|還款|把握|一把|著名|著作|被告")

HAN_NUMBER = re.compile("[二三四五六七八九十百千万萬億亿两兩〇零]")
SYMBOL = re.compile(r"[()\[\]{}<>/\\|%$€£¥°&+=@#*_~^]")
HAN_DIGIT = str.maketrans("0123456789", "零一二三四五六七八九")
SAID_ALIKE = str.maketrans({"她": "他", "它": "他", "牠": "他", "祂": "他", "妳": "你"})     # one sound, several characters


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def converter(name: str):
    """An OpenCC conversion (`t2s`, `hk2s`). Without OpenCC every traditional character would count as misread."""
    try:
        import opencc
    except ImportError as e:
        raise SystemExit("OpenCC is missing: pip install opencc-python-reimplemented") from e
    return opencc.OpenCC(name).convert


def is_han(ch: str) -> bool:
    c = ord(ch)
    return 0x3400 <= c <= 0x9FFF or 0xF900 <= c <= 0xFAFF or 0x20000 <= c <= 0x3FFFF or c in (0x3005, 0x3007)


_t2s = None


def characters(text: str) -> list[str]:
    """What a line is compared by, and what a reading is scored on: simplified characters without punctuation. Characters
    that sound alike and differ only in writing (他, 她, 它) are one. A digit or a letter stays, so it counts as wrong."""
    global _t2s
    _t2s = _t2s or converter("t2s")
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", text).casefold())
    s = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in s
                if c not in "'’‘ʼ`´" and unicodedata.category(c) != "Mn")
    s = re.sub(r"(?<!\d)\d(?!\d)", lambda m: m.group().translate(HAN_DIGIT), s)
    return [c for c in _t2s(s).translate(SAID_ALIKE) if is_han(c) or c.isalnum()]


def misread(text: str, heard: str) -> float:
    """The share of `text`'s characters a reading has wrong: edits over length, at most 1."""
    a, b = characters(text), characters(heard)
    if not a:
        raise ValueError("a line without a character")
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(1.0, prev[-1] / len(a))


def odd(text: str) -> str | None:
    """Why a recogniser's spelling of this line could not be compared with it, or None."""
    s = unicodedata.normalize("NFKC", text)
    if any(c.isnumeric() and not is_han(c) for c in s) or HAN_NUMBER.search(s):
        return "number"
    if SYMBOL.search(s):
        return "symbol"
    return "another script" if any(c.isalpha() and not is_han(c) for c in s) or not any(map(is_han, s)) else None


def cantonese(text: str) -> str | None:
    """Why a line does not read as standard written Chinese, or None."""
    t = SHARED.sub("＿", text)
    if any(c in CANTONESE for c in t) or CANTONESE_WORDS.search(t):
        return "Cantonese wording"
    if not any(c in WRITTEN for c in NOT_WRITTEN.sub("＿", t)):
        return "no written function word"
    return None


def fits(text: str, s: dict) -> bool:
    return s["shortest"] <= sum(map(is_han, text)) <= s["longest"]


def choose(texts: list[str], s: dict) -> tuple[list[str], Counter]:
    """The kept lines in digest order, and how many of the others went for each reason."""
    why, seen, kept, one = Counter(), set(), [], {}
    for t in texts:
        one.setdefault("".join(characters(t)), t.strip())
    why["repeated"] = len(texts) - len(one)
    for key, t in sorted(one.items(), key=lambda x: sha(f"{s['order_word']}|{x[0]}")):
        reason = "length" if not fits(t, s) else odd(t) or cantonese(t)
        runs = {key[i:i + s["same_run"]] for i in range(max(1, len(key) - s["same_run"] + 1))} if reason is None else set()
        if reason is None and runs & seen:
            reason = "nearly a kept line"
        if reason:
            why[reason] += 1
            continue
        seen |= runs
        kept.append(t)
    return kept, why


def rows_of(lines: list[str], s: dict) -> list[dict]:
    """Each line with its id, its script and its part. The order of the fields is part of the file's sha256."""
    simplify, out = converter("hk2s"), []
    for t in lines:
        d = sha(f"{s['order_word']}|{''.join(characters(t))}")
        simple = int(d[12:20], 16) % 2 == 0
        out.append({"id": f"zh-{d[:12]}", "lang": "zh", "text": simplify(t) if simple else t,
                    "script": "simplified" if simple else "traditional",
                    "part": "dev" if int(d[20:28], 16) % s["held_out_one_in"] == 0 else "train",
                    "source": "common-voice zh-HK", "digest": d})
    return out


def body_of(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def common_voice(archive: Path, data: dict) -> tuple[list[str], list[str]]:
    """The sentences [data.zhhk] selects, in its order, and those of them it would keep as colloquial Cantonese."""
    import select_mdc as sm
    _, tsvs = sm.tsvs_from(archive, data["locale"])
    seconds, pool, seen = {}, [], set()
    for r in sm.read_tsv_bytes(tsvs["clip_durations.tsv"]):
        try:
            seconds[r["clip"]] = float(r["duration[ms]"]) / 1000.0
        except (KeyError, TypeError, ValueError):
            pass
    for split in data["splits"]:
        for r in sm.read_tsv_bytes(tsvs[f"{split}.tsv"]):
            if r.get("path") and r["path"] not in seen:
                seen.add(r["path"])
                pool.append(r)
    pick = lambda colloquial: sm.select(pool, seconds, argparse.Namespace(  # noqa: E731
        client_id=None, min_duration=data["min_duration"], max_duration=data["max_duration"], gender=data["gender"],
        accent_contains=None, drop_down_voted=data["drop_down_voted"], require_colloquial=colloquial))[0]
    chosen = pick(False)
    random.Random(data["seed"]).shuffle(chosen)             # the selector's own order: it settles which repeat is first
    return [x["sentence"] for x in chosen], [x["sentence"] for x in pick(True)]


def lines_for(texts: list[str], colloquial: list[str], s: dict) -> tuple[list[dict], dict]:
    """The rows and the report. Refuses when the filter lets lines through that are known to be Cantonese."""
    known = [t for t in set(colloquial) if odd(t) is None and fits(t, s)]
    passed = sum(cantonese(t) is None for t in known)
    if not known or passed > COLLOQUIAL_MOST * len(known):
        raise SystemExit(f"{passed} of {len(known)} lines known to be colloquial Cantonese passed as written Chinese; at most "
                         f"{COLLOQUIAL_MOST:.0%} may. Nothing was written")
    lines, why = choose(texts, s)
    rows = rows_of(lines, s)
    count = lambda k: dict(sorted(Counter(r[k] for r in rows).items()))  # noqa: E731
    return rows, {"lines_read": len(texts), "left_out": dict(why), "kept": len(rows), "script": count("script"),
                  "part": count("part"), "colloquial_lines_tried": len(known), "colloquial_lines_passed": passed,
                  "sentences_sha256": sha(body_of(rows))}


def check_sha(got: str, want: str | None) -> None:
    if want and got != want:
        raise SystemExit(f"these are not the release's sentences: the list has sha256 {got}, and the profile names {want}. "
                         "Nothing was written. The archive, [data.zhhk] and [language_row.lines] all decide the list")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", type=Path, required=True, help="the Common Voice zh-HK .tar.gz")
    ap.add_argument("--data", type=json.loads, required=True, help="[data.zhhk] as JSON")
    ap.add_argument("--lines", type=json.loads, required=True, help="[language_row.lines] as JSON")
    ap.add_argument("--expect-sha256", default="")
    ap.add_argument("--out", type=Path, required=True, help="the .jsonl to write, outside this repository")
    a = ap.parse_args()
    rows, report = lines_for(*common_voice(a.archive, a.data), a.lines)
    print(json.dumps(report, indent=1))
    check_sha(report["sentences_sha256"], a.expect_sha256)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".part")
    tmp.write_text(body_of(rows), encoding="utf-8", newline="\n")
    tmp.replace(a.out)
    print("the sentences are the release's" if a.expect_sha256 else "no sha256 was given to compare with")
    return 0


if __name__ == "__main__":
    sys.exit(main())

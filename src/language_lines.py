#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The sentences that `recipe.py languages` lets the models read, each with a recording of a person who reads it.

    python src/language_lines.py --fleurs DIR   --settings JSON --out DIR      from google/fleurs, which you download
    python src/language_lines.py --own FILE     --settings JSON --out DIR      from your own file

NO SENTENCE IS IN THIS REPOSITORY. Both ways write them under --out, which stays outside it.

FROM FLEURS (CC BY 4.0, a public set of sentences read aloud in many languages). DIR holds its own folders:
data/<name>/dev.tsv and data/<name>/audio/dev.tar.gz, and the same for `test` if you have it. The rule that chooses:

  1. A sentence stays out when it has a number, a symbol, letters of another script or fewer than four words (characters
     where a language is written without spaces).
  2. A person's recording of it has to last 4 to 10 s. A language with too few of those takes 3 to 12 s, then 3 to 15 and 3 to
     18 (`person_s`). Of several recordings one is taken, by the hash of its file name.
  3. The order is the sha256 of a fixed word, the language's folder and the sentence's number. `dev` comes first, and `test`
     only when `dev` runs short.
  4. The first 24 are the first look, the next 24 the second. With under 48 there is one look. Under 24 the language has none,
     and its answer is "not shown".

Anybody with the same download gets the same sentences, and nobody picked one.

YOUR OWN FILE is JSONL, a sentence a line: {"language": "japanese", "text": "...", "audio": "clip.flac"}. The languages are
named as in src/language_text.py. `audio` is a recording of a person who reads the sentence, beside the file or with a whole
path. It is needed: it shows that the recognisers can score the language, and how long the sentence takes. The order is the
file's. Steps 1 and 4 hold here too, and a line that stays out is named with the reason.

ONE LIST, ONE HASH. lines.json has the hash of the list: sentences, recordings and looks. Every test record names it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import language_text as lt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000                    # FLEURS counts samples at this rate
EDGE_S = 0.12                   # silence that stays at each end of a clip that is read


def sha(x: str | bytes) -> str:
    return hashlib.sha256(x.encode("utf-8") if isinstance(x, str) else x).hexdigest()


def outside(p: Path) -> Path:
    p = Path(p).expanduser().resolve()
    if p == ROOT or ROOT in p.parents:
        raise SystemExit(f"{p} is inside this repository: sentences and sound must never land there")
    return p


def line_id(language: str, digest: str) -> str:
    return f"{lt.LANGUAGES[language].whisper}-{digest[:12]}"


# ------------------------------------------------------------------------------------------------------- google/fleurs
def read_tsv(p: Path) -> list[dict]:
    """Number of the sentence, file, the sentence as written, the same folded, characters, samples, gender. The file has no
    header, so every row is checked."""
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        f = line.split("\t")
        if len(f) < 6 or not f[0].isdigit() or not f[1].endswith(".wav") or not f[-2].isdigit():
            raise SystemExit(f"{p}:{n} is not a row of FLEURS (number, file, sentence, folded, characters, samples, gender)")
        out.append({"number": int(f[0]), "file": f[1], "text": f[2].strip(), "person_s": int(f[-2]) / RATE})
    return out


def choose(rows: dict[str, list[dict]], language: str, n: int, s: dict) -> tuple[list[dict], dict]:
    """The first `n` sentences of a language by the rule above, and how many stayed out for each reason."""
    folder, best = lt.LANGUAGES[language].fleurs, ([], {})
    for low, high in s["person_s"]:
        picked, seen, why = [], set(), Counter()
        for part in ("dev", "test"):
            by_number: dict[int, list[dict]] = {}
            for r in rows.get(part, []):
                by_number.setdefault(r["number"], []).append(r)
            pool = []
            for number, recs in by_number.items():
                text, fits = recs[0]["text"], [r for r in recs if low <= r["person_s"] <= high]
                reason = ("it is in dev too" if number in seen else lt.refuse(text, language)
                          or ("no recording of a fitting length" if not fits else
                              "it is too short" if len(lt.units(text, language)) < s["shortest"] else None))
                if reason:
                    why[reason] += 1
                    continue
                pool.append({**min(fits, key=lambda r: sha(r["file"])), "part": part, "digest": sha(f"{s['order_word']}|{folder}|{number}")})
            seen |= set(by_number)
            picked += sorted(pool, key=lambda r: r["digest"])
            if len(picked) >= n:
                break
        if len(picked) >= n:
            return picked[:n], {"person_s": [low, high], "left_out": dict(why)}
        if len(picked) > len(best[0]):
            best = picked, {"person_s": [low, high], "left_out": dict(why)}
    return best


def recordings(fleurs: Path, folder: str, part: str, names: set[str]) -> dict[str, bytes]:
    """The named recordings, from an unpacked folder or straight out of the archive. Nothing is unpacked to the disk."""
    base, out = fleurs / "data" / folder / "audio", {}
    for n in names:
        if (base / part / n).is_file():
            out[n] = (base / part / n).read_bytes()
    left, archive = names - set(out), base / f"{part}.tar.gz"
    if left and archive.is_file():
        with tarfile.open(archive, "r|gz") as tar:
            for m in tar:
                if m.isfile() and (n := Path(m.name).name) in left:
                    out[n] = tar.extractfile(m).read()
                    left.discard(n)
                    if not left:
                        break
    if left:
        raise SystemExit(f"{len(left)} chosen recordings of {folder}/{part} are not under {base}: is the download whole?")
    return out


def from_fleurs(fleurs: Path, languages: list[str], s: dict) -> tuple[list[dict], dict, dict]:
    rows, about, files = [], {}, {}
    for language in languages:
        folder, tables = lt.LANGUAGES[language].fleurs, {}
        for part in ("dev", "test"):
            if (p := fleurs / "data" / folder / f"{part}.tsv").is_file():
                tables[part] = read_tsv(p)
                files[f"{folder}/{part}.tsv"] = sha(p.read_bytes())
        if not tables:
            about[language] = {"chosen": 0, "why": f"no data/{folder}/dev.tsv under {fleurs}"}
            continue
        got, why = choose(tables, language, 2 * s["lines"], s)
        about[language] = {"chosen": len(got), **why}
        rows += [{"language": language, **{k: g[k] for k in ("text", "digest", "file", "part", "person_s")}, "folder": folder} for g in got]
    return rows, about, files


# ------------------------------------------------------------------------------------------------------- your own file
def from_own(path: Path, s: dict) -> tuple[list[dict], dict, dict]:
    rows, about, seen, had = [], {}, set(), {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            language, text, audio = r["language"], r["text"].strip(), Path(path).parent / r["audio"]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise SystemExit(f"{path}:{n}: each line is {{\"language\": ..., \"text\": ..., \"audio\": ...}} ({type(e).__name__}: {e})") from None
        if language not in lt.LANGUAGES:
            raise SystemExit(f"{path}:{n}: {language!r} is not a language that this check knows: {', '.join(lt.LANGUAGES)}")
        a = about.setdefault(language, {"chosen": 0, "left_out": {}})
        why = (lt.refuse(text, language) or ("it is too short" if len(lt.units(text, language)) < s["shortest"] else None)
               or ("it is there twice" if (language, text) in seen else None) or (None if audio.is_file() else f"no recording at {audio}"))
        seen.add((language, text))
        if why:
            print(f"  line {n} ({language}) stays out: {why}")
            a["left_out"][why.split(" at ")[0]] = a["left_out"].get(why.split(" at ")[0], 0) + 1
            continue
        had[language] = had.get(language, 0) + 1
        if had[language] <= 2 * s["lines"]:
            a["chosen"] += 1
            rows.append({"language": language, "text": text, "digest": sha(f"{language}|{text}"), "file": str(audio), "part": "own", "person_s": None})
    return rows, about, {path.name: sha(path.read_bytes())}


# ----------------------------------------------------------------------------------------------------------- the list
def material(lines: list[dict]) -> str:
    """One hash over what the models read and what they are held against."""
    return sha("\n".join(sorted(f"{x['id']}|{x['language']}|{x['look']}|{sha(x['text'])}|{x['person_sha256']}" for x in lines)))


def write_lines(out: Path, rows: list[dict], about: dict, files: dict, source: dict, s: dict, fleurs: Path | None) -> dict:
    import soundfile as sf

    from audio_trim import trim_edges
    from audio_uri import write_flac
    from row_clips import write_whole
    per, lines, sound = s["lines"], [], {}
    for language in about:
        mine = [r for r in rows if r["language"] == language]
        if len(mine) < per:
            about[language].update(chosen=len(mine), looks=0)
            about[language].setdefault("why", f"{len(mine)} fitting sentences, and {per} are needed")
            continue
        looks = 2 if len(mine) >= 2 * per else 1
        about[language].update(chosen=looks * per, looks=looks)
        mine = mine[:looks * per]
        for part in {r["part"] for r in mine} - {"own"}:
            sound.update({(language, part, k): v for k, v in recordings(fleurs, lt.LANGUAGES[language].fleurs, part, {r["file"] for r in mine if r["part"] == part}).items()})
        for i, r in enumerate(mine):
            raw = sound.pop((language, r["part"], r["file"]), None) or Path(r["file"]).read_bytes()
            y, rate = sf.read(io.BytesIO(raw), dtype="float32")
            y = y.mean(axis=1) if y.ndim > 1 else y
            if r["person_s"] is not None and abs(len(y) / rate - r["person_s"]) > 0.05:
                raise SystemExit(f"{language} {r['file']}: the recording lasts {len(y) / rate:.2f} s and its row says {r['person_s']:.2f}")
            y, cut = trim_edges(y, rate, max_edge_s=EDGE_S)
            if not len(y):
                raise SystemExit(f"{language} {r['file']}: the recording is empty")
            x = {"id": line_id(language, r["digest"]), "language": language, "look": 1 + i // per, "text": r["text"],
                 "person_s": round(cut["raw_s"], 3), "person_speech_s": cut["trimmed_s"], "person_sha256": sha(raw)}
            write_flac(out / "people" / x["id"], y, rate)
            lines.append(x)
    if len({x["id"] for x in lines}) != len(lines):
        raise SystemExit("two sentences have one id")
    said = {"key": key_of(source, files, s), "source": source, "files": files, "settings": s, "languages": about, "lines": len(lines), "sha256": material(lines)}
    write_whole(out / "lines.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    write_whole(out / "lines.json", json.dumps(said, indent=1, ensure_ascii=False) + "\n")
    return said


def key_of(source: dict, files: dict, s: dict) -> str:
    return sha(json.dumps([source, files, s], sort_keys=True))


def load(out: Path) -> tuple[list[dict], dict]:
    """The list, refused when it is not the one its hash names."""
    try:
        lines = [json.loads(x) for x in (out / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
        about = json.loads((out / "lines.json").read_text(encoding="utf-8"))
        whole = material(lines) == about["sha256"]
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"{out} has no whole list of sentences ({type(e).__name__}): run src/language_lines.py") from None
    if not whole:
        raise SystemExit(f"{out / 'lines.jsonl'} is not the list that lines.json names: delete both, and choose again")
    return lines, about


def prepare(out: Path, s: dict, fleurs: Path | None = None, own: Path | None = None) -> dict:
    """The list under `out`: the one that is there when it was made from the same files by the same settings, or a new one."""
    out = outside(out)
    if own:
        rows, about, files = from_own(own, s)
        source = {"what": "your own sentences"}
    else:
        rows, about, files = from_fleurs(fleurs, list(lt.LANGUAGES), s)
        source = {"what": "google/fleurs", "licence": "CC BY 4.0"}
        if not files:
            raise SystemExit(f"{fleurs} has none of FLEURS' languages under data/ (docs/commands.md says how to download them)")
    try:
        lines, there = load(out)
        if there["key"] == key_of(source, files, s) and all((out / "people" / f"{x['id']}.flac").is_file() for x in lines):
            return there
    except SystemExit:
        pass
    return write_lines(out, rows, about, files, source, s, fleurs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fleurs", type=Path, help="google/fleurs, as downloaded: the folder that holds data/")
    ap.add_argument("--own", type=Path, help="your own sentences, JSONL")
    ap.add_argument("--settings", type=json.loads, required=True, help="[languages.sentences] with `lines`, as JSON")
    ap.add_argument("--out", type=Path, required=True, help="a folder outside this repository")
    a = ap.parse_args()
    if bool(a.fleurs) == bool(a.own):
        ap.error("give --fleurs or --own")
    said = prepare(a.out, a.settings, a.fleurs, a.own)
    print(f"{said['lines']} sentences from {said['source']['what']}, sha256 {said['sha256']}")
    for language, x in said["languages"].items():
        print(f"  {language:11s} {x['chosen']:3d} sentences, {x['looks']} look{'s' * (x['looks'] != 1)}" + (f": {x['why']}" if x.get("why") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

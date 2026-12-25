#!/usr/bin/env python3
"""The recipe, as one pipeline: Common Voice in, a gated, heard Hong Kong Cantonese voice out.

    python recipe.py check                       what is set, built and importable; runs nothing heavy
    python recipe.py select                      1. yue, zh-HK and the donor's clips; decode to 24 kHz FLAC
    python recipe.py cleanup                     2. Sidon > dynamics > energy, edges > trim [> pad]; audio + encode
    python recipe.py sets                        3. the trainer's jsonl: yue + zh-HK (language), donor (speaker)
    python recipe.py train-lang                  4a. language phase from the public base
    python recipe.py train-spk                   4b. speaker phase, one voice
    python recipe.py bake                        5. the chosen voice rows into the export
    python recipe.py row-start                   5a. a Mandarin row for this model ([language_row].add): the model as it is, and the untouched
                                                 base with your voice, both converted
    python recipe.py row-lines                   5b. the sentences that the row learns from
    python recipe.py row-clips                   5c. the base reads them in Mandarin, in your voice; recognisers sort the clips
    python recipe.py row-train                   5d. the row's own numbers are trained, and nothing else
    python recipe.py row-choose                  5e. which saved step is used, by a written rule. An error when none may be ([language_row.choice])
    python recipe.py convert                     6. GGUF q8_0 for Qwen-TTS Studio, of the model with the row
    python recipe.py render                      7a. first draws: held-out short lines and long prose, candidate and v0.0.1
    python recipe.py gate                        7b. the release gate's Part A, per voice
    python recipe.py card                        7c. the checkpoint card, per voice
    python recipe.py languages                   7d. every language that a model file lists, against the untouched base; each
                                                 gets pass, veto or not shown ([languages]). --files: these model files
    python recipe.py endings                     7e. does a file lose the last words of long pieces? The 4-bit file against its
                                                 8-bit file, the 8-bit file against v0.0.1 ([endings]). --files, --q8: as above
    python recipe.py pages                       8. the listening pages (skips redrawn, by paragraph, blind, rated)
    python recipe.py listened --code CODE        8b. a page's answers. Then the owner decides: --accept ARM or --reject ARM, --why REASON
    python recipe.py ready                       9. BEFORE YOU PUBLISH: every file, voice and test in one table, and what is still to do,
                                                 in order. An error until nothing is missing, stale or rejected
    python recipe.py score                       after 4a/4b: every saved step-<N> of a phase scored from disk ([score])
    python recipe.py status                      the store's layers

    python recipe.py run --profile 1_7b          ONE COMMAND: check, select, cleanup, sets, train-lang, train-spk, bake, the five
                                                 row- stages above, convert, verify, languages, in order. It resumes after the
                                                 last finished stage, and always checks again. What is missing is named before
                                                 anything is trained
    python recipe.py verify --profile 1_7b       the build's SHA256SUMS against the profile's recorded release hashes
    python recipe.py run --profile v0_0_6        v0.0.6: a Mandarin row added to the released v0.0.5 (docs/rebuild-v0.0.6.md).
                                                 The same stages one by one: row-start, row-lines, row-clips, row-train,
                                                 row-package, row-convert, row-verify, each with --profile v0_0_6
    python recipe.py row-verify --profile v0_0_6 --files FILE...
                                                 files you downloaded or made, against the hashes in the profile: the
                                                 adapter's four, qwen-talker-...q8_0.gguf or q4_0, and the sound codec
    python recipe.py requant-check --profile 1_7b --q8 FILE
                                                 the Q4_0 talker rebuilt from a published q8_0 file alone, checked

Every stage takes --dry-run (print what it would run and exit) and --config (default recipe.toml beside this file).
--profile NAME applies [profile.NAME] from the config over its tables (PROFILES below).
All hyperparameters, thresholds and paths are in recipe.toml; nothing here is a number of the recipe.

WHERE THINGS GO. Everything the recipe writes lands under [paths].work, which must be outside this repository: audio,
codes, transcripts, weights and listening pages may never enter it (scripts/check_clean_room.py). Every stage writes
a record to <work>/records/<stage>.json (commands, inputs' sha256, this repository's commit) and logs to
<work>/logs/<stage>.log, created before anything runs so a stage that cannot log refuses instead of running blind.

WHAT THE STAGES NEED. select: CV_ROOT or an MDC archive, and DONOR_IDS. cleanup: SIDON_MODELS and a GPU. train-*: the
base model and a GPU with [train].min_free_mib free (refused only on a MEASURED value below it: nvidia-smi, retried,
then torch; if nothing can measure, a WARNING and the stage proceeds, recorded as card_free). bake: VOICE_SOURCE. convert: the GGUF runtime
(scripts/build_gguf_runtime.sh). row-start: the base model and the runtime (and V005_ADAPTER for v0_0_6). row-lines: the zh-HK
archive. row-clips: a GPU, the runtime, Qwen3-ASR and SenseVoice. row-train: a GPU. row-choose: as row-clips, and Whisper. languages: a GPU, the runtime, Qwen3-ASR, Whisper and
SenseVoice, FLEURS_ROOT or LANGUAGE_LINES, and for Cantonese BASELINE_GGUF. endings: a GPU, the runtime, Qwen3-ASR and
SenseVoice, EVAL_PROSE, and for the 8-bit file BASELINE_GGUF. render/gate/card/pages: BASELINE_GGUF, EVAL_LINES, EVAL_PROSE and the evaluation
models (README). Stages are not chained: run them in order, read each one's record, then the next.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
TRAINER = ROOT / "trainer" / "sft_12hz_lora_mlflow.py"
SETS = ("language", "zhhk", "speaker")          # the data sets, each selected and cleaned on its own
CARD_LAYERS = (("energy", {}), ("f0", {}), ("g2p", {}), ("align", {"aligner": "sensevoice-ctc"}),
               ("syllables", {"contour": "voiced"}))

try:
    import tomllib
except ModuleNotFoundError:                     # Python 3.10
    import tomli as tomllib


# ---------------------------------------------------------------------------------------------------- configuration
def expand(value: str) -> str:
    """${VAR} from the environment and ~. A path naming an unset variable is unset as a whole (""), so a stage that
    needs it refuses rather than writing to a half-expanded path like /canto-store."""
    names = re.findall(r"\$\{(\w+)\}", value)
    if any(not os.environ.get(n) for n in names):
        return ""
    return os.path.expanduser(re.sub(r"\$\{(\w+)\}", lambda m: os.environ[m.group(1)], value))


class Recipe:
    def __init__(self, config: Path, dry: bool, profile: str | None = None):
        self.cfg, self.prof = load_profile(tomllib.loads(config.read_text(encoding="utf-8")), profile)
        self.config_path = config
        self.dry = dry
        self.profile = profile
        check_register(self.cfg)
        self.paths = {k: expand(v) for k, v in self.cfg["paths"].items()}
        self.py = self.paths.get("python") or sys.executable

    def path(self, name: str, env_hint: str | None = None) -> Path:
        """A configured path, or a refusal naming what to set. In a dry run an unset path prints as <name>."""
        v = self.paths.get(name, "")
        if v:
            p = Path(v)
            if name in ("work", "store") and str(p.resolve()).startswith(str(ROOT)):
                raise SystemExit(f"[paths].{name} = {p} is inside this repository; the recipe writes data there")
            return p
        hint = env_hint or re.findall(r"\$\{(\w+)\}", self.cfg["paths"].get(name, "")) or ["it in recipe.toml"]
        if self.dry:
            return Path(f"<{name}: set {hint[0] if isinstance(hint, list) else hint}>")
        raise SystemExit(f"[paths].{name} is not set: set {hint[0] if isinstance(hint, list) else hint}")

    @property
    def work(self) -> Path:
        return self.path("work")

    def env(self, **extra) -> dict:
        e = dict(os.environ)
        e["CANTO_STORE"] = str(self.path("store"))
        if self.paths.get("base_model") and not e.get("TTS_BASE_MODEL"):
            e["TTS_BASE_MODEL"] = self.paths["base_model"]
        e.update({k: str(v) for k, v in extra.items()})
        return e

    # ------------------------------------------------------------------------------------------------ running
    def log(self, stage: str) -> Path:
        p = self.work / "logs" / f"{stage}.log"
        if not self.dry:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            if not os.access(p, os.W_OK):
                raise SystemExit(f"{p} is not writable; refusing to run a stage that cannot log")
        return p

    def run(self, stage: str, cmd: list, cwd: Path | None = None, env: dict | None = None) -> None:
        cmd = [str(c) for c in cmd]
        print("$ " + shlex.join(cmd), flush=True)
        if self.dry:
            return
        log = self.log(stage)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] $ {shlex.join(cmd)}\n")
            fh.flush()
            p = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, env=env or self.env(), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line)
                fh.write(line)
            rc = p.wait()
            fh.write(f"[rc {rc}]\n")
        if rc:
            raise SystemExit(f"{stage}: exit {rc} from {cmd[1] if len(cmd) > 1 else cmd[0]} (log {log})")

    def record(self, stage: str, rec: dict) -> None:
        rec = {"stage": stage, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "recipe_commit": code_commit(),
               "config_sha256": sha256(self.config_path), "settings_sha256": settings_id(self), "profile": self.profile, **rec}
        if self.dry:
            return
        print(json.dumps(rec, indent=1, ensure_ascii=False, default=str))
        p = self.work / "records" / f"{stage}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    def record_quiet(self, stage: str, rec: dict) -> None:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.record(stage, rec)

    def store(self):
        """The store modules, with CANTO_STORE set before store.py reads it."""
        os.environ["CANTO_STORE"] = str(self.path("store"))
        sys.path.insert(0, str(SRC))
        import store as st
        import steps  # noqa: F401  (registers the steps)
        import cli
        return st, cli


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


_READ = {}                                          # a model is 4 GB: a file is read once in a run, and again when it has changed


def file_id(f: Path) -> str | None:
    """A file's sha256, or None when it is not there."""
    if not Path(f).is_file():
        return None
    at = Path(f).stat()
    key = (str(Path(f).resolve()), at.st_ino, at.st_size, at.st_mtime_ns)
    if key not in _READ:
        _READ[key] = sha256(f)
    return _READ[key]


def weights_sha256(d: Path) -> dict[str, str]:
    """sha256 of every *.safetensors in a checkpoint directory: what a stage's weights are, for verify."""
    return {f.name: file_id(f) for f in sorted(Path(d).glob("*.safetensors"))}


JUDGE = ("eval", "gate", "languages", "endings", "pages", "set_aside", "score")


def settings_id(r: Recipe) -> str:
    """One sha256 for the settings, but for those that their own stages compare (`made_of`) and those that only judge finished files."""
    own = JUDGE if "candidates" in r.prof else (*JUDGE, "language_row", "convert")
    return hashlib.sha256(json.dumps({k: v for k, v in r.cfg.items() if k not in own}, sort_keys=True, default=str).encode()).hexdigest()


def code_commit() -> str:
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "") if head else "unknown"
    except OSError:
        return "unknown"


MODEL_SIZES = ("1b7", "0b6")                    # the values tts_model_size takes in a Qwen3-TTS config.json


def model_size(r: Recipe) -> str:
    """[train].model_size: which base the build trains, 1b7 unless set. Every size check reads it from here."""
    size = r.cfg["train"].get("model_size", "1b7")
    if size not in MODEL_SIZES:
        raise SystemExit(f"[train].model_size = {size!r}: use one of {', '.join(MODEL_SIZES)}")
    return size


def require_size(cfg: dict, want: str, where) -> None:
    """Refuse a config whose tts_model_size is not `want`. A MISSING key is refused too, never assumed: Qwen-TTS
    Studio's converter defaults a missing size to 0b6, which mislabels a 1.7B model silently."""
    got = cfg.get("tts_model_size")
    if got is None:
        raise SystemExit(f"{where}: config.json has no tts_model_size (the converter would assume '0b6'); "
                         f"[train].model_size is {want!r}")
    if got != want:
        raise SystemExit(f"{where}: tts_model_size {got!r}, not {want!r} ([train].model_size)")


def card_memory():
    """src/card_memory.py: nvidia-smi with retries, then torch in a subprocess; refuses only on a measured value."""
    sys.path.insert(0, str(SRC))
    import card_memory as cm
    return cm


SPEAKER_SETS = ("speaker",)                      # the only [data] sets that may opt in to the register filter


def check_register(cfg: dict) -> None:
    """Refuse a language-phase set configured with the register filter (require_colloquial = true).

    The filter keeps only transcripts carrying a colloquial Cantonese marker. That drops formal written Chinese,
    idioms, place names and short phrases which the speakers read in Cantonese: the material a model reading books and
    news needs. It never applies to language data. Every [data] set except the speaker set is language data, including
    any set added later, so the check walks all of them rather than a list of known names."""
    bad = [w for w, d in cfg.get("data", {}).items()
           if isinstance(d, dict) and d.get("require_colloquial") and w not in SPEAKER_SETS]
    if bad:
        raise SystemExit("[data." + "], [data.".join(bad) + "]: require_colloquial = true on a language set. The "
                         "register filter drops formal written Chinese, idioms, place names and short phrases read in "
                         "Cantonese, and never applies to language data; it is an opt-in for [data.speaker] only")


def check_preselected_register(which: str, sel: Path) -> None:
    """A language set given already selected must not have been selected with the register filter. Its selector's
    selection.json says; a set without one cannot be checked, which is printed, not assumed."""
    if which in SPEAKER_SETS:
        return
    meta = sel / "selection.json"
    if not meta.is_file():
        print(f"NOTE {which}: {sel} has no selection.json, so whether it was selected with the register filter "
              "cannot be checked")
        return
    if json.loads(meta.read_text(encoding="utf-8")).get("filters", {}).get("require_colloquial"):
        raise SystemExit(f"{which}: {meta} records require_colloquial = true. A language set must not be selected "
                         "with the register filter; re-select it without one")


def flag(name: str, on: bool) -> str:
    return f"--{name}" if on else f"--no-{name}"


# ---------------------------------------------------------------------------------------------------- 1. select
def source_of(r: Recipe, which: str) -> tuple[str, str, str]:
    """Where a set comes from: (a folder that is already selected, a Common Voice folder, an MDC archive). The first that is not
    empty is used."""
    d = r.cfg["data"][which]
    pre = r.paths.get(d["selected_dir"], "") if d.get("selected_dir") else ""
    if d.get("archive"):            # zh-HK: Common Voice 27.0, MDC only
        return pre, "", r.paths.get(d["archive"]) or ""
    # The speaker set may come from another release (v0.0.1's 343 clips did): speaker_* paths, else the language's.
    pick = lambda k: (r.paths.get(f"speaker_{k}") if which == "speaker" else "") or r.paths.get(k) or ""  # noqa: E731
    return pre, pick("cv_root"), pick("mdc_archive")


def stage_select(r: Recipe) -> None:
    out = {}
    for which in SETS:
        d = r.cfg["data"][which]
        sel, data = r.work / "data" / which / "selected", r.work / "data" / which
        pre, cv, mdc = source_of(r, which)
        if d.get("archive") and not pre:           # refuses, naming the variable, when it is not set
            mdc = str(r.path(d["archive"]))
        locale = d.get("locale", r.cfg["data"]["language"]["locale"])
        common = ["--splits", *d["splits"], "--min-duration", d["min_duration"], "--max-duration", d["max_duration"],
                  "--gender", d["gender"], flag("require-colloquial", d.get("require_colloquial", False)),
                  flag("drop-down-voted", d["drop_down_voted"]), "--seed", d["seed"], "--out-dir", sel]
        if pre:                                    # already selected: audio/ + transcripts.tsv, ingest only
            sel = Path(pre)
            print(f"{which}: pre-selected at {sel} ([paths].{d['selected_dir']}); its selector is not run")
            if not r.dry and not ((sel / "audio").is_dir() and (sel / "transcripts.tsv").is_file()):
                raise SystemExit(f"{sel} is not a selector output (audio/ and transcripts.tsv)")
            if not r.dry:
                check_preselected_register(which, sel)
        elif which == "speaker":
            common += ["--client-id-file", r.path("donor_ids")]
        if pre:
            pass
        elif mdc and not cv:                         # a Mozilla Data Collective archive
            r.run("select", [r.py, SRC / "select_mdc.py", "--archive", mdc, "--locale", locale, *common])
        else:                                      # the Hugging Face mirror layout; refuses naming CV_ROOT if unset
            cv = cv or str(r.path("cv_root"))
            if r.dry:
                print(f"  (with CV_ROOT={cv})")
            r.run("select", [r.py, SRC / "select_common_voice.py", *common], env=r.env(CV_ROOT=cv))
        r.run("select", [r.py, SRC / "ingest_recordings.py", "--audio-dir", sel / "audio", "--transcripts",
                         sel / "transcripts.tsv", "--speaker-id", d["speaker_id"], "--out-dir", data, "--subdir", "audio",
                         "--out-jsonl", "raw.jsonl", "--min-duration", d["ingest_min_duration"],
                         "--max-duration", d["ingest_max_duration"],
                         *(["--trim-silence"] if d.get("ingest_trim_silence") else [])])
        manifest = data / "raw.jsonl"
        if r.dry:
            continue
        n = sum(1 for _ in manifest.open(encoding="utf-8"))
        out[which] = {"pre_selected": bool(pre), "selected_dir": str(sel),
                      "transcripts_sha256": sha256(sel / "transcripts.tsv"),
                      "selection_ran": "no: given pre-selected" if pre else "yes",
                      "manifest": str(manifest), "manifest_sha256": sha256(manifest), "clips": n,
                      "expect_clips": d.get("expect_clips"),
                      "matches_expectation": None if d.get("expect_clips") is None else n == d["expect_clips"]}
        if d.get("expect_clips") is None:
            print(f"NOTE {which}: {n} clips; no expected count is recorded for this set")
        elif n != d["expect_clips"]:
            print(f"NOTE {which}: {n} clips, the lab's set had {d['expect_clips']} (reported, not refused)")
    r.record("select", {"sets": out})


# ---------------------------------------------------------------------------------------------------- 2. cleanup
def coll_names(r: Recipe, which: str) -> dict:
    raw = r.cfg["data"][which]["collection"]
    final = r.cfg["sets"]["parts"][which]["from_step"]
    return {"raw": raw, "sidon": f"{raw}-sidon1", "dyn": f"{raw}-sidon1-dyn1", "final": f"{raw}-sidon1-dyn1-{final}1",
            "final_step": final}


def cleanup_plan(r: Recipe, which: str) -> list[tuple[str, str, dict]]:
    c, cu = coll_names(r, which), r.cfg["cleanup"]
    sidon = {**cu["sidon"], "models": str(r.path("sidon_models"))}
    steps = ["energy", "edges", "trim"] + (["pad"] if which in cu["pad_sets"] else [])
    if c["final_step"] not in steps:
        raise SystemExit(f"[sets.parts].{which}.from_step = {c['final_step']} is not run on the {which} set")
    plan = [(c["raw"], "ingest", {"manifest": str(r.work / "data" / which / "raw.jsonl")}),
            (c["raw"], "sidon", sidon), (c["sidon"], "derive from sidon", {}), (c["sidon"], "dynamics", cu["dynamics"]),
            (c["dyn"], "derive from dynamics (raw_path carried)", {})]
    plan += [(c["dyn"], s, cu["trim"] if s == "trim" else {}) for s in steps]
    plan += [(c["final"], f"derive from {c['final_step']}", {}), (c["final"], "audio", {}),
             (c["final"], "encode", cu["encode"])]
    return plan


def stage_cleanup(r: Recipe) -> None:
    if r.dry:
        for which in SETS:
            for coll, step, params in cleanup_plan(r, which):
                print(f"would run  {coll:28s} {step:40s} {json.dumps(params)}")
        return
    st, cli = r.store()
    jobs = r.cfg["cleanup"]["jobs"]
    out = {}

    def derived(of: str, step: str, name: str, extra: dict | None = None):
        """The clips of `of` at the files `step` made, errored clips left out on purpose."""
        bad = frozenset(c for c, x in st.Store(of).records(step, errors="keep").items() if "error" in x)
        rows, meta = cli.repaired_rows(of=of, step=step, exclude=bad)
        if extra:
            rows = [{**x, **extra.get(x["clip_id"], {})} for x in rows]
        d = st.Store(name)
        d.ingest(rows, meta)
        return d, len(bad)

    for which in SETS:
        c, cu = coll_names(r, which), r.cfg["cleanup"]
        manifest = r.work / "data" / which / "raw.jsonl"
        rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
        raw = st.Store(c["raw"])
        raw.ingest([{"clip_id": f"{c['raw']}-{Path(x['audio']).stem}", "path": x["audio"], "text": x["text"],
                     "kind": "raw", "speaker": x.get("speaker_id")} for x in rows],
                   {"what": f"the {which} set, {manifest.name}", "manifest_sha256": sha256(manifest),
                    "licence": "CC-0", "kind": "raw"})
        raw.run(st.REGISTRY["sidon"], params={**cu["sidon"], "models": str(r.path("sidon_models"))}, jobs=1)
        s1, e1 = derived(c["raw"], "sidon", c["sidon"])
        s1.run(st.REGISTRY["dynamics"], params=cu["dynamics"], jobs=jobs)
        raw_path = {cid: x["raw_path"] for cid, x in s1.records("ingest").items()}
        dyn, e2 = derived(c["sidon"], "dynamics", c["dyn"], {cid: {"raw_path": p} for cid, p in raw_path.items()})
        for step in ["energy", "edges", "trim"] + (["pad"] if which in cu["pad_sets"] else []):
            dyn.run(st.REGISTRY[step], params=cu["trim"] if step == "trim" else None, jobs=jobs)
        fin, e3 = derived(c["dyn"], c["final_step"], c["final"])
        fin.run(st.REGISTRY["audio"], jobs=2)
        fin.run(st.REGISTRY["encode"], params=cu["encode"], jobs=1)
        sid = raw.records("sidon", errors="keep")
        ok = [x for x in sid.values() if "error" not in x]
        out[which] = {"collections": c, "refs": {k: st.Store(v).refs() for k, v in c.items() if k != "final_step"},
                      "clips": len(sid), "sidon_errors": len(sid) - len(ok), "errors_dropped_at": [e1, e2, e3],
                      "env_corr_under": sum(x["env_corr"] < cu["env_corr_min"] for x in ok),
                      "length_changed": sum(not x["same_length"] for x in ok)}
    r.record("cleanup", out)


# ---------------------------------------------------------------------------------------------------- 3. sets
def stage_sets(r: Recipe) -> None:
    """One part per data set (cli.training_set, the Sidon exclusions on each), then each training set as its parts
    concatenated in the order [sets.train] names them: the language set is the yue rows, then the zh-HK rows, as
    v0.0.5's was."""
    out = {"parts": {}, "train": {}}
    parts = r.cfg["sets"]["parts"]
    for which in SETS:
        c, d = coll_names(r, which), r.cfg["data"][which]
        dest = r.work / "sets" / parts[which]["file"]
        if r.dry:
            print(f"would write {dest} from {c['final']} (ingest, audio, encode), speaker_id {d['speaker_id']}, "
                  f"excluding {c['raw']}'s sidon errors and env_corr < {r.cfg['cleanup']['env_corr_min']}")
            continue
        st, cli = r.store()
        rec = st.Store(c["raw"]).records("sidon", errors="keep")
        bad = frozenset(cid for cid, x in rec.items() if "error" in x or x["env_corr"] < r.cfg["cleanup"]["env_corr_min"])
        have = set(st.Store(c["final"]).records("ingest"))
        n = cli.training_set(c["final"], dest, speaker_id=d["speaker_id"], exclude=frozenset(bad & have))
        out["parts"][which] = {"file": str(dest), "rows": n, "excluded": len(bad & have), "sha256": sha256(dest),
                               "collection": c["final"], "expect_rows": d.get("expect_rows")}
        if d.get("expect_rows") and n != d["expect_rows"]:
            print(f"NOTE {which}: {n} rows, the lab's set had {d['expect_rows']} (reported, not refused)")
    for name, t in r.cfg["sets"]["train"].items():
        dest = r.work / "sets" / t["file"]
        srcs = [r.work / "sets" / parts[w]["file"] for w in t["parts"]]
        if r.dry:
            print(f"would write {dest} = " + " + ".join(str(x) for x in srcs) + " (concatenated, in this order)")
            continue
        with dest.open("w", encoding="utf-8", newline="\n") as w:
            for f in srcs:
                w.write(f.read_text(encoding="utf-8"))
        out["train"][name] = {"file": str(dest), "parts": t["parts"], "sha256": sha256(dest),
                              "rows": sum(out["parts"][w]["rows"] for w in t["parts"])}
    r.record("sets", out)


# ---------------------------------------------------------------------------------------------------- 4. training
def recipe_flags(t: dict) -> list:
    keys = ("batch_size", "gradient_accumulation_steps", "lr", "num_epochs", "warmup_ratio", "lora_rank", "lora_alpha",
            "checkpoint_every_epochs", "checkpoint_every_steps", "sub_talker_weight", "attn_implementation", "seed")
    if "seed" not in t:
        raise SystemExit("[train].seed is not set: an unseeded build cannot be reproduced (the trainer shuffles and "
                         "initialises LoRA at random without it)")
    flags = [x for k in keys for x in (f"--{k}", t[k])]
    flags += ["--copy_speech_tokenizer"] if t.get("copy_speech_tokenizer") else []
    return flags + (["--fast_kernels"] if t.get("fast_kernels") else [])   # exploration only


def language_flags(r: Recipe) -> list:
    """[train.languages] as the trainer's plan file, with the replay rows. Both phases get the same flags: a phase
    trained without them would train its rows with no language again, and rehearse nothing."""
    t = r.cfg["train"]
    plan, share = t.get("languages"), t.get("replay_share", 0)
    if plan is None:
        if share:
            raise SystemExit("[train].replay_share needs a [train.languages] table")
        return []
    f = r.work / "train" / "language-plan.json"
    if not r.dry:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    return ["--language_plan", f] + (["--replay_jsonl", r.path("replay_set"), "--replay_share", share] if share else [])


def same_languages(r: Recipe) -> None:
    """Refuse a speaker phase under another plan than the language phase it starts from: its rows would train on other
    prompts than the ones that phase taught."""
    f = r.work / "records" / "train-lang.json"
    if r.dry or not f.is_file():
        return
    was = (json.loads(f.read_text(encoding="utf-8")).get("languages") or {}).get("plan")
    now = r.cfg["train"].get("languages")
    if was != now:
        raise SystemExit(f"[train.languages] is {now}, and the language phase trained with {was} ({f}): both phases take "
                         "the same plan")


def mlflow_run_id(db: Path) -> str | None:
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            row = con.execute("select run_uuid from runs order by start_time desc limit 1").fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def train(r: Recipe, phase: str, init: Path, data: Path, extra: list) -> dict:
    t = r.cfg["train"]
    out = r.work / "train" / phase
    db = r.work / "train" / "mlflow.db"
    cmd = [r.py, TRAINER, "--init_model_path", init, "--output_model_path", out, "--train_jsonl", data,
           *recipe_flags(t), "--mlflow_tracking_uri", f"sqlite:///{db}", *extra, *language_flags(r)]
    if not r.dry:
        init_cfg = Path(init) / "config.json"     # refuse a base of the wrong size before the card is spent on it
        if not init_cfg.is_file():
            raise SystemExit(f"{phase}: {init_cfg} is missing, so tts_model_size cannot be checked against "
                             f"[train].model_size {model_size(r)!r}; give a local checkpoint directory, not a hub id")
        require_size(json.loads(init_cfg.read_text(encoding="utf-8")), model_size(r), f"{phase} init {init}")
        if (out / "final_merged").exists():
            raise SystemExit(f"{out}/final_merged exists: phase {phase} is trained already (move it to retrain)")
        if not data.exists():
            raise SystemExit(f"{data} is missing: run `recipe.py sets`")
        card_free = card_memory().check_floor(t["min_free_mib"], "[train].min_free_mib", python=r.py)
        out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r.run(f"train-{phase}", cmd, cwd=TRAINER.parent)
    if r.dry:
        return {}
    cfg = json.loads((out / "final_merged" / "config.json").read_text(encoding="utf-8"))
    rec = {"command": [str(c) for c in cmd], "wall_s": round(time.time() - t0), "data_sha256": sha256(data),
           "mlflow_run_id": mlflow_run_id(db), "card_free": card_free, "tts_model_type": cfg.get("tts_model_type"),
           "tts_model_size": cfg.get("tts_model_size"), "spk_id": cfg.get("talker_config", {}).get("spk_id"),
           "weights_sha256": weights_sha256(out / "final_merged")}
    if t.get("languages") is not None:
        rec["languages"] = {"plan": t["languages"], "replay_share": t.get("replay_share", 0),
                            "replay_sha256": sha256(r.path("replay_set")) if t.get("replay_share") else None,
                            "codec_language_id": cfg["talker_config"]["codec_language_id"]}
    require_size(cfg, model_size(r), f"{phase} export")
    return rec


def stage_train_lang(r: Recipe) -> None:
    rec = train(r, "lang", r.path("base_model"), r.work / "sets" / r.cfg["sets"]["train"]["language"]["file"],
                r.cfg["train"]["language_extra"])
    r.record("train-lang", rec)


def stage_train_spk(r: Recipe) -> None:
    name = r.cfg["train"]["speaker_name"]
    same_languages(r)
    rec = train(r, "spk", r.work / "train" / "lang" / "final_merged",
                r.work / "sets" / r.cfg["sets"]["train"]["speaker"]["file"], ["--speaker_name", name, *r.cfg["train"].get("speaker_extra", [])])
    if not r.dry and rec["spk_id"] != {name: 3000}:
        raise SystemExit(f"the speaker phase exported spk_id {rec['spk_id']}, not {{{name!r}: 3000}}")
    r.record("train-spk", rec)


# ---------------------------------------------------------------------------------------------------- 5-6. voices, GGUF
def export_dir(r: Recipe) -> Path:
    return r.work / "train" / "spk" / "final_merged"


def need_export(r: Recipe) -> None:
    """Refuses, in a sentence, when the trained model is not there."""
    if gone := [f for f in ("model.safetensors", "config.json") if not (export_dir(r) / f).is_file()]:
        raise SystemExit(f"the trained model is gone: {export_dir(r)} has no {' and no '.join(gone)}, and what is still to be done starts from it. Put it back, "
                         "or train it again in a new RECIPE_WORK, with another `key` under [convert]")


def gguf_dir(r: Recipe) -> Path:
    cache = Path(os.environ.get("QWEN_TTS_GGUF_CACHE", os.path.expanduser("~/.qwen-tts-gguf")))
    return cache / r.cfg["convert"]["key"]


def q4_file(r: Recipe) -> Path:
    """The 4-bit talker, in a folder of its own: the renderer takes a folder and the one talker in it."""
    name = f"{r.cfg['convert']['key']}-q4_0"
    return gguf_dir(r).with_name(name) / f"qwen-talker-{name}.gguf"


def voice_audio(r: Recipe) -> dict[str, list[str]]:
    """[bake].voice_audio: NAME = a clip or a list of clips (${VAR} and ~ expanded), for voices derived by the
    target's own speaker encoder. A path naming an unset variable refuses."""
    out = {}
    for name, clips in r.cfg["bake"].get("voice_audio", {}).items():
        clips = [clips] if isinstance(clips, str) else list(clips)
        paths = [expand(c) for c in clips]
        if not all(paths):
            if not r.dry:
                raise SystemExit(f"[bake].voice_audio.{name} names an unset variable: {clips}")
            paths = [p or f"<{c}>" for p, c in zip(paths, clips)]
        out[name] = paths
    return out


def bake_command(r: Recipe) -> list:
    """bake_voices.py's command. A row is copied from [paths].voice_source when its width matches the target's;
    otherwise it is derived from the clips in [bake].voice_audio by the language export's speaker encoder (the
    language phase keeps it; the speaker phase drops it, and no phase trains it)."""
    cmd = [r.py, SRC / "bake_voices.py", "--target", export_dir(r), "--model-size", model_size(r)]
    audio = voice_audio(r)
    if r.paths.get("voice_source") or not audio or set(r.cfg["bake"]["voices"]) - set(audio):
        cmd += ["--source", r.path("voice_source")]
    if audio:
        cmd += ["--encoder", r.work / "train" / "lang" / "final_merged"]
        cmd += [f"--voice-audio={n}={clip}" for n, clips in audio.items() for clip in clips]   # one flag per clip
    cmd += [f"--voice={n}={row}" for n, row in r.cfg["bake"]["voices"].items()]
    return cmd + ["--record", r.work / "records" / "bake-rows.json"]


def stage_bake(r: Recipe) -> None:
    if export_dir(r).is_symlink():
        raise SystemExit(f"{export_dir(r)} is a link to a model from somewhere else, and `bake` would write into that model. {NAME_ITS_VOICES}")
    cmd = bake_command(r)
    r.run("bake", cmd)
    r.record("bake", {"target": str(export_dir(r)), "source": r.paths.get("voice_source") or None,
                      "model_size": model_size(r), "voices": r.cfg["bake"]["voices"], "voice_audio": voice_audio(r),
                      "weights_sha256": None if r.dry else weights_sha256(export_dir(r))})


NAME_ITS_VOICES = "Give the voices that it has, with their rows, as `voices` under [bake] in recipe.toml"


def require_voices(r: Recipe, model: Path, cfg: dict) -> None:
    """The model has the voices of [bake].voices, on their rows."""
    want, got = {n: int(v) for n, v in r.cfg["bake"]["voices"].items()}, cfg["talker_config"].get("spk_id")
    if got != want:
        raise SystemExit(f"{model}: spk_id {got} is not the baked {want}: " + (f"{NAME_ITS_VOICES}. `bake` would write into your model"
                                                                             if export_dir(r).is_symlink() else "run `recipe.py bake`"))


def finished_model(r: Recipe) -> Path:
    """What is converted: the export, or the copy of it that has the language row."""
    return r.work / "row" / "model" if adds_row(r) else export_dir(r)


def stage_convert(r: Recipe) -> None:
    c, model = r.cfg["convert"], finished_model(r)
    if adds_row(r) and not r.dry:
        if not record_of(r, "row-choose"):
            raise SystemExit("the model that is converted has a Mandarin row, and there is none yet: run the stages row-start to row-choose first "
                             "(docs/commands.md), or set [language_row].add = false for Cantonese alone")
        need_export(r)
        row_rec(r, "row-choose")                    # refuses the row of another model, or of other settings
        if c["quant"] == "q8_0":                    # the converted file is compared with the one without the row
            row_rec(r, "row-start")
    if not r.dry:
        need_export(r)
        cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
        require_size(cfg, model_size(r), model)    # Studio's converter defaults a missing size to 0b6
        require_voices(r, model, cfg)
    q8 = gguf_dir(r) / f"qwen-talker-{c['key']}-{c['quant']}.gguf"
    if not r.dry:
        q8.unlink(missing_ok=True)                  # the converter keeps a file that it finds, damaged or not
    r.run("convert", [r.py, SRC / "gguf_backend.py", "--convert", model, "--key", c["key"], "--quant", c["quant"]])
    made = [q8]
    if adds_row(r) and c["quant"] == "q8_0":    # row-start converted the model without the row to this type
        r.run("convert", only_row_command(r, q8))
    if c.get("q4_0", False):                    # the 4-bit talker: block linears from the q8_0 file, nothing else
        if c["quant"] != "q8_0":
            raise SystemExit(f"[convert].q4_0 = true needs quant = \"q8_0\" (the Q4_0 talker is made from it), "
                             f"not {c['quant']!r}")
        q4 = q4_file(r)
        if not r.dry:
            q4.parent.mkdir(parents=True, exist_ok=True)
            if (old := gguf_dir(r) / q4.name).is_file():    # an earlier version of this stage put it beside the 8-bit file
                old.replace(q4)                             # where it is made again
        r.run("convert", [r.py, ROOT / "scripts" / "cp_requant.py", q8, q4, "--type", "q4_0", "--scope", "blocks"])
        made.append(q4)
    # One SHA256SUMS for all of them, beside the 8-bit file: `verify` and the release hashes go by the file's name.
    rec = {"gguf_dir": str(gguf_dir(r)), "made_of": made_of(r, "convert"), "talkers": [str(f) for f in made], "key": c["key"], "quant": c["quant"], "q4_0": bool(c.get("q4_0")),
           "model_size": model_size(r)}
    if not r.dry:
        for f in made:
            if not f.is_file():                     # verify reports it as missing
                print(f"WARNING convert: {f} was not written")
        files = [f for f in made if f.is_file()] + sorted(gguf_dir(r).glob("qwen-tokenizer-*.gguf"))
        sums = {f.name: file_id(f) for f in files}
        if gguf_dir(r).is_dir():                    # the converter makes it; never created here
            (gguf_dir(r) / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf-8")
        rec["sha256"] = sums
        rec["talker"] = {t.name: hashlib.md5(t.read_bytes()).hexdigest() for t in made if t.is_file()}   # as v0.0.5 was quoted
    r.record("convert", rec)


# ---------------------------------------------------------------------------------------------------- 7. evaluation
def candidates(r: Recipe) -> list[dict]:
    """Every file that this build would publish with every voice that is judged, each one an arm of its own: {"arm", "talker",
    "folder", "voice"}. The arm is the voice for the 8-bit file and VOICE-q4_0 for the 4-bit one."""
    files = made_files(r)
    return [{"arm": v + f["tag"], "talker": Path(f["talker"]), "folder": Path(f["talker"]).parent, "voice": v}
            for v in dict.fromkeys(x for f in files for x in f["voices"]) for f in files if v in f["voices"]]


def arms(r: Recipe) -> list[tuple[str, Path, str]]:
    """(arm, gguf dir, speaker): every candidate, then the baseline."""
    e, mine = r.cfg["eval"], candidates(r)
    if not r.dry:
        for c in mine:
            if not c["talker"].is_file():
                raise SystemExit(f"no model file at {c['talker']}: run `recipe.py {'row-convert' if 'candidates' in r.prof else 'convert'}` again")
            one_talker(r, c["folder"])
        baseline(r, [c["talker"] for c in mine])        # before hours of rendering
    return [(c["arm"], c["folder"], c["voice"]) for c in mine] + [(e["baseline_name"], r.path("baseline_gguf"), e["baseline_speaker"])]


def baseline(r: Recipe, files: list[Path | str] = ()) -> dict:
    """The file that BASELINE_GGUF names, known by its hash: v0.0.1 as it was published, or the one that [eval].own_baseline names
    with a reason. Any other is refused, and so is one of the `files` that are to be compared with it."""
    p, v = one_talker(r, r.path("baseline_gguf")), verdicts()
    if r.dry:
        return {"talker": p, "what": v.FIRST}
    now = sha256(p)
    for f in map(Path, files):                          # two files of one size are rare, so hashing is too
        if f.stat().st_size == p.stat().st_size and sha256(f) == now:
            raise SystemExit(f"BASELINE_GGUF names {f.name} itself ({p}), and a file is never worse than itself. Set it to v0.0.1")
    got = {"talker": p, "name": p.name, "sha256": now, "what": v.baseline_name(now)}
    if got["what"] == v.FIRST:
        return got
    own = r.cfg["eval"].get("own_baseline") or {}
    if own.get("sha256") != now:
        raise SystemExit(f"BASELINE_GGUF names {p}, which is not v0.0.1 as it was published: its sha256 begins with {now[:12]}, and v0.0.1's with "
                         f"{v.FIRST_SHA256[:12]}. Download v0.0.1 (docs/commands.md). To compare with a file of your own, name it in [eval].own_baseline of recipe.toml")
    if not (why := module("ready").reason_of(own.get("reason"))):
        raise SystemExit(f"[eval].own_baseline names {p.name} without a reason, so it counts for nothing. Write why you do not compare with v0.0.1")
    return {**got, "reason": why}


def prose_there(r: Recipe, folder: Path) -> bool:
    """Is the long prose there, read by the files that are there now? A read by another file, or without one of the arms, is
    refused: nothing may judge an older file under the new one's name."""
    p = folder / "manifest.json"
    if r.dry or not p.is_file():
        return False
    have = json.loads(p.read_text(encoding="utf-8"))["arms"]
    for arm, g, _ in arms(r):
        now = sha256(one_talker(r, g))
        if (was := have.get(arm, {}).get("talker_sha256")) != now:
            raise SystemExit(f"{p} was not read by the files that are there now: {arm} is " + (f"of {was[:12]}, and the file is {now[:12]}" if was else
                             "not in it" if arm not in have else "there without the hash of its file") + ". Move the folder away and run this stage again")
    return True


def stage_render(r: Recipe) -> None:
    e = r.cfg["eval"]
    short, prose = r.work / "eval" / "short", r.work / "eval" / "prose"
    for arm, g, spk in arms(r):
        r.run("render", [r.py, SRC / "render_short.py", "--arm", arm, "--gguf", g, "--speaker", spk,
                         "--lines", r.path("eval_lines"), "--out", short, "--draws", e["draws"], "--expect", e["expect_lines"]])
    if prose_there(r, prose):
        print(f"{prose}/manifest.json exists: long prose rendered already (move it to re-render)")
    else:
        cmd = [r.py, SRC / "render_story.py", "--texts", r.path("eval_prose"), "--out", prose, "--hi", e["chunk_hi"]]
        cmd += [x for arm, g, spk in arms(r) for x in ("--arm", f"{arm}={g}:{spk}")]
        if e["seed_salt"]:
            cmd += ["--seed-salt", e["seed_salt"]]
        r.run("render", cmd)
    r.record("render", {"short": str(short), "prose": str(prose), "arms": [a for a, _, _ in arms(r)],
                        "lines_sha256": None if r.dry else sha256(r.path("eval_lines"))})


def ingest_short(r: Recipe) -> dict:
    """Each arm's short-line renders as a store collection short-<arm>; the donor's raw clips through the tone
    template layers (energy, f0, g2p, align sensevoice-ctc, syllables voiced, speaker)."""
    names = {arm: f"short-{arm}" for arm, _, _ in arms(r)}
    tpl = r.cfg["eval"]["templates"]
    if r.dry:
        for arm, coll in names.items():
            print(f"would ingest {r.work / 'eval/short' / arm / 'manifest.jsonl'} as {coll}")
        print(f"would run on {tpl}: " + ", ".join(f"{n}{p or ''}" for n, p in CARD_LAYERS) + ", speaker")
        return names
    st, _ = r.store()
    for arm, coll in names.items():
        d = r.work / "eval" / "short" / arm
        rows = [json.loads(x) for x in (d / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        st.Store(coll).ingest([{"clip_id": x["clip_id"], "path": str(d / x["flac"]), "text": x["text"],
                                "kind": "generated"} for x in rows], {"what": f"{arm} short-line renders", "kind": "generated"})
    s = st.Store(tpl)
    for name, params in CARD_LAYERS:
        s.run(st.REGISTRY[name], params=params, jobs=1 if name == "align" else 4)
    s.run(st.REGISTRY["speaker"], jobs=1)
    return names


def module(name: str):
    """A module of src/, loaded when it is needed."""
    import importlib
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    return importlib.import_module(name)


def verdicts():
    """src/verdicts.py: the one form of every test's record."""
    return module("verdicts")


def reasons(r: Recipe, test: str, file: str, voice: str) -> dict[str, str]:
    """{part: the reason that the owner gave} for what [[set_aside]] sets aside of a test, on this very file."""
    return {d["part"]: d["reason"] for d in module("ready").decisions(r.cfg.get("set_aside", []))
            if d["reason"] and d["part"] != "*" and module("ready").meant(d, test, file, voice)}


def rule_of(r: Recipe, test: str) -> dict:
    """The rule that a test follows now: its numbers, and a hash over them and the code that applies them. A record made with
    another hash is stale."""
    if test == "languages":
        settings = {k: v for k, v in r.cfg["languages"].items() if k != "min_free_mib"}
        code = ("language_rule.py", "language_text.py", "language_check.py")
    elif test == "gate":
        settings, code = dict(r.cfg["gate"]), ("release_gate.py", "skipped_text.py")
    elif test == "endings":
        settings = {**r.cfg["endings"]["rule"], "chunk_hi": r.cfg["eval"]["chunk_hi"]}
        code = ("endings.py", "language_text.py", "chunking.py")
    elif test == "listening":
        settings, code = {k: r.cfg["pages"][k] for k in ("same_clip_most", "answered_least")}, ("listened.py",)
    else:
        raise SystemExit(f"no rule is known for a test named {test!r}")
    return {"settings": settings, "sha256": verdicts().rule_sha(settings, *(SRC / f for f in code))}


UNREAD = {       # what `ready` says when a test's material is not there, and the setting that names it
    "gate": ("the held-out lines are not there, so nobody can tell whether they changed: set EVAL_LINES", "EVAL_LINES"),
    "endings": ("the long prose is not there, so nobody can tell whether it changed: set EVAL_PROSE", "EVAL_PROSE"),
    "listening": ("the long prose is not there, so nobody can tell whether it changed: set EVAL_PROSE", "EVAL_PROSE"),
    "languages": ("the list of sentences in RECIPE_WORK/languages is not there or not whole, so nobody can tell whether it changed: run it again", None)}


def material_of(r: Recipe, test: str) -> dict | None:
    """What a test reads now, as a hash, or None while it is not there."""
    if test == "languages":
        try:
            _, a = module("language_lines").load(r.work / "languages")
        except SystemExit:
            return None
        return {"what": f"{a['lines']} sentences, {a['source']['what']}", "sha256": a["sha256"]}
    if test in ("endings", "listening"):
        p = r.paths.get("eval_prose")
        return module("endings").material(Path(p)) if p and Path(p).is_dir() else None
    p = r.paths.get("eval_lines")
    return {"what": "the held-out short lines", "sha256": sha256(Path(p))} if p and Path(p).is_file() else None


def short_run(r: Recipe, arm: str) -> dict:
    """Which model file made an arm's short clips."""
    p = r.work / "eval" / "short" / arm / "run.json"
    run = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    if not run.get("talker_sha256"):
        raise SystemExit(f"{p} does not say which model file made the clips: run `recipe.py render` again (finished clips are kept)")
    return run


def not_itself(r: Recipe, arm: str) -> tuple[dict, dict]:
    """Which files made an arm's clips and the baseline's. One file for both is refused: nothing is worse than itself. So are baseline
    clips of another file than BASELINE_GGUF names now."""
    mine, first = short_run(r, arm), short_run(r, r.cfg["eval"]["baseline_name"])
    if mine["talker_sha256"] == first["talker_sha256"]:
        raise SystemExit(f"the clips of {arm} and of the baseline are from one file ({mine['talker']}), and a file is never worse than itself. "
                         "Set BASELINE_GGUF to v0.0.1, move the baseline's folder in RECIPE_WORK/eval/short away and run `recipe.py render` again")
    if first["talker_sha256"] != (now := baseline(r))["sha256"]:
        raise SystemExit(f"the baseline's clips are from {first['talker']} ({first['talker_sha256'][:12]}), and BASELINE_GGUF names {now['name']} ({now['sha256'][:12]}). "
                         "Move the eval folder in RECIPE_WORK away and run `recipe.py render` again")
    return mine, first


def record_gate(r: Recipe, voice: str, dest: Path, arm: str | None = None) -> None:
    """The gate's answer in the form of every test. A1 cannot veto, so it is only in the report."""
    e, res = r.cfg["eval"], json.loads(dest.read_text(encoding="utf-8"))
    mine, first = not_itself(r, arm or voice)
    v = verdicts()
    what = v.baseline_name(first["talker_sha256"])
    parts = {k: {"word": v.VETO if t["vetoed"] else v.PASS, "why": f"worse than {what} by the test's rule" if t["vetoed"] else "it did not veto",
                 "numbers": t} for k, t in res["tests"].items() if "vetoed" in t}
    v.write(r.work / "records", test="gate", file={"name": mine["talker"], "sha256": mine["talker_sha256"]}, voice=voice, parts=parts,
            set_aside={k: reasons(r, "gate", mine["talker_sha256"], voice).get(k) for k in r.cfg["gate"].get("waived", []) if k in parts}, languages=["cantonese"],
            not_tested=["A2, the length bars", "Part B, long prose", "any language but Cantonese"],
            against=[{"what": what, "name": first["talker"], "sha256": first["talker_sha256"], "voice": e["baseline_speaker"]}],
            material={"what": "the held-out short lines", "sha256": mine["lines_sha256"]}, rule=rule_of(r, "gate"), report=str(dest),
            recipe_commit=code_commit())


def stage_gate(r: Recipe) -> None:
    if not r.dry:                       # before anything is measured
        [not_itself(r, c["arm"]) for c in candidates(r)]
    names = ingest_short(r)
    rules = {k: v for k, v in r.cfg["gate"].items()}
    base = r.cfg["eval"]["baseline_name"]
    out = {}
    for c in candidates(r):
        v, dest = c["arm"], r.work / "eval" / f"gate-{c['arm']}.json"
        r.run("gate", [r.py, SRC / "release_gate.py", "--candidate", names[v], "--baseline", names[base],
                       "--candidate-manifest", r.work / "eval/short" / v / "manifest.jsonl",
                       "--baseline-manifest", r.work / "eval/short" / base / "manifest.jsonl",
                       "--templates", r.cfg["eval"]["templates"], "--measure", "--rules", json.dumps(rules), "--out", dest])
        if not r.dry:
            out[v] = json.loads(dest.read_text(encoding="utf-8"))["verdict"]
            record_gate(r, c["voice"], dest, v)
    r.record("gate", {"verdicts": out, "waived_by_owner": r.cfg["gate"].get("waived", []), "part_a_complete": False,
                      "missing": "A2 length bars; Part B (long prose)"})


def stage_card(r: Recipe) -> None:
    names = ingest_short(r)
    e = r.cfg["eval"]
    prose = r.work / "eval" / "prose"
    for c in candidates(r):
        v = c["arm"]
        cmd = [r.py, SRC / "checkpoint_card.py", "--name", f"{c['folder'].name}-{c['voice']}", "--short", names[v],
               "--baseline-short", names[e["baseline_name"]], "--prose", f"{prose}:{v}",
               "--baseline-prose", f"{prose}:{e['baseline_name']}", "--donor", e["templates"], "--templates", e["templates"],
               "--out", r.work / "cards"]
        gate = r.work / "eval" / f"gate-{v}.json"
        if r.dry or gate.exists():
            cmd += ["--gate", gate]
        r.run("card", cmd)
    r.record("card", {"cards": str(r.work / "cards")})


# ---------------------------------------------------------------------------------------------------- 7d. every language
def made_files(r: Recipe) -> list[dict]:
    """The model files that this build would publish, each 8-bit one before the 4-bit one that was made from it."""
    if "candidates" in r.prof:
        t = r.cfg["language_row"]
        some = {n: {"q8_0": row_gguf(r, n) / f"qwen-talker-{row_gguf(r, n).name}-q8_0.gguf",
                    "q4_0": row_gguf(r, f"{n}-q4_0") / f"qwen-talker-{row_gguf(r, f'{n}-q4_0').name}.gguf"} for n in row_candidates(r)}
        some, voices = row_rec(r, "row-convert").get("talkers") or some, [t["voice"]]
    else:
        c, voices = r.cfg["convert"], r.cfg["eval"]["voices"]
        some = {"": {c["quant"]: gguf_dir(r) / f"qwen-talker-{c['key']}-{c['quant']}.gguf", **({"q4_0": q4_file(r)} if c.get("q4_0") else {})}}
    out = []
    for n, files in some.items():
        what, tag = (f"candidate {n}, ", f"-{n}") if len(some) > 1 else ("", "")
        first, *small = files.items()
        out.append({"file": f"{what}the {'8-bit' if first[0] == 'q8_0' else first[0]} file", "talker": str(first[1]), "made_from": None, "voices": voices, "tag": tag})
        out += [{"file": f"{what}the 4-bit file", "talker": str(f), "made_from": str(first[1]), "voices": voices, "tag": f"{tag}-q4_0"} for _, f in small]
    return out


def files_to_test(r: Recipe, files: list[Path] | None, q8: Path | None) -> list[dict]:
    """The files that this build made, or the ones you name; --q8 is the 8-bit file that the others were made from."""
    tests = made_files(r)
    if files:
        voices = tests[0]["voices"]
        tests = [{"file": f.name, "talker": str(f), "made_from": None, "voices": voices, "named": True} for f in files]
    if gone := [t["talker"] for t in tests if not r.dry and not Path(t["talker"]).is_file()]:
        raise SystemExit(f"no model file at {', '.join(gone)}: run the stage that converts it, or name your files with --files")
    if files and q8:
        if not r.dry and not q8.is_file():
            raise SystemExit(f"no model file at {q8}, which --q8 names")
        for t in tests:                     # only a file under 8 bits was made from another one. An 8-bit file is compared with the baseline
            if Path(t["talker"]).resolve() != q8.resolve() if r.dry else under_8_bits(Path(t["talker"])):
                t["made_from"] = str(q8)
    for p in dict.fromkeys(str(x) for x in (*(t["made_from"] for t in tests), files and q8) if x and not r.dry):
        if under_8_bits(Path(p)) or 8 not in tensor_types(Path(p)):
            raise SystemExit(f"{p} is not an 8-bit file, and the smaller ones have to be compared with the one that they were made from. Name the 8-bit file with --q8")
    return tests


def tensor_types(p: Path) -> set[int]:
    """The ggml types of a model file's tensors: what kind of file it is, whatever its name says."""
    gb = module("gguf_backend")
    try:
        return gb._gguf_values(p, {gb.TENSOR_TYPES})[gb.TENSOR_TYPES]
    except (OSError, ValueError) as e:
        raise SystemExit(f"{p} cannot be read as a model file: {e}") from None


def under_8_bits(p: Path) -> bool:
    return bool(tensor_types(p) & module("gguf_backend").UNDER_8_BITS)


def compared_files(r: Recipe, tests: list[dict]) -> list[str]:
    """The files under test and the 8-bit files that they are compared with: neither the baseline nor the base may be one of them."""
    return list(dict.fromkeys(x for t in tests for x in (t["talker"], t["made_from"]) if x)) if not r.dry else []


def one_talker(r: Recipe, p: Path) -> Path:
    """A model file, given as itself or as the folder that holds it and no other."""
    if r.dry or p.is_file():
        return p
    hits = sorted(p.glob("qwen-talker-*.gguf"))
    if len(hits) != 1:
        raise SystemExit(f"{p}: {len(hits)} model files (qwen-talker-*.gguf), exactly one expected")
    return hits[0]


def base_with_voice(r: Recipe, voices: list[str], work: Path, stage: str = "languages") -> Path:
    """The untouched base with the build's voices: the file you name, the one that row-start made, or a new one."""
    if r.paths.get("base_voice_gguf"):
        return one_talker(r, r.path("base_voice_gguf"))
    if "candidates" in r.prof:
        return one_talker(r, row_gguf(r, "base-voice"))
    rows = r.cfg["bake"]["voices"]
    if gone := [v for v in voices if v not in rows]:
        raise SystemExit(f"[bake].voices has no row for {', '.join(gone)}: name a base that has the voice in BASE_VOICE_GGUF")
    r.run(stage, [r.py, SRC / "base_voice.py", "--base", r.path("base_model"), "--source", export_dir(r), "--model-size", model_size(r),
                        "--key", f"{r.cfg['convert']['key']}-base-voice", "--work", work, *[f"--voice={v}={rows[v]}" for v in voices]])
    return Path("<the base with your voice>") if r.dry else Path(json.loads((work / "base-voice.json").read_text(encoding="utf-8"))["talker"])


def rejection(tests: list[dict]) -> str:
    """What the last test says when it rejects a file: which file lost what, what is left, and how to go on."""
    v = verdicts()
    has = lambda t, word: [x for x, a in t["languages"].items() if a["word"] == word]  # noqa: E731
    who = lambda t: f"{t['file']}, {t['voice']}"  # noqa: E731
    bad, good = ([t for t in tests if bool(has(t, v.VETO)) is x] for x in (True, False))
    out = ["languages rejects " + "; ".join(f"{who(t)}: {', '.join(has(t, v.VETO))}" for t in bad)]
    for t in good:
        open_ = has(t, v.NOT_SHOWN)
        out.append(f"Not rejected: {who(t)}. It passed in " + (f"{', '.join(has(t, v.PASS)) or 'no language'}, and this is not shown: {', '.join(open_)}" if open_ else "every language"))
    for x in dict.fromkeys(x for t in bad for x in has(t, v.VETO)):
        if use := [who(t) for t in tests if x in has(t, v.PASS)]:
            out.append(f"For {x} use {' or '.join(use)}")
    if fine := [x.capitalize() for x in ("mandarin", "cantonese") if all(x in has(t, v.PASS) for t in tests)]:
        out.append(f"{' and '.join(fine)} {'is' if len(fine) == 1 else 'are'} not affected: every file passed")
    return ". ".join(out) + ". What you can do now, and what our release did: docs/other-languages.md, \"If the run rejects a file at its end\""


def stage_languages(r: Recipe, files: list[Path] | None = None, q8: Path | None = None) -> None:
    """Every language of every file: pass, veto or not shown. The records are written first; a veto then ends in an error."""
    s, work, v = r.cfg["languages"], r.work / "languages", verdicts()
    import language_rule
    language_rule.check_rule(s["rule"])                 # numbers that let a planted loss through are refused before the card is used
    tests = files_to_test(r, files, q8)
    voices = tests[0]["voices"]
    own = r.paths.get("language_lines")
    if not own and not r.paths.get("fleurs") and not r.dry:
        raise SystemExit("there are no sentences to read: set FLEURS_ROOT to google/fleurs as downloaded, or LANGUAGE_LINES to a file of "
                         "your own (docs/commands.md)")
    r.run("languages", [r.py, SRC / "language_lines.py", *(["--own", own] if own else ["--fleurs", r.path("fleurs")]), "--settings",
                        json.dumps({**s["sentences"], "lines": s["rule"]["lines"]}), "--out", work])
    first = None
    if r.dry or r.paths.get("baseline_gguf"):           # before anything is made
        first = {"talker": str(baseline(r, compared_files(r, tests))["talker"]), "voice": r.cfg["eval"]["baseline_speaker"]}
    else:
        print("NOTE BASELINE_GGUF is not set. The base does not speak Cantonese, so Cantonese needs v0.0.1 to compare with: it will be not shown")
    base = base_with_voice(r, voices, work)
    if not r.dry:
        built = {sha256(Path(x)): Path(x).name for x in (*compared_files(r, tests), *([first["talker"]] if first else []))}
        if (n := built.get(sha256(base))) is not None:
            raise SystemExit(f"BASE_VOICE_GGUF names {n} ({base}), a trained model. It has to be the untouched base with your voice. Leave it empty, and this stage makes it")
    r.run("languages", [r.py, SRC / "language_check.py", "--tests",
                        json.dumps([{**{k: t[k] for k in ("file", "talker", "made_from")}, "voice": x} for t in tests for x in t["voices"]]),
                        "--base", json.dumps({x: str(base) for x in voices}), *(["--first-release", json.dumps(first)] if first else []),
                        "--settings", json.dumps(s), "--out", work])
    if r.dry:
        print(f"would write {r.work / 'records' / 'tests'}/languages--<file>--<voice>.json for {len(tests)} files, and stop with an error on a veto")
        return
    res, bad, open_, wrote = json.loads((work / "result.json").read_text(encoding="utf-8")), [], [], []
    for t in res["tests"]:
        parts = {x: {"word": a["word"], "why": a["why"], "numbers": {k: y for k, y in a.items() if k not in ("word", "why")}} for x, a in t["languages"].items()}
        wrote.append(str(v.write(r.work / "records", test="languages", file={"name": t["name"], "sha256": t["sha256"]}, voice=t["voice"], parts=parts,
                                 languages=[x for x, a in parts.items() if a["word"] != v.NOT_SHOWN], against=t["against"], material=material_of(r, "languages"),
                                 rule=rule_of(r, "languages"), report=str(work / "result.json"), recipe_commit=code_commit(),
                                 not_tested=["accent, tone and whether it sounds natural", "numbers, names in another script and long passages",
                                             f"a loss under {s['rule']['margin']}"])))
        for word, into in ((v.VETO, bad), (v.NOT_SHOWN, open_)):
            if some := [x for x, a in parts.items() if a["word"] == word]:
                into.append(f"{t['file']}, {t['voice']}: {', '.join(some)}")
    r.record("languages", {"tests": wrote, "vetoed": bad, "not_shown": open_, "seconds": res["seconds"]})
    if open_:
        print("NOT SHOWN, which is not a pass: " + "; ".join(open_))
    if bad:
        raise SystemExit(rejection(res["tests"]))


# ---------------------------------------------------------------------------------------------------- 7e. lost endings
def stage_endings(r: Recipe, files: list[Path] | None = None, q8: Path | None = None) -> None:
    """Does a file lose the last words of long pieces more often than the file it is compared with (src/endings.py)? The records are
    written first; a veto then ends in an error."""
    s, work, v, en = r.cfg["endings"], r.work / "endings", verdicts(), module("endings")
    en.check_rule(s["rule"])                            # numbers that let a planted loss through are refused before the card is used
    tests, first = files_to_test(r, files, q8), None
    if r.dry or r.paths.get("baseline_gguf"):
        first = {"talker": str(baseline(r, compared_files(r, tests))["talker"]), "voice": r.cfg["eval"]["baseline_speaker"]}
    else:
        print("NOTE BASELINE_GGUF is not set. An 8-bit file needs v0.0.1 to compare with: its lost endings will be not shown")
    r.run("endings", [r.py, SRC / "endings.py", "--tests",
                      json.dumps([{**{k: t[k] for k in ("file", "talker", "made_from")}, "voice": x} for t in tests for x in t["voices"]]),
                      *(["--first-release", json.dumps(first)] if first else []), "--prose", r.path("eval_prose"), "--hi", r.cfg["eval"]["chunk_hi"],
                      "--settings", json.dumps(s), "--out", work])
    if r.dry:
        print(f"would write {r.work / 'records' / 'tests'}/endings--<file>--<voice>.json for {len(tests)} files, and stop with an error on a veto")
        return
    res, bad, open_, wrote = json.loads((work / "result.json").read_text(encoding="utf-8")), [], [], []
    for t in res["tests"]:
        left = ["whether a clip sounds good", "a fault that only one recogniser hears", "any language but Cantonese"]
        if t["against"] and t["against"][0]["what"] == en.EIGHT:
            left.append("endings that its 8-bit file loses too")
        wrote.append(str(v.write(r.work / "records", test="endings", file={"name": t["name"], "sha256": t["sha256"]}, voice=t["voice"], parts=t["parts"],
                                 languages=["cantonese"], against=t["against"], material=res["material"], rule=rule_of(r, "endings"),
                                 report=str(work / "result.json"), recipe_commit=code_commit(), not_tested=left)))
        for word, into in ((v.VETO, bad), (v.NOT_SHOWN, open_)):
            if some := [f"{x} ({a['why']})" for x, a in t["parts"].items() if a["word"] == word]:
                into.append(f"{t['file']}, {t['voice']}: {'; '.join(some)}")
    r.record("endings", {"tests": wrote, "vetoed": bad, "not_shown": open_, "seconds": res["seconds"]})
    if open_:
        print("NOT SHOWN, which is not a pass: " + ". ".join(open_))
    if bad:
        raise SystemExit("endings rejects " + ". ".join(bad))


# ---------------------------------------------------------------------------------------------------- 8. pages
def page_dir(r: Recipe, n: int) -> Path:
    bm = r.cfg["pages"]["bm"]
    return r.work / "pages" / (bm if n == 1 else f"{bm}-p{n}")


def stage_pages(r: Recipe) -> None:
    """One page for every two candidates, each beside v0.0.1: a page holds three voices at most."""
    e, p = r.cfg["eval"], r.cfg["pages"]
    prose, final = r.work / "eval" / "prose", r.work / "eval" / "prose-final"
    if not r.dry and not prose_there(r, prose):
        raise SystemExit(f"{prose} holds no long prose: run `recipe.py render`")
    if prose_there(r, final):
        print(f"{final}/manifest.json exists: skips redrawn already")
    else:
        cmd = [r.py, SRC / "redraw_skips.py", "--renders", prose, "--out", final]
        cmd += [x for arm, g, spk in arms(r) for x in ("--arm", f"{arm}={g}:{spk}")]
        r.run("pages", cmd + (["--two-recognisers"] if p["two_recognisers"] else []))
    texts = r.path("eval_prose")
    stories = p["stories"] or (sorted(x.stem for x in texts.glob("*.txt")) if texts.is_dir() else ["<every .txt in eval_prose>"])
    mine, made, first = [c["arm"] for c in candidates(r)], [], baseline(r)
    for n in range(1, (len(mine) + 1) // 2 + 1):
        some = mine[2 * n - 2:2 * n]
        slots = [f"{x}={a}:{a}" for x, a in zip("AB", some)] + [f"{'ABC'[len(some)]}={e['baseline_name']}:{first['what']}"]
        cmd = [r.py, SRC / "build_story_page.py", "--renders", final, "--texts", texts, "--stories", ",".join(stories),
               "--bm", p["bm"], "--page", f"recipe-p{n}", "--out", page_dir(r, n), "--by-paragraph",
               "--max-chars", p["max_chars"], *[x for s in slots for x in ("--slot", s)]]
        r.run("pages", cmd + (["--blind"] if p["blind"] else []) + (["--same-clip", p["same_clip"]] if p.get("same_clip") else []))
        made.append({"page": str(page_dir(r, n) / "page.html"), "slots": slots})
    r.record("pages", {"page": made[0]["page"], "pages": made, "bm": p["bm"],
                       "note": "listen, then give each page's code to `recipe.py listened --code CODE`"})


def stage_listened(r: Recipe, code: str | None, accept: list[str], reject: list[str], why: str | None) -> None:
    """A listener's answers, and what the owner of the release decides after them, as a record for every file (src/listened.py)."""
    li, v = module("listened"), verdicts()
    root = r.work / "pages"
    if r.dry:
        print(f"would read the page's code with {root}/<page>/key.json and write {r.work / 'records' / 'tests'}/listening--<file>--<voice>.json")
        return
    if not (code or accept or reject):
        raise SystemExit("listened needs --code CODE, the code that the page gives, or --accept ARM or --reject ARM with --why REASON")
    if code:
        print(li.keep(root, code))
    heard = li.arms(root, r.cfg["pages"], r.cfg["eval"]["baseline_name"])
    now = {c["arm"]: sha256(c["talker"]) for c in candidates(r) if c["talker"].is_file()}
    li.decide(root, heard, accept, reject, why, now)
    m = material_of(r, "listening")
    wrote = []
    for arm, x in li.arms(root, r.cfg["pages"], r.cfg["eval"]["baseline_name"]).items():
        wrote.append(str(v.write(r.work / "records", test="listening", file=x["file"], voice=x["voice"], parts=x["parts"], languages=["cantonese"],
                                 against=x["against"], material=m if m and m["sha256"] == x["texts"] else {"what": "the long texts of the page", "sha256": x["texts"]},
                                 rule=rule_of(r, "listening"), report=x["report"], recipe_commit=code_commit(), not_tested=x["not_tested"])))
        print(f"{arm} ({x['file']['name']}, {x['file']['sha256'][:12]}): " + "; ".join(f"{k}: {p['word']}, {p['why']}" for k, p in x["parts"].items()))
    r.record("listened", {"tests": wrote})


# ---------------------------------------------------------------------------------------------------- 9. ready
def there_now(r: Recipe, files: list[str] = ()) -> dict:
    """The two models that builds are compared with, as they are now: {"baseline", "base": {"name", "sha256"}}, and for one that is not
    there or that is refused, sha256 None with why ("unread") and the setting that names it ("set"). files: those that may not be the baseline."""
    def base() -> dict:
        note = r.work / "languages" / "base-voice.json"
        p = (one_talker(r, r.path("base_voice_gguf")) if r.paths.get("base_voice_gguf") else one_talker(r, row_gguf(r, "base-voice")) if "candidates" in r.prof
             else Path(json.loads(note.read_text(encoding="utf-8"))["talker"]))
        return {"name": p.name, "sha256": sha256(p), "given": bool(r.paths.get("base_voice_gguf"))}
    out = {}
    for k, get, name, what in (("baseline", lambda: baseline(r, files), "BASELINE_GGUF", "the baseline is not there"),
                               ("base", base, "BASE_VOICE_GGUF", "the untouched base with your voice is not there")):
        try:
            out[k] = get()
        except (SystemExit, OSError, ValueError, KeyError) as e:
            out[k] = {"sha256": None, "set": name, "unread": str(e) if r.paths.get(name.lower()) else f"{what}, so nobody can tell whether it changed: set {name}"}
    return out


def stage_ready(r: Recipe, files: list[Path] | None = None, q8: Path | None = None) -> None:
    """May this build be published? One table of every file, voice and test, and what is left to do, in order."""
    rd, v, gb, lc = module("ready"), verdicts(), module("gguf_backend"), module("language_check")
    decided = rd.decisions(r.cfg.get("set_aside", []))
    tests = files_to_test(r, files, q8)
    if r.dry:
        print("would read " + ", ".join(t["talker"] for t in tests) + f" and the records in {r.work / 'records' / 'tests'}, and stop with an error "
              "unless every file, voice and test passes or is set aside with a reason")
        return
    key, sums = "qwen3-tts.codec.speaker_names", {x: sha256(Path(x)) for x in compared_files(r, tests)}

    def entry(t: dict) -> dict:
        p = Path(t["talker"])
        names = rd.language_names(gb, p)
        ask, left = lc.asked(names, r.cfg["languages"]["meant"])
        voices = gb._gguf_values(p, {key}).get(key, []) or t["voices"]
        if not t["made_from"] and under_8_bits(p):
            raise SystemExit(f"{p.name} is a smaller file, made from an 8-bit one, and it has to be tested against that. Name the 8-bit file with --q8")
        return {"file": t["file"], "name": p.name, "sha256": sums[t["talker"]], "voices": sorted(voices, key=lambda x: (x not in t["voices"], x)),
                "judged": t["voices"], "eight": sums.get(t["made_from"]), "languages": sorted({*ask, *left}), "named": t.get("named", False)}

    out, here = [], {sums[t["talker"]] for t in tests}
    for t in tests:
        out.append(entry(t))
        if t["made_from"] and out[-1]["eight"] not in here:       # published alone: its 8-bit file still has to get through
            out[-1]["parent"] = entry({**t, "file": "its 8-bit file", "talker": t["made_from"], "made_from": None})
    other = there_now(r, compared_files(r, tests))
    now = {**other, **{x: {"rule": rule_of(r, x)["sha256"], "material": (material_of(r, x) or {}).get("sha256"), "unread": UNREAD[x][0], "set": UNREAD[x][1]}
           for x in rd.TESTS}}
    rows = rd.table(out, v.read_all(r.work / "records"), now, decided)
    short = {c["arm"]: r.work / "eval" / "short" / c["arm"] / "run.json" for c in candidates(r)}
    first_clips = r.work / "eval" / "short" / r.cfg["eval"]["baseline_name"] / "run.json"
    made_by = lambda p: json.loads(p.read_text(encoding="utf-8")).get("talker_sha256") if p.is_file() else None  # noqa: E731
    # Clips and pages beside another baseline are not there: they would be judged against the wrong file.
    fits = lambda first: first is None or other["baseline"]["sha256"] in (None, first)  # noqa: E731
    rendered = {made_by(p) for p in short.values()} - {None} if fits(made_by(first_clips)) else set()
    keys = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((r.work / "pages").glob("*/key.json"))]
    paged = {x["sha256"] for k in keys for x in k.get("files", {}).values() if fits(k["files"].get(r.cfg["eval"]["baseline_name"], {}).get("sha256"))}
    named = " ".join(f'"{f}"' for f in files or [])
    say = f"python recipe.py {{}}" + (f" --profile {r.profile}" if r.profile else "") + (f' --config "{r.config_path}"' if r.config_path != ROOT / "recipe.toml" else "")
    of = (f" --files {named}" if named else "") + (f' --q8 "{q8}"' if q8 else "")
    print(rd.show(rows))
    first, base = other["baseline"], other["base"]
    print("The baseline: " + (f"{first['what']}, {first['name']}, {first['sha256'][:12]}" + (f". Reason: {first['reason']}" if "reason" in first else "")
                              if first["sha256"] else f"NOT KNOWN. {first['unread']}"))
    if base["sha256"]:
        print(f"The untouched base with your voice: {base['name']}, {base['sha256'][:12]}" + (
            ". BASE_VOICE_GGUF names it, and nothing here checks that it is untrained" if base["given"] else ""))
    if files and {t["talker"] for t in tests} - {str(c["talker"]) for c in candidates(r)}:
        print("NOTE render, gate and pages judge the files that this build made. For other files, only languages and endings take --files")
    eights = " ".join(dict.fromkeys(f'"{t["made_from"]}"' for t in tests if t["made_from"]))
    todo = rd.to_do(rows, rendered, paged, lambda x, parents=False: say.format(x) + (f" --files {eights}" if parents else of if x in ("languages", "endings", "ready") else ""))
    r.record_quiet("ready", {"ready": not todo, "rows": rows, "to_do": todo})
    if todo:
        print("\nTO DO, in this order:")
        print("\n".join(f"  {i}. {x}" for i, x in enumerate(todo, 1)))
        raise SystemExit(f"NOT READY: {sum(x['open'] for x in rows)} of {len(rows)} tests are missing, stale, not shown or rejected. Do not publish")
    aside = [x for x in rows if x["aside"]]
    print("\nREADY: every file, voice and test above has passed on the file that is there now" + (
        f", but for {len(aside)} that the owner of the release set aside. Say so on the model page." if aside else ".") + (
        " The baseline was one of your own, not v0.0.1. Say that on the model page too." if "reason" in first else ""))


# ---------------------------------------------------------------------------------------------------- score
def stage_score(r: Recipe) -> None:
    """Every saved step-<N> of [score].phase (and its final_merged), scored after training (src/score_checkpoints.py)."""
    s, t = r.cfg["score"], r.cfg["train"]
    spk = s["phase"] == "spk"            # a speaker phase's steps are scored in their own voice (their running mean)
    run = r.work / "train" / s["phase"]
    init = r.work / "train" / "lang" / "final_merged" if spk else r.path("base_model")
    out = r.work / "scores" / s["phase"]
    cmd = [r.py, SRC / "score_checkpoints.py", "--checkpoints", run / "resume", "--init", init, "--lines",
           r.path(s["lines"]), "--out", out, "--speaker", t["speaker_name"] if spk else s["speaker"],
           *(["--own-voice", f"{t['speaker_name']}=3000"] if spk else []), "--draws", s["draws"], "--floor-mode",
           s["floor_mode"], "--rules", json.dumps(s["rules"]), "--lora-rank", t["lora_rank"], "--lora-alpha",
           t["lora_alpha"], "--quant", r.cfg["convert"]["quant"]]
    cmd += [x for n, row in s["bake"].items() for x in ("--bake", f"{n}={row}")]
    cmd += ["--model-size", model_size(r)]
    if s["bake"]:                      # the voice source and clips as `recipe.py bake` gives them (bake_command)
        audio = {n: c for n, c in voice_audio(r).items() if n in s["bake"]}
        if r.paths.get("voice_source") or set(s["bake"]) - set(audio):
            cmd += ["--voice-source", r.path("voice_source")]
        cmd += [f"--voice-audio={n}={clip}" for n, clips in audio.items() for clip in clips]
    cmd += ["--checkpoint", run / "final_merged"] if r.dry or (run / "final_merged").is_dir() else []
    r.run("score", cmd + (["--scorer", s["scorer"]] if s["scorer"] else []))
    r.record("score", {"summary": str(out / "summary.json"), "phase": s["phase"], "scorer": s["scorer"] or None})


# ---------------------------------------------------------------------------------------------------- profiles
# A profile is a [profile.NAME] table in the config. Its tables are laid over the config's own, key by key, so a profile
# names only what differs. These of its keys are not configuration and are never laid over:
#   pins      every input that changes the result, checked before and during a run (PIN_KEYS);
#   release   sha256 per file the convert stage writes, as the profile's published release has them ("" = none yet);
#   stages    one digest per stage's outputs (stage_digest), so verify can name the first stage that differs;
#   published sha256 of the published files the requant check starts from and must reproduce;
#   run       the stages `run` goes through, when they are not RUN_ORDER;
#   candidates, released   the added rows a profile knows, with their hashes, and which of them was released (row_table).
PROFILE_ONLY = ("pins", "release", "stages", "published", "run", "candidates", "released")
PIN_KEYS = ("base_model_revision", "datasets", "selection_sha256", "trainer_sha256", "runtime_pin")
RECORD = "record"                               # a selection_sha256 value this build establishes rather than checks
ROW_STAGES = ("row-start", "row-lines", "row-clips", "row-train", "row-choose")     # left out while [language_row].add is false
RUN_ORDER = ("check", "select", "cleanup", "sets", "train-lang", "train-spk", "bake", *ROW_STAGES, "convert", "verify", "languages")
ALWAYS = ("check", "verify", "row-verify", "languages")      # the stages a repeated run never skips


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_profile(cfg: dict, name: str | None) -> tuple[dict, dict]:
    """The config with [profile.NAME] laid over it, and the profile's own table ({} without a profile)."""
    if name is None:
        return cfg, {}
    profiles = cfg.get("profile", {})
    if name not in profiles:
        raise SystemExit(f"no [profile.{name}] in the config; profiles: {', '.join(profiles) or 'none'}")
    prof = profiles[name]
    return merge(cfg, {k: v for k, v in prof.items() if k not in PROFILE_ONLY}), prof


def runtime_pin() -> str:
    m = re.search(r'UPSTREAM_PIN="\$\{QWEN_TTS_CPP_PIN:-([0-9a-f]{40})\}"',
                  (ROOT / "scripts" / "build_gguf_runtime.sh").read_text(encoding="utf-8"))
    return m.group(1) if m else ""


def base_revision(base: Path) -> str | None:
    """The commit `hf download --local-dir` recorded for the base, or None when the directory does not say."""
    meta = Path(base) / ".cache" / "huggingface" / "download"
    revs = {f.read_text(encoding="utf-8").split("\n", 1)[0].strip() for f in meta.rglob("*.metadata")} if meta.is_dir() else set()
    return revs.pop() if len(revs) == 1 else None


def check_runtime_and_base(r: Recipe, pins: dict) -> list[str]:
    """The two pins every profile has. Returns what could not be checked."""
    if pins["runtime_pin"] != runtime_pin():
        raise SystemExit(f"pins.runtime_pin is {pins['runtime_pin']}, but scripts/build_gguf_runtime.sh builds "
                         f"{runtime_pin() or 'an unreadable pin'}")
    base = r.paths.get("base_model")
    got = base_revision(Path(base)) if base else None
    if got is None:
        return [f"base_model_revision {pins['base_model_revision']}: {base or '[paths].base_model'} does not "
                "record its commit (fetch it with `hf download --revision <pin> --local-dir`)"]
    if got != pins["base_model_revision"]:
        raise SystemExit(f"pins.base_model_revision is {pins['base_model_revision']}, but {base} is {got}")
    return []


def check_pins(r: Recipe) -> list[str]:
    """Refuse a profile with an unpinned input, by name; then check every pin that can be checked before training.
    Returns what could not be checked yet, for the run to print."""
    pins = r.prof.get("pins", {})
    if "candidates" in r.prof:                      # a profile that adds a row to a released model has pins of its own
        row_table(r)
        return check_runtime_and_base(r, pins)
    missing = [k for k in PIN_KEYS if not pins.get(k)]
    sel = pins.get("selection_sha256", {})
    if isinstance(sel, dict):
        missing += [f"selection_sha256.{w}" for w in SETS if not sel.get(w)]
    if "seed" not in r.cfg["train"]:
        missing.append("[train].seed")
    replay = bool(r.cfg["train"].get("replay_share"))
    if replay and not pins.get("replay_sha256"):
        missing.append("replay_sha256")
    if missing:
        raise SystemExit(f"[profile.{r.profile}] leaves inputs unpinned: {', '.join(missing)}. A build that does not "
                         "pin them cannot be compared with a release")
    if pins["trainer_sha256"] != sha256(TRAINER):
        raise SystemExit(f"pins.trainer_sha256 is {pins['trainer_sha256']}, but {TRAINER.relative_to(ROOT)} is "
                         f"{sha256(TRAINER)}: this checkout trains with another trainer")
    later = check_runtime_and_base(r, pins)
    later += [f"selection_sha256.{w}: {'recorded by this build' if v == RECORD else 'checked after select'}"
              for w, v in sel.items()]
    if replay:
        rows = r.path("replay_set")
        if not rows.is_file():
            if not r.dry:
                raise SystemExit(f"[train].replay_share is set and {rows} is missing")
            later.append(f"replay_sha256 {pins['replay_sha256']}: {rows} is not there to check")
        elif pins["replay_sha256"] == RECORD:
            later.append(f"replay_sha256: recorded by this build ({sha256(rows)})")
        elif pins["replay_sha256"] != sha256(rows):
            raise SystemExit(f"pins.replay_sha256 is {pins['replay_sha256']}, but {rows} is {sha256(rows)}")
    return later


def check_selection(r: Recipe) -> None:
    """After select: each set's transcripts against its pinned sha256 (a pin of "record" is established, not checked)."""
    sel = r.prof.get("pins", {}).get("selection_sha256", {})
    got = json.loads((r.work / "records" / "select.json").read_text(encoding="utf-8"))["sets"]
    bad = [f"{w}: pinned {v}, selected {got[w]['transcripts_sha256']}" for w, v in sel.items()
           if v != RECORD and got[w]["transcripts_sha256"] != v]
    if bad:
        raise SystemExit("the selection is not the pinned one, so the build cannot match the release: " + "; ".join(bad))


def stage_digest(stage: str, rec: dict) -> str | None:
    """One sha256 over what a stage made, from its record; None for stages whose output is not a file of the build
    (cleanup's store layers are read through the sets that sets writes from them)."""
    out = {"select": lambda: {w: x["transcripts_sha256"] for w, x in rec["sets"].items()},
           "sets": lambda: {n: x["sha256"] for n, x in rec["train"].items()},
           "train-lang": lambda: rec["weights_sha256"], "train-spk": lambda: rec["weights_sha256"],
           "bake": lambda: rec["weights_sha256"], "row-choose": lambda: rec["model_sha256"], "convert": lambda: rec["sha256"]}.get(stage)
    if out is None:
        return None
    return hashlib.sha256(json.dumps(out(), sort_keys=True).encode()).hexdigest()


def record_of(r: Recipe, stage: str) -> dict:
    p = r.work / "records" / f"{stage}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def model_id(d: Path) -> str | None:
    """One sha256 for a model's weights and its config.json, or None when it is not there. `bake` writes into the export, so the
    folder's name does not say which model is in it."""
    out = [file_id(Path(d) / f) for f in ("model.safetensors", "config.json")]
    return hashlib.sha256("".join(out).encode()).hexdigest() if all(out) else None


def given_base(r: Recipe) -> str | None:
    """Which file BASE_VOICE_GGUF names, or None when it is not set."""
    if not r.paths.get("base_voice_gguf"):
        return None
    try:
        return file_id(one_talker(r, r.path("base_voice_gguf")))
    except SystemExit:
        return "nothing that can be used"


def made_of(r: Recipe, stage: str) -> dict | None:
    """What a stage is made of, by name. A finished one counts only while this is what it was made of. None: nothing is asked."""
    if "candidates" in r.prof:
        return None
    if stage == "convert":
        of = record_of(r, "row-choose").get("model_sha256") if adds_row(r) else model_id(export_dir(r))
        return {"from": str(finished_model(r)), "model": of, **{k: r.cfg["convert"][k] for k in ("key", "quant")}, "q4_0": bool(r.cfg["convert"].get("q4_0"))}
    if stage not in ROW_STAGES or not adds_row(r):
        return None
    t = row_table(r)
    lines = {"lines": t["lines"], "data": r.cfg["data"]["zhhk"]}
    if stage == "row-lines":                        # the one stage that does not depend on the model
        return lines
    out, start = {"model": model_id(export_dir(r)), "voice": t["voice"]}, record_of(r, "row-start")
    if stage == "row-start":
        return {**out, "BASE_VOICE_GGUF": given_base(r)}
    out["base with your voice"] = start.get("files", {}).get(start.get("base_voice"))     # it reads the clips
    for s, more in (("row-clips", {**lines, "clips": t["clips"]}), ("row-train", {"train": t["train"], "plan": t["plan"]}), ("row-choose", {"choice": t["choice"]})):
        if ROW_STAGES.index(stage) >= ROW_STAGES.index(s):
            out |= more
    return out


def made_otherwise(r: Recipe, stage: str) -> list[str]:
    """The names of what this stage's record was made of and is no longer so."""
    rec, want = record_of(r, stage), made_of(r, stage)
    if want is None:
        return []
    was = rec.get("made_of") or {}
    if stage == "convert":                          # an earlier version wrote its settings beside `made_of`, or had no `made_of` and no row
        if not was and not adds_row(r):
            want = {k: want[k] for k in ("key", "quant", "q4_0")}
        was = {**rec, **was}
    return [k for k in want if was.get(k) != want[k]]


# Who still needs what a stage of the row made. When all of these are finished, its files may be gone.
USED_BY = {"row-start": ("row-clips", "row-choose", "convert"), "row-lines": ("row-clips",), "row-clips": ("row-train", "row-choose"),
           "row-train": ("row-choose",), "row-choose": ("convert",)}


def there(r: Recipe, stage: str) -> bool:
    """Are the files that a finished stage made still there, and still the same? Asked of the row's stages and of `convert`."""
    if "candidates" in r.prof or stage not in (*USED_BY, "convert"):
        return True
    rec = record_of(r, stage)
    files = rec.get("files", {})                    # an earlier version wrote none for the row's stages: they are made again if they are needed
    if stage == "convert":
        sums = rec.get("sha256", {})
        files = {t["talker"]: sums.get(Path(t["talker"]).name) for t in made_files(r)}
        files |= {str(gguf_dir(r) / n): h for n, h in sums.items() if n.startswith("qwen-tokenizer-")}
    elif stage == "row-start" and str(row_file(r, "start")) not in files:      # [convert].key or the folder has changed: what compares looks there
        return False
    return bool(files) and all(h and file_id(f) == h for f, h in files.items())


def done(r: Recipe, stage: str) -> bool:
    """A stage is finished when its record was written by this profile and is of what the settings ask for now, and the files that it
    made are there and the same, or nothing needs them any more."""
    rec = record_of(r, stage)
    if not rec or rec.get("profile") != r.profile or made_otherwise(r, stage):
        return False
    return there(r, stage) or stage in USED_BY and all(done(r, s) for s in USED_BY[stage])


def stage_verify(r: Recipe) -> None:
    """The build's SHA256SUMS against [profile.NAME.release], file by file; on a mismatch, the first stage whose
    recorded digest differs from [profile.NAME.stages]."""
    release, stages = r.prof.get("release", {}), r.prof.get("stages", {})
    if r.dry:
        print(f"would compare {gguf_dir(r) / 'SHA256SUMS'} with [profile.{r.profile}.release]: "
              + (", ".join(f"{n} {h or '(not recorded)'}" for n, h in release.items()) or "nothing recorded"))
        return
    sums = gguf_dir(r) / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit(f"{sums} is missing: run `recipe.py convert --profile {r.profile}`")
    made = dict(reversed(line.split(None, 1)) for line in sums.read_text(encoding="utf-8").splitlines() if line.strip())
    rows, ok = [], True
    for name, want in release.items():
        got = made.get(name)
        state = "not recorded" if not want else ("match" if got == want else ("missing" if got is None else "MISMATCH"))
        ok &= state in ("match", "not recorded")
        rows.append({"file": name, "state": state, "made": got, "release": want or None})
        print(f"  {state:12s} {name}  {got or '-'}")
    unlisted = sorted(set(made) - set(release))
    for name in unlisted:
        print(f"  {'unlisted':12s} {name}  {made[name]}  (no release hash in the profile)")
    first = None
    if not ok:
        for stage in RUN_ORDER:
            rec_p = r.work / "records" / f"{stage}.json"
            want = stages.get(stage)
            if not want or not rec_p.is_file():
                continue
            got = stage_digest(stage, json.loads(rec_p.read_text(encoding="utf-8")))
            if got and got != want:
                first = stage
                print(f"first stage that differs from the release build: {stage} (digest {got}, release {want})")
                break
        if first is None:
            print("no recorded stage digest differs, so the difference cannot be placed earlier than convert")
    digests = {s: stage_digest(s, json.loads((r.work / "records" / f"{s}.json").read_text(encoding="utf-8")))
               for s in RUN_ORDER if (r.work / "records" / f"{s}.json").is_file() and s != "verify"}
    r.record("verify", {"files": rows, "unlisted": unlisted, "matches_release": ok and not any(
        x["state"] == "not recorded" for x in rows) and bool(rows), "first_differing_stage": first,
        "stage_digests": {k: v for k, v in digests.items() if v}})
    if not ok:
        raise SystemExit("verify: the build does not match the profile's release (above)")


def stage_requant_check(r: Recipe, q8: Path | None) -> None:
    """The Q4_0 talker rebuilt from the published q8_0 file alone, and compared with the published Q4_0's sha256."""
    pub = r.prof.get("published", {})
    if not pub.get("q8_0") or not pub.get("q4_0"):
        raise SystemExit(f"[profile.{r.profile}.published] names no q8_0 and q4_0 sha256 to check against")
    if q8 is None:
        raise SystemExit("requant-check needs --q8 FILE: the published q8_0 talker")
    out = r.work / "requant-check" / "talker-q4_0.gguf"
    if not r.dry:
        if sha256(q8) != pub["q8_0"]:
            raise SystemExit(f"{q8} is not the published q8_0 talker (sha256 {sha256(q8)}, published {pub['q8_0']})")
        out.parent.mkdir(parents=True, exist_ok=True)
    r.run("requant-check", [r.py, ROOT / "scripts" / "cp_requant.py", q8, out, "--type", "q4_0", "--scope", "blocks"])
    if r.dry:
        return
    got = sha256(out)
    r.record("requant-check", {"q8_0": str(q8), "q4_0_sha256": got, "published_q4_0": pub["q4_0"],
                               "matches": got == pub["q4_0"]})
    out.unlink()
    if got != pub["q4_0"]:
        raise SystemExit(f"requant-check: Q4_0 from the published q8_0 is {got}, the published Q4_0 is {pub['q4_0']}")
    print(f"requant-check: match, {got}")


def run_order(r: Recipe) -> tuple[str, ...]:
    return tuple(r.prof.get("run") or (s for s in RUN_ORDER if s not in ROW_STAGES or adds_row(r)))


WHERE = "docs/commands.md says where to get it"
KEPT = "The language check at the end rejects a file that has lost one: the files are made and kept, and the run ends with an error"


def without_row(r: Recipe) -> str:
    """What a run without the Mandarin row says at its start and at its end."""
    if names := (r.cfg["train"].get("languages") or {}).get("names"):
        return (f"No Mandarin row: [language_row].add is false. The training itself has a plan for {', '.join(names)} ([train.languages]). No full-size model has "
                f"been trained that way, so nobody knows which languages it keeps. {KEPT}")
    return ("Cantonese alone: [language_row].add is false. This model learns nothing but Cantonese, so its Mandarin is most likely lost: "
            f"asked for Mandarin it speaks Cantonese. Its other languages may be weaker. {KEPT}")


def runtime(r: Recipe) -> dict:
    """What of the converter and renderer is there, asked as the stages will ask: they get TTS_BASE_MODEL from [paths].base_model."""
    if os.environ.get("TTS_BASE_MODEL") or not r.paths.get("base_model"):
        return module("gguf_backend").availability()
    was = os.environ.get("TTS_BASE_MODEL")
    os.environ["TTS_BASE_MODEL"] = r.paths["base_model"]
    try:
        return module("gguf_backend").availability()
    finally:
        del os.environ["TTS_BASE_MODEL"]
        if was is not None:
            os.environ["TTS_BASE_MODEL"] = was


def row_disk(r: Recipe) -> list[tuple[str, Path, float]]:
    """[(which path, a folder of that disk, the GB that the row has there already)]. What is made again beside its old self, the model
    with the row and its converted files, does not count."""
    def size(d: Path) -> int:
        return sum(f.lstat().st_size for f in d.rglob("*") if not f.is_dir() or f.is_symlink()) if d.is_dir() else 0
    row, cache = r.work / "row", gguf_dir(r).parent
    made = {x: size(x) for x in (*(d for d in row.glob("*") if d.name != "model"), *cache.glob(f"{row_key(r)}-*"), cache / f"{r.cfg['convert']['key']}-base-voice")}
    out = []
    for what, at in (("RECIPE_WORK", r.work), ("QWEN_TTS_GGUF_CACHE", cache)):
        while not at.exists():
            at = at.parent
        out.append((what, at, sum(n for d, n in made.items() if n and d.stat().st_dev == at.stat().st_dev) / 1e9))
    return out


def lacks(r: Recipe) -> tuple[list[str], list[str]]:
    """What the rest of the run needs and does not find: (what the files need, what only the language check at the end needs). Asked
    before anything is trained. A stage that is finished needs nothing."""
    if "candidates" in r.prof:                          # its stages ask for themselves, and it has no hours of training
        return [], []
    new = r.dry or not r.paths.get("work")
    left = [s for s in run_order(r) if new or s in ALWAYS or not done(r, s)]
    files, check = [], []

    def need(stages, setting: str, what: str, into=files) -> None:
        p = r.paths.get(setting)
        if set(stages) & set(left) and not (p and Path(p).exists()):
            name = (re.findall(r"\$\{(\w+)\}", r.cfg["paths"].get(setting, "")) or [f"[paths].{setting}"])[0]
            into += [x for x in [f"{name} ({what}) " + (f"names {p}, which is not there" if p else "is not set")] if x not in into]
    if not r.paths.get("work"):
        files.append("RECIPE_WORK (the folder that everything is written to) is not set")
    for which in SETS if "select" in left else ():
        pre, cv, mdc = source_of(r, which)
        archive, mine = r.cfg["data"][which].get("archive"), "speaker_" if which == "speaker" else ""
        if pre:
            need(("select",), r.cfg["data"][which]["selected_dir"], f"the {which} set, already selected")
            continue
        if archive:
            need(("select",), archive, "the Common Voice zh-HK archive" + (", which has the row's sentences" if adds_row(r) else ""))
        elif cv or mdc:
            k = "cv_root" if cv else "mdc_archive"
            need(("select",), mine + k if r.paths.get(mine + k) else k, f"Common Voice yue, for the {which} set")
        else:
            files.append(f"CV_ROOT or CV_MDC_ARCHIVE (Common Voice yue, for the {which} set) is not set")
        if which == "speaker":
            need(("select",), "donor_ids", "the file that names the contributor whose voice is trained")
    need(("train-lang", "row-start"), "base_model", "the base model")
    need(("cleanup",), "sidon_models", "the sound restoration")
    if "bake" in left:
        try:
            audio = voice_audio(r)
        except SystemExit as e:
            files.append(str(e))
            audio = r.cfg["bake"]["voice_audio"]
        else:
            files += [f"[bake].voice_audio.{n} names {f}, which is not there" for n, clips in audio.items() for f in clips if not r.dry and not Path(f).is_file()]
        if r.paths.get("voice_source"):
            need(("bake",), "voice_source", "a finished model whose voices are copied")
        elif gone := [v for v in r.cfg["bake"]["voices"] if v not in audio]:
            files.append((f"the voice {gone[0]} ([bake].voices) comes" if len(gone) == 1 else f"the voices {' and '.join(gone)} ([bake].voices) come") + " from nowhere. For your own voice, name clips of it in [bake].voice_audio. To copy a "
                         "voice from a finished model, name that model in VOICE_SOURCE: it is copied over a voice of the same name that you trained")
    if {"bake", "row-start", "convert"} & set(left) and "train-spk" not in left:
        try:
            need_export(r)
        except SystemExit as e:
            files.append(str(e))
    if r.paths.get("base_voice_gguf") and not r.dry and {"row-start", "languages"} & set(left):
        p, new_base = r.path("base_voice_gguf"), "row-start" in left
        try:
            one_talker(r, p.parent if new_base and p.is_file() else p)      # the clips' renderer takes the folder
        except SystemExit as e:
            (files if new_base else check).append(f"BASE_VOICE_GGUF (the untouched base with your voice) names no file that can be used. {e}. Leave it empty, and "
                                                  "the run makes that file itself")
    if {"row-start", "row-choose", "convert"} & set(left) and not (gg := runtime(r))["usable"]:
        if not (gg["cli_present"] and gg["converter_present"]):
            files.append("the converter and renderer are not built: bash scripts/build_gguf_runtime.sh")
        else:
            files.append("the sound codec is not converted yet. It is made from the folder speech_tokenizer of the base model, and TTS_BASE_MODEL "
                         f"({os.environ.get('TTS_BASE_MODEL') or r.paths.get('base_model') or 'not set'}) has none")
    away = module("row_choice").not_downloaded()
    if adds_row(r):
        t = row_table(r)
        need(("row-lines",), "zhhk_mdc_archive", "the Common Voice zh-HK archive, which has the row's sentences")
        if {"row-clips", "row-choose"} & set(left):
            files += [f"{k} ({v}) is not on this machine; {WHERE}" for k, v in away.items() if k != "Whisper" or "row-choose" in left]
        if "row-start" in left:
            voices, judged = r.cfg["bake"]["voices"], r.cfg["eval"]["voices"]
            if t["voice"] not in voices or t["voice"] not in judged:
                files.append(f"the row's voice {t['voice']!r} ([language_row].voice, or [train].speaker_name) has to be in [bake].voices and in [eval].voices")
            if both := set(r.cfg["train"].get("languages", {}).get("names", {})) & set(t["plan"]["names"]):
                files.append(f"[train.languages] trains {', '.join(sorted(both))} already, and [language_row] would add it a second time: set [language_row].add = false")
        if "row-choose" in left and not new:
            for what, at, has in row_disk(r):
                if (free := shutil.disk_usage(at).free / 1e9) < (want := t["min_free_gb"] - has):
                    files.append(f"{free:.0f} GB are free under {what}, and the row needs {want:.0f}" + (" more" if has >= 0.5 else "") + " ([language_row].min_free_gb)")
    if "languages" in left:
        if r.paths.get("language_lines"):
            need(("languages",), "language_lines", "your own sentences", check)
        else:
            need(("languages",), "fleurs", f"the sentences of every language, 2.3 GB; {WHERE}", check)
            at, known = Path(r.paths.get("fleurs") or "."), module("language_text").LANGUAGES
            if at.exists() and r.paths.get("fleurs") and (gone := [n for n, x in known.items() if not any((at / "data" / x.fleurs / f"{p}.tsv").is_file() for p in ("dev", "test"))]):
                check.append(f"FLEURS_ROOT ({at}) has no data/<language>/dev.tsv or test.tsv for {', '.join(gone)}; {WHERE}")
        if r.paths.get("baseline_gguf") and not r.dry:
            try:
                baseline(r)
            except SystemExit as e:
                check.append(str(e))
        check += [f"{k} ({v}) is not on this machine; {WHERE}" for k, v in away.items()]
    return files, check


def say_lacks(r: Recipe) -> list[str]:
    """Prints what is missing, and returns what the files themselves need."""
    files, check = lacks(r)
    for x in files:
        print(f"  MISSING  {x}")
    for x in check:
        print(f"  MISSING, for the language check at the end alone  {x}")
    if check:
        print("  The files will be made without it. Then the run ends with an error, because nobody has checked their languages. Nothing is lost: "
              "add what is missing, give the same command again, and only the check is run")
    if "languages" in run_order(r) and not r.paths.get("baseline_gguf"):
        print(f"  NOTE BASELINE_GGUF is not set (v0.0.1 as published; {WHERE}). The check at the end needs it for Cantonese, which will be not shown")
    return files


def changed_since(r: Recipe, stage: str) -> list[str]:
    """What this finished stage was made with and the present run is not: skipping it leaves that out."""
    rec, notes = json.loads((r.work / "records" / f"{stage}.json").read_text(encoding="utf-8")), []
    if made_of(r, stage) is None:                       # else `done` has compared all that the stage is made of
        if "settings_sha256" in rec:
            if rec["settings_sha256"] != settings_id(r):
                notes.append(f"{r.config_path.name} has changed since")
        elif rec.get("config_sha256") not in (None, sha256(r.config_path)):
            notes.append(f"{r.config_path.name} has changed since" + ("" if "candidates" in r.prof else ", and an earlier version of the recipe did not write down "
                         "where. If it is only under [language_row] or [convert], you have nothing to do"))
    if (was := rec.get("row_start_given")) is not None and was != r.paths.get("row_start", ""):
        notes.append(f"it started from {was or 'the v0.0.5 put together here'}, and [paths].row_start is now "
                     f"{r.paths.get('row_start') or 'empty'}")
    return notes


OWN_FOLDER = "another `key` under [convert], or the new build overwrites this one's converted files"
OTHER_CLIPS = "change seed_word under [language_row.clips], which makes other clips (about half an hour), or "
WAYS_ON = {"row-clips": OTHER_CLIPS, "row-train": OTHER_CLIPS,
           "row-choose": "change seed_word under [language_row.choice], which has the steps read again from other starting numbers (about 12 minutes), or "}


def way_on(r: Recipe, stage: str, why: str) -> str:
    """What to do when a stage of the row stops. Its checks have fixed starting numbers, so the same command can stop at the same place."""
    if r.dry or stage not in ROW_STAGES or not adds_row(r) or NO_STEP in why:       # that one names its own
        return ""
    return (f"\nYour Cantonese model is as it was, in {export_dir(r)}. When the cause above is mended, the same command goes on from here. If it stops here again, "
            f"you can {WAYS_ON.get(stage, '')}set [language_row].add = false and finish without Mandarin")


def run_all(r: Recipe) -> None:
    """Every stage of the profile's run, skipping those this profile already finished, but never the last check: a run whose
    files were refused is refused again, and files can change after they passed. Stops at the first stage that fails, naming
    its log."""
    if not r.profile:
        raise SystemExit("run needs --profile NAME (the profiles: [profile.*] in the config)")
    print(f"profile {r.profile}: pins")
    for note in check_pins(r):
        print(f"  NOTE {note}")
    alone = "candidates" not in r.prof and not adds_row(r)
    if alone:
        print(without_row(r))
    if (gone := say_lacks(r)) and not r.dry:
        raise SystemExit("nothing was started, because the run would stop later: " + "; ".join(gone))
    for stage in run_order(r):
        if stage not in ALWAYS and not r.dry and done(r, stage):
            print(f"=== {stage}: finished already ({r.work / 'records' / (stage + '.json')}); skipped")
            for what in changed_since(r, stage):
                print(f"  NOTE {what}. The stage was not made again: for the present settings, give a new RECIPE_WORK{', and ' + OWN_FOLDER if 'candidates' not in r.prof else ''}")
            continue
        print(f"=== {stage}", flush=True)
        try:
            if stage == "languages" and not r.dry and (gone := lacks(r)[1]):
                raise SystemExit("NOBODY HAS CHECKED THE LANGUAGES OF THESE FILES. Missing: " + "; ".join(gone) + ". Add it and give the same command again: "
                                 "only the check is run")
            STAGES[stage](r)
            if stage == "select" and not r.dry:
                check_selection(r)
        except SystemExit as e:
            log = r.work / "logs" / f"{stage}.log"
            there = f"\nThe files are finished and stay where they are: {', '.join(f['talker'] for f in made_files(r))}" if stage == "languages" else ""
            raise SystemExit(f"run stopped at {stage}: {e} (log {log}){there}{way_on(r, stage, str(e))}")
    print(f"profile {r.profile}: every stage finished" + (" (dry run)" if r.dry else ""))
    if alone:
        print(without_row(r))
    elif adds_row(r):
        plan = r.cfg["language_row"]["plan"]
        print(f"Ask the files for Cantonese by the name {plan['copy'][plan['train'][0]]}, and for Mandarin by {' or '.join(plan['names'])}. No person has listened to this build's Mandarin")
    if "languages" in run_order(r) and not r.dry:
        open_ = json.loads((r.work / "records" / "languages.json").read_text(encoding="utf-8"))["not_shown"]
        print("Every language was tested, and none is lost" if not open_ else "No language is lost as far as the test shows. NOT SHOWN, which is not a pass: " + "; ".join(open_))
    tested = "tested their languages and nothing else" if "languages" in run_order(r) else "did not test them"
    print(f"This made the files. It {tested}: `python recipe.py ready --profile {r.profile}` says what to run before you publish")


# ---------------------------------------------------------------------------------------------------- a language's own row
# One row of the codec table, for `cmn` and `mandarin`, added to a finished model. They write under <work>/row. Two uses:
#   a build of your own   row-start, row-lines, row-clips, row-train, row-choose: the model that this run trained, your voice, and a
#                         written rule for the step. `convert` then takes the model with the row (docs/other-languages.md)
#   v0.0.6 again          the profile's own list, from the published v0.0.5 adapter to row-verify: the seed, the step and the
#                         hashes of the release (docs/rebuild-v0.0.6.md)
ROW_PINS = ("base_model_revision", "runtime_pin", "base_name", "base_voice_sha256", "start_sha256", "sentences_sha256",
            "codec_sha256")
ROW_CLIP_PINS = ("made", "clips_sha256", "train_sha256", "dev_sha256", "kept")


def adds_row(r: Recipe) -> bool:
    """Does this build get a language row of its own? The one setting is [language_row].add."""
    return "candidates" not in r.prof and bool(r.cfg.get("language_row", {}).get("add"))


def row_key(r: Recipe) -> str:
    return r.cfg["language_row"].get("key") or f"{r.cfg['convert']['key']}-row"


def row_table(r: Recipe) -> dict:
    """[language_row], after the profile's pins and candidates were looked through. A gap is refused by its name."""
    if adds_row(r):
        t = r.cfg["language_row"]
        return {**t, "voice": t.get("voice") or r.cfg["train"]["speaker_name"], "key": row_key(r)}
    if "candidates" not in r.prof:
        raise SystemExit("the row-* stages add a language to a model, and [language_row].add is false in recipe.toml. Set it to true, or give --profile v0_0_6")
    pins, all_of = r.prof.get("pins", {}), r.prof["candidates"]
    missing = [k for k in ROW_PINS if not pins.get(k)] + [f"clips.{k}" for k in ROW_CLIP_PINS if not pins.get("clips", {}).get(k)]
    missing += [f"candidates.{n}.{k}" for n, c in all_of.items() for k in ("seed", "step", "sha256") if not c.get(k)]
    if missing:
        raise SystemExit(f"[profile.{r.profile}] leaves out {', '.join(missing)}")
    if (released := r.prof.get("released", "")) and released not in all_of:
        raise SystemExit(f"[profile.{r.profile}].released = {released!r} is not one of its candidates: {', '.join(all_of)}")
    return r.cfg["language_row"]


def row_candidates(r: Recipe) -> dict[str, dict]:
    """The released candidate, or all of them while none is released."""
    row_table(r)
    if "candidates" not in r.prof:
        raise SystemExit("this stage makes or checks a released row, and needs --profile v0_0_6. For a row of your own: row-choose, then convert")
    released = r.prof.get("released", "")
    return {n: c for n, c in r.prof["candidates"].items() if released in ("", n)}


def row_seeds(r: Recipe) -> dict[str, int]:
    """{a name for the training run: its seed}."""
    if adds_row(r):
        seed = r.cfg["language_row"]["train"]["seed"]
        return {f"seed-{seed}": seed}
    return {n: c["seed"] for n, c in row_candidates(r).items()}


def row_steps(t: dict) -> list[int]:
    """The steps that row-train saves, but for the untrained one."""
    s = t["train"]
    return sorted({*range(s["checkpoint_every"], s["steps"] + 1, s["checkpoint_every"]), s["steps"]})


def row_start(r: Recipe) -> Path:
    """The finished model that gets the row."""
    if adds_row(r):
        return export_dir(r)
    given = r.paths.get("row_start")
    return Path(given) if given else r.work / "row" / "start"


def row_gguf(r: Recipe, what: str) -> Path:
    """A folder of its own for every converted file: the renderer takes the one talker it finds."""
    return gguf_dir(r).with_name(f"{row_key(r)}-{what}")


def row_file(r: Recipe, what: str) -> Path:
    return row_gguf(r, what) / f"qwen-talker-{row_gguf(r, what).name}-q8_0.gguf"


def only_row_command(r: Recipe, after: Path) -> list:
    """Every weight of a converted file against the file without the row, byte for byte."""
    plan = r.cfg["language_row"]["plan"]
    return [r.py, SRC / "row_package.py", "only-row", "--before", row_file(r, "start"), "--after", after, "--row",
            plan["names"][plan["train"][0]], "--names", json.dumps(plan["names"])]


def row_rec(r: Recipe, stage: str) -> dict:
    p = r.work / "records" / f"{stage}.json"
    if r.dry:
        return {}
    again = f"run `recipe.py {stage}{f' --profile {r.profile}' if r.profile else ''}` first"
    if not p.is_file():
        raise SystemExit(f"{p} is missing: {again}")
    if other := made_otherwise(r, stage):
        raise SystemExit(f"{stage} was made for something else than what is there and what recipe.toml says now (different: {', '.join(other)}): {again}, and then "
                         "the stages after it")
    if not there(r, stage):
        raise SystemExit(f"the files of {stage} are gone, or are no longer the ones that it made: {again}")
    return json.loads(p.read_text(encoding="utf-8"))


def link_tokenizer(r: Recipe, out: Path) -> None:
    """The base's speech_tokenizer as a link: apply_adapter.py copies its 682 MB when the folder has none."""
    if r.dry:
        return
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "speech_tokenizer").exists():
        (out / "speech_tokenizer").symlink_to((r.path("base_model") / "speech_tokenizer").resolve(), target_is_directory=True)


def hashes(r: Recipe, *files: Path) -> dict[str, str | None]:
    """What a stage writes down of the files that it made: `there` compares them."""
    return {} if r.dry else {str(f): file_id(f) for f in files}


def own_row_start(r: Recipe) -> None:
    """The model that this run trained, and the untouched base with the same voice rows, both converted."""
    t, start = row_table(r), row_start(r)
    if not r.dry:
        need_export(r)
        cfg = json.loads((start / "config.json").read_text(encoding="utf-8"))
        require_size(cfg, model_size(r), start)
        if t["voice"] not in (there := cfg["talker_config"].get("spk_id") or {}):
            raise SystemExit(f"{start} has no voice {t['voice']!r}; it has {', '.join(there) or 'none'}. The row's voice is [language_row].voice, or else [train].speaker_name")
        require_voices(r, start, cfg)                   # `convert` asks for it too, an hour later
        if both := set(cfg["talker_config"].get("codec_language_id") or {}) & set(t["plan"]["names"]):
            raise SystemExit(f"{start} has a language {' and '.join(sorted(both))} already: set [language_row].add = false")
        row_file(r, "start").unlink(missing_ok=True)    # the converter keeps a file that it finds, damaged or not
    r.run("row-start", [r.py, SRC / "gguf_backend.py", "--convert", start, "--key", row_gguf(r, "start").name])
    voices = r.cfg["eval"]["voices"]
    base = base_with_voice(r, voices if t["voice"] in voices else [t["voice"]], r.work / "languages", "row-start")
    r.record("row-start", {"start": str(start), "voice": t["voice"], "base_voice": str(base), "made_of": None if r.dry else made_of(r, "row-start"),
                           "files": hashes(r, row_file(r, "start"), base), "start_sha256": None if r.dry else file_id(start / "model.safetensors")})


def stage_row_start(r: Recipe) -> None:
    """The model that gets the row, and the untouched base with its voices, both converted. For v0_0_6 the model is v0.0.5, put
    together from its adapter."""
    if adds_row(r):
        return own_row_start(r)
    row_table(r)
    pins, adapter, base = r.prof["pins"], r.path("v005_adapter"), r.path("base_model")
    if not r.dry:
        want = next(iter(r.prof["candidates"].values()))["sha256"]
        for name in ("adapter_model.safetensors", "extra_tensors.safetensors"):
            if not (adapter / name).is_file() or sha256(adapter / name) != want[name]:
                raise SystemExit(f"{adapter / name} is not the published v0.0.5's (sha256 {want[name]}): download the "
                                 "adapter again, at the revision v0.0.5")
        require_size(json.loads((base / "config.json").read_text(encoding="utf-8")), "1b7", base)
    voice, tool = r.work / "row" / "base-voice", ROOT / "scripts" / "apply_adapter.py"
    if r.paths.get("row_start"):
        print(f"v0.0.5 is given at {row_start(r)} ([paths].row_start)")
    else:
        link_tokenizer(r, row_start(r))
        r.run("row-start", [r.py, tool, "--base", base, "--adapter", adapter, "--out", row_start(r)])
    link_tokenizer(r, voice)
    r.run("row-start", [r.py, tool, "--base", base, "--adapter", adapter, "--out", voice, "--voice-only",
                        "--expect-sha256", pins["base_voice_sha256"]])
    for d, what in ((row_start(r), "start"), (voice, "base-voice")):
        r.run("row-start", [r.py, SRC / "gguf_backend.py", "--convert", d, "--key", row_gguf(r, what).name])
    rec = {"start": str(row_start(r)), "row_start_given": r.paths.get("row_start", ""), "base_voice": str(voice)}
    if not r.dry:
        rec["start_sha256"] = sha256(row_start(r) / "model.safetensors")
        if rec["start_sha256"] != pins["start_sha256"]:
            print("NOTE this v0.0.5 is not bit for bit the one the release's row was trained in, which is not published. "
                  "The row you train will be another one, not the release's (docs/rebuild-v0.0.6.md)")
    r.record("row-start", rec)


def stage_row_lines(r: Recipe) -> None:
    t, out = row_table(r), r.work / "row" / "sentences.jsonl"
    r.run("row-lines", [r.py, SRC / "row_lines.py", "--archive", r.path("zhhk_mdc_archive"), "--data",
                        json.dumps(r.cfg["data"]["zhhk"]), "--lines", json.dumps(t["lines"]), "--expect-sha256",
                        "" if adds_row(r) else r.prof["pins"]["sentences_sha256"], "--out", out])
    r.record("row-lines", {"sentences": str(out), "sha256": None if r.dry else sha256(out), "made_of": made_of(r, "row-lines"), "files": hashes(r, out)})


def stage_row_clips(r: Recipe) -> None:
    t, out = row_table(r), r.work / "row" / "clips"
    start, _ = row_rec(r, "row-start"), row_rec(r, "row-lines")
    base = row_gguf(r, "base-voice") if "candidates" in r.prof else "<the base with your voice>" if r.dry else Path(start["base_voice"]).parent
    free = {} if r.dry else card_memory().check_floor(t["min_free_mib"], "[language_row].min_free_mib", python=r.py)
    t0 = time.time()
    r.run("row-clips", [r.py, SRC / "row_clips.py", "--lines", r.work / "row" / "sentences.jsonl", "--base",
                        base, "--cantonese", row_gguf(r, "start"), "--voice", t["voice"], "--name",
                        t["plan"]["train"][0], "--settings", json.dumps(t["clips"]), "--release",
                        json.dumps({} if adds_row(r) else r.prof["pins"]["clips"]), "--out", out])
    r.record("row-clips", {"card_free": free, "seconds": round(time.time() - t0), "made_of": None if r.dry else made_of(r, "row-clips"),
                           "files": hashes(r, *(out / f"{p}.jsonl" for p in ("train", "dev"))),
                           "clips": None if r.dry else json.loads((out / "clips.json").read_text(encoding="utf-8"))})


def run_tag(r: Recipe) -> str:
    """A training run in a folder that holds one of another model, other clips or other numbers is refused by the trainer. So the folder's
    name says what the run is made of."""
    if not adds_row(r):
        return ""
    if r.dry:
        return "-<what it is made of>"
    clips = [sha256(r.work / "row" / "clips" / f"{p}.jsonl") for p in ("train", "dev")]
    return "-" + hashlib.sha256(json.dumps([made_of(r, "row-train"), clips], sort_keys=True).encode()).hexdigest()[:8]


def stage_row_train(r: Recipe) -> None:
    """One run a seed. A run that was stopped goes on; one that is finished is left as it is."""
    t, work = row_table(r), r.work / "row"
    row_rec(r, "row-clips")
    s, plan, runs = t["train"], work / "plan.json", {}
    free = {} if r.dry else card_memory().check_floor(t["min_free_mib"], "[language_row].min_free_mib", python=r.py)
    if not r.dry:
        plan.write_text(json.dumps(t["plan"]) + "\n", encoding="utf-8")
    for n, seed in row_seeds(r).items():
        t0, out = time.time(), work / f"run-{n}{run_tag(r)}"
        if not r.dry and record_of(r, "row-train").get("runs", {}).get(n, {}).get("run") == str(out) and not there(r, "row-train"):
            shutil.rmtree(out, ignore_errors=True)      # the trainer keeps a finished run, damaged or not
        r.run("row-train", [r.py, TRAINER.parent / "train_language_rows.py", "train", "--start", row_start(r),
                            "--language_plan", plan, "--speaker", t["voice"], "--train_jsonl", work / "clips" / "train.jsonl",
                            "--dev_jsonl", work / "clips" / "dev.jsonl", "--out", out, "--seed", seed,
                            *[x for k in ("steps", "batch_size", "lr", "warmup", "checkpoint_every", "opening_frames",
                                          "max_opening_loss") for x in (f"--{k}", s[k])]])
        runs[n] = {"run": str(out), "seed": seed, "seconds": round(time.time() - t0),
                   "done": None if r.dry else json.loads((out / "done.json").read_text(encoding="utf-8"))}
    r.record("row-train", {"card_free": free, "runs": runs, "made_of": None if r.dry else made_of(r, "row-train"),
                           "files": hashes(r, *(f for x in runs.values() for f in sorted(Path(x["run"]).rglob("*")) if f.is_file()))})


NO_STEP = "NO STEP OF THE MANDARIN ROW MAY BE USED"


def stage_row_choose(r: Recipe) -> None:
    """Every saved step in a model of its own, one of them chosen by the rule in src/row_choice.py, and the model with that row."""
    t, work = row_table(r), r.work / "row"
    if not adds_row(r):
        raise SystemExit("the profile names the step of each of its rows, so there is nothing to choose")
    trained, (seed,) = row_rec(r, "row-train"), row_seeds(r)
    base = row_rec(r, "row-start").get("base_voice", "<the base with your voice>")
    run = work / f"run-{seed}{run_tag(r)}" if r.dry else Path(trained["runs"][seed]["run"])
    if not r.dry:                                       # the last choice counts until here: its model is made again
        (r.work / "records" / "row-choose.json").unlink(missing_ok=True)

    def export(step: int, to: Path) -> None:
        if not r.dry:
            shutil.rmtree(to, ignore_errors=True)       # made by an earlier run of this stage; the tokenizer in it is a link
        r.run("row-choose", [r.py, TRAINER.parent / "train_language_rows.py", "export", "--start", row_start(r), "--run", run,
                             "--step", step, "--out", to])
    files, out = {}, work / "choice"
    if not r.dry:
        (out / "choice.json").unlink(missing_ok=True)   # what an earlier try said
    try:
        for step in row_steps(t):
            model, files[step] = work / f"step-{step}", row_file(r, f"step-{step}")
            export(step, model)
            r.run("row-choose", [r.py, SRC / "gguf_backend.py", "--convert", model, "--key", row_gguf(r, f"step-{step}").name])
            r.run("row-choose", only_row_command(r, files[step]))
            if not r.dry:
                shutil.rmtree(model)
        r.run("row-choose", [r.py, SRC / "row_choice.py", "--dev", work / "clips" / "dev.jsonl", "--base", base, "--before", row_file(r, "start"),
                             *[f"--step={n}={f}" for n, f in files.items()], "--voice", t["voice"], "--name", t["plan"]["train"][0], "--rule",
                             json.dumps(t["choice"]), "--clips", json.dumps(t["clips"]), "--min-free-mib", t["min_free_mib"], "--out", out])
    except SystemExit as e:
        note = json.loads((out / "choice.json").read_text(encoding="utf-8")) if (out / "choice.json").is_file() else {}
        if not note or note["step"] is not None:
            raise
        why = ". ".join(f"Step {n}: {'; '.join(x)}" for n, x in note["refused"].items())
        raise SystemExit(f"{NO_STEP}, so this build has no Mandarin. {why}. Your Cantonese model is whole, in {export_dir(r)}. "
                         "To try another row, change [language_row.train].seed and give the same command again. To finish without Mandarin, set [language_row].add = false") from e
    finally:                                            # 2 GB and 4 GB each, made again by every try. `convert` makes the chosen one
        for step in () if r.dry else files:
            shutil.rmtree(row_gguf(r, f"step-{step}"), ignore_errors=True)
            shutil.rmtree(work / f"step-{step}", ignore_errors=True)
    choice = {"step": f"<the step in {out / 'choice.json'}>"} if r.dry else json.loads((out / "choice.json").read_text(encoding="utf-8"))
    export(choice["step"], work / "model")
    r.record("row-choose", {"model": str(work / "model"), "made_of": None if r.dry else made_of(r, "row-choose"), "choice": choice,
                            "files": hashes(r, *(f for f in sorted((work / "model").glob("*")) if f.is_file())), "model_sha256": None if r.dry else weights_sha256(work / "model")})


def stage_row_package(r: Recipe) -> None:
    """The row in the model, the adapter package that carries it, and a model built from that package and compared."""
    row_table(r)
    row_rec(r, "row-train")
    work, tool, out = r.work / "row", SRC / "row_package.py", {}
    for n, c in row_candidates(r).items():
        model, package, again = (work / f"{x}-{n}" for x in ("model", "package", "rebuilt"))
        if not r.dry:
            for d in (model, again):                    # made by an earlier run of this stage; the tokenizer in it is a link
                shutil.rmtree(d, ignore_errors=True)
        r.run("row-package", [r.py, TRAINER.parent / "train_language_rows.py", "export", "--start", row_start(r), "--run",
                              work / f"run-{n}", "--step", c["step"], "--out", model])
        r.run("row-package", [r.py, tool, "make", "--before", r.path("v005_adapter"), "--export", model, "--base-name",
                              r.prof["pins"]["base_name"], "--out", package])
        link_tokenizer(r, again)
        r.run("row-package", [r.py, ROOT / "scripts" / "apply_adapter.py", "--base", r.path("base_model"), "--adapter",
                              package, "--out", again])
        r.run("row-package", [r.py, tool, "rebuilt", "--export", model, "--rebuilt", again, "--package", package])
        if not r.dry:
            shutil.rmtree(again)
            out[n] = {"model": str(model), "package": str(package), "model_sha256": sha256(model / "model.safetensors")}
    r.record("row-package", {"candidates": out})


def stage_row_convert(r: Recipe) -> None:
    row_table(r)
    row_rec(r, "row-package")
    made = {}
    for n in row_candidates(r):
        q8d, q4d = row_gguf(r, n), row_gguf(r, f"{n}-q4_0")
        q8, q4 = row_file(r, n), q4d / f"qwen-talker-{q4d.name}.gguf"
        r.run("row-convert", [r.py, SRC / "gguf_backend.py", "--convert", r.work / "row" / f"model-{n}", "--key", q8d.name])
        r.run("row-convert", only_row_command(r, q8))
        if not r.dry:
            q4d.mkdir(parents=True, exist_ok=True)
        r.run("row-convert", [r.py, ROOT / "scripts" / "cp_requant.py", q8, q4, "--type", "q4_0", "--scope", "blocks"])
        made[n] = {"q8_0": str(q8), "q4_0": str(q4)}
    r.record("row-convert", {"talkers": made})


def row_first_difference(r: Recipe) -> str | None:
    """The first of the steps before the training that did not come out as the release's, in a rebuilder's words."""
    rec = lambda s: json.loads(p.read_text(encoding="utf-8")) if (p := r.work / "records" / f"{s}.json").is_file() else {}  # noqa: E731
    pins = r.prof["pins"]
    if rec("row-start").get("start_sha256", pins["start_sha256"]) != pins["start_sha256"]:
        return ("row-start: your v0.0.5 is not bit for bit the one the release's row was trained in, which is not published. "
                "So another row is what to expect here, and nothing has to be wrong (docs/rebuild-v0.0.6.md)")
    clips = rec("row-clips").get("clips")
    if clips and clips["clips_sha256"] != pins["clips"]["clips_sha256"]:
        return "row-clips: the clips are not the release's"
    if clips and any(f["sha256"] != pins["clips"][f"{part}_sha256"] for part, f in clips["files"].items()):
        return "row-clips: the training rows are not the release's"
    return None


def stage_row_verify(r: Recipe, files: list[Path] | None = None) -> None:
    """The last check: these files are the published ones, or this stops with an error. `files` are ones you name; without
    them, what row-package and row-convert made."""
    t = row_table(r)
    sys.path.insert(0, str(SRC))
    import row_package as rp
    row, some, released = t["plan"]["names"][t["plan"]["train"][0]], row_candidates(r), r.prof.get("released", "")
    want = {n: {**c["sha256"], rp.CODEC_FILE: r.prof["pins"]["codec_sha256"]} for n, c in some.items()}
    if r.dry:
        print(f"would compare the package and the two talkers with [profile.{r.profile}.candidates]: {', '.join(some)}")
        return
    if files:                                           # all of them have to be of one candidate
        tried = {n: rp.last_check(files, want[n], row) for n in some}
        best = max(tried, key=lambda n: sum(x[1] == "same" for x in tried[n]))
        results = {" and ".join(n for n in tried if tried[n] == tried[best]): tried[best]}     # some files are the same in both
    else:
        talkers = row_rec(r, "row-convert")["talkers"]
        results = {n: rp.last_check([r.work / "row" / f"package-{n}" / f for f in rp.PACKAGE_FILES]
                                    + [Path(talkers[n][k]) for k in rp.TALKERS if n in talkers], want[n], row)
                   for n in some}
        if absent := [n for n in some if n not in talkers]:
            raise SystemExit(f"candidate {', '.join(absent)} was not converted: run `recipe.py row-convert --profile {r.profile}`")
    bad = {}
    for n, rows in results.items():
        print(f"candidate {n}" + (" (the released one)" if n == released else " (recipe.toml names no released one)" if not released else ""))
        for name, state, got in rows:
            print(f"  {state:12s}  {name:30s} {got}" + ("  also v0.0.5's" if state == "same" and name in rp.ALSO_V005 else ""))
        bad[n] = [name for name, state, _ in rows if state != "same"]
    first = None if files else row_first_difference(r)
    if not files:
        r.record("row-verify", {"candidates": {n: [dict(zip(("file", "state", "sha256"), x)) for x in v] for n, v in results.items()},
                                "same": not any(bad.values()), "first_difference": first})
    if any(bad.values()):
        raise SystemExit("not the same: " + "; ".join(f"candidate {n}: {', '.join(v)}" for n, v in bad.items() if v)
                         + (f"\nthe first step that differs is {first}" if first else ""))
    print(rp.without_the_row([x[0] for v in results.values() for x in v])
          or "same" + ("" if released else ", as a candidate: recipe.toml names no released one"))


# ---------------------------------------------------------------------------------------------------- check, status
def stage_check(r: Recipe) -> None:
    print("paths (recipe.toml [paths], ${VAR} from the environment):")
    for k, raw in r.cfg["paths"].items():
        v = r.paths.get(k, "")
        state = "unset" if not v else ("ok" if Path(v).exists() else "missing")
        print(f"  {state:8s} {k:20s} {v or raw}")
    print(f"python: {r.py}")
    mods = "torch qwen_tts peft mlflow accelerate transformers safetensors librosa soundfile scipy pycantonese funasr " \
           "qwen_asr opencc speechbrain torchaudio"
    probe = ("import importlib, sys\nbad = []\nfor m in sys.argv[1:]:\n    try:\n        importlib.import_module(m)\n"
             "    except Exception as e:\n        bad.append(f'{m} ({type(e).__name__})')\nprint('missing: ' + ', '.join(bad) if bad else 'all importable')")
    if r.dry:
        print(f"would probe imports: {mods}")
    else:
        res = subprocess.run([r.py, "-c", probe, *mods.split()], capture_output=True, text=True,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        print("modules: " + (res.stdout.strip() or res.stderr.strip()[-300:]))
    a = runtime(r)
    print("gguf runtime: " + ("usable" if a["usable"] else "NOT usable") + f" (cli {a['cli_present']}, converter "
          f"{a['converter_present']}, codec {a['codec_present']}); build: bash scripts/build_gguf_runtime.sh")
    probe = card_memory().free_mib(python=r.py)
    print(f"card free: {probe['mib']} MiB ({probe['method'] or 'not measured: ' + '; '.join(probe['errors'])})")
    if r.cfg["train"].get("languages") is not None:     # a plan the trainer would refuse is refused before the data stages
        plan = language_flags(r)
        r.run("check", [r.py, TRAINER.parent / "languages.py", plan[1], r.path("base_model"), *plan[3:4]])


def stage_status(r: Recipe) -> None:
    names = [coll_names(r, w)[k] for w in SETS for k in ("raw", "sidon", "dyn", "final")]
    names += [f"short-{a}" for a in [c["arm"] for c in candidates(r)] + [r.cfg["eval"]["baseline_name"]]]
    if r.dry:
        print("would show: " + ", ".join(names))
        return
    st, cli = r.store()
    cli.cmd_status([n for n in names if (st.ROOT / n).exists()])


STAGES = {"check": stage_check, "select": stage_select, "cleanup": stage_cleanup, "sets": stage_sets,
          "train-lang": stage_train_lang, "train-spk": stage_train_spk, "bake": stage_bake, "convert": stage_convert,
          "render": stage_render, "gate": stage_gate, "card": stage_card, "pages": stage_pages, "status": stage_status,
          "languages": stage_languages, "endings": stage_endings, "listened": stage_listened, "ready": stage_ready, "score": stage_score, "verify": stage_verify, "row-start": stage_row_start, "row-lines": stage_row_lines,
          "row-clips": stage_row_clips, "row-train": stage_row_train, "row-choose": stage_row_choose, "row-package": stage_row_package,
          "row-convert": stage_row_convert, "row-verify": stage_row_verify}


def main() -> int:
    ap = argparse.ArgumentParser(prog="recipe.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "run", "requant-check"], help="the stage to run")
    ap.add_argument("--dry-run", action="store_true", help="print what the stage would run, and run nothing")
    ap.add_argument("--config", type=Path, default=ROOT / "recipe.toml")
    ap.add_argument("--profile", help="lay [profile.NAME] over the config (required by run, verify, requant-check)")
    ap.add_argument("--q8", type=Path, help="requant-check: the published q8_0 talker; languages, endings, ready: the 8-bit file "
                    "that the 4-bit ones in --files were made from")
    ap.add_argument("--files", type=Path, nargs="+", help="row-verify, languages, endings, ready: these files instead of the "
                    "ones the stages made")
    ap.add_argument("--code", help="listened: the code that a listening page gives when it is done")
    ap.add_argument("--accept", action="append", default=[], metavar="ARM", help="listened: the owner of the release accepts this file and "
                    "voice, by the name that `listened --code` prints. Needs --why")
    ap.add_argument("--reject", action="append", default=[], metavar="ARM", help="listened: the owner of the release rejects it. Needs --why")
    ap.add_argument("--why", help="listened: the reason, in the owner's words")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    r = Recipe(a.config, a.dry_run, a.profile)
    if a.dry_run:
        print(f"[dry run] {a.stage}: nothing is executed or written")
    if a.stage in ("verify", "requant-check") and not a.profile:
        raise SystemExit(f"{a.stage} needs --profile NAME")
    if a.stage == "run":
        run_all(r)
    elif a.stage == "requant-check":
        stage_requant_check(r, a.q8)
    elif a.stage == "row-verify":
        stage_row_verify(r, a.files)
    elif a.stage in ("languages", "endings", "ready"):
        STAGES[a.stage](r, a.files, a.q8)
    elif a.stage == "listened":
        stage_listened(r, a.code, a.accept, a.reject, a.why)
    else:
        try:
            STAGES[a.stage](r)
        except SystemExit as e:
            if more := way_on(r, a.stage, str(e)):
                raise SystemExit(f"{e}{more}") from None
            raise
        if a.stage == "check":                          # `run` says it before its first stage
            say_lacks(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())

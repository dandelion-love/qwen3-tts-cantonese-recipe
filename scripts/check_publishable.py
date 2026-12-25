"""Decide whether a file may cross into the repository intended for publication.

WHY THIS IS A SCRIPT AND NOT A PARAGRAPH. `.gitignore` blocks `*.jsonl` wholesale
because prepared/train manifests carry `audio_codes` that decode back to
near-original audio, and one reached a public fork on 2026-08-24 -- after 2,004
corpus .wav files were already committed, which ignoring does not untrack. The lab
made one narrow exception, for a log file, and wrote its standard down beside it:

    verified 0 CJK characters, 0 contributor identifiers, no audio_codes

That verification was done once, by hand, in prose, and it became FALSE: the file
later held 8 CJK characters. They were harmless -- 要緊, 關係 and the known-hard
set, in a note ABOUT a detector -- but the claim gating the file was no longer true
of the file, and nobody would have noticed. Granting a second exception on the same
basis would inherit a gate that has already drifted.

So the standard becomes executable. Run it, do not quote it.

    python scripts/check_publishable.py --path docs/measuring.md
    python scripts/check_publishable.py --self-test

THE TEST THAT MATTERS is not "does this file mention restricted material" but
"could any of it be RECONSTRUCTED from this file". Those give very different
answers, and only the second one decides. A stage log naming a clip is a reference;
a manifest carrying that clip's codec tokens is the clip.

Exit 0 publishable, 1 blocked, 2 usage.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

HAN = re.compile(r"[一-鿿]")
# The audio_codes PAYLOAD, not the field name. Matching the bare name blocked every
# script that merely reads the field -- dataset.py, prepare_data.py, the preflight
# queue's `r.get("audio_codes")` guard. Those carry no codes; they are how codes are
# kept out of things. Requiring the list separates carrying from handling.
CODES = re.compile(r'"audio_codes"\s*:\s*\[')
# ...AND THE SAME PAYLOAD UNDER ANY OTHER KEY, which the rule above cannot see.
#
# WHAT DOES *NOT* EVADE IT, checked first and recorded because it is the plausible
# story and it is wrong. Building the row by interpolation --
#
#     row = '{"audio_codes": [' + str(P) + ']}'
#
# -- evades nothing. `CODES` matches that source line, because the key and its opening
# bracket, `"audio_codes": []` less the close, are right there in it (written closed here
# so this comment measures as an empty array: the recipe repository's copy refuses an
# unclosed one, see check_clean_room.py), and it matches the emitted bytes too, for
# the same reason. Concatenation does not separate the key from the bracket in either
# the writer or the written. Verified against this regex before any of the below was
# written; do not re-derive it.
#
# WHAT ACTUALLY EVADES IT is the key itself, which is a free variable in a way the
# payload is not:
#
#     {"codes": [...]}              a rename, one word
#     {'audio_codes': [...]}        Python repr instead of json.dumps -- CODES
#                                   requires DOUBLE quotes, and `print(row)` on a dict
#                                   writes single ones
#     [[...], [...]]                a bare array in a .json file, no key at all
#
# `check_clean_room`'s base64 rules do not reach any of them either: decimal digits and
# commas are not a base64 run, and the decoded-magic test has nothing to decode. So a
# file carrying the same integers that leaked in 2026-08 passed check_clean_room's
# `--paths`, the check the lab runs on files copied in from outside before `git add`.
# Demonstrated through that check before this rule existed, not theorised.
#
# The second net therefore refuses on SHAPE: a large integer-only bracketed literal,
# whatever key introduces it, or none. The key was the attacker's free variable; the
# integers are not, the same way the extension is free in check_clean_room.py and the
# audio is not.
#
# THE THRESHOLD IS MEASURED IN BOTH DIRECTIONS, the same way OPAQUE_MIN_B64 is in
# check_clean_room.py, because a number picked for feel is the thing that gets the gate
# switched off.
#
#   WHAT A REPOSITORY LEGITIMATELY CARRIES. Every tracked file of the lab was walked for
#   the largest bracketed region containing nothing but integers, separators and nested
#   brackets. 284 files contain one. The ceiling is **48** -- a 24-pair defect-loci
#   list in one listening study's results. Five files reach 32 or more; NONE reaches 64.
#   Test fixtures, seeds, tensor shapes and segment-index lists all sit far below.
#
#   WHAT A PAYLOAD LOOKS LIKE. trainer/dataset.py annotates the field `# t, 16` --
#   sixteen codebook tokens per frame -- and three measured clips put the codec at
#   exactly 12.5 frames per second (222 frames / 17.76 s, and 140 / 11.2, and
#   113 / 9.04). That is **200 integers per second of audio**. The speaker set of 343
#   clips is 0.54 h, a 5.7 s mean clip, so one average row of a prepared manifest is
#   about 1,130 integers.
#
# 256 sits 5.3x above everything the tree actually holds and catches any clip longer
# than 1.28 seconds -- under a quarter of one average clip here.
#
# WHAT IT COSTS: a future integer array between 49 and 255 tokens is refused. The known
# growth path is the defect-loci list, which scales with clips judged; the largest
# listening study run so far judged 82 clips and produced 24 pairs, so reaching 128
# pairs needs a study roughly five times the biggest yet attempted. When that happens
# the answer is to re-measure and raise this number with the new ceiling recorded
# beside it, not to switch the rule off.
#
# WHAT IT LETS THROUGH, stated rather than left to be discovered:
#   * a payload under 256 integers -- less than 1.3 s of audio, under a quarter of one
#     clip. A whole manifest row, and any file of rows, is an order of magnitude past
#     it.
#   * a payload deliberately chunked into sub-256 pieces by someone who has read this
#     constant. No content threshold survives an adversary who knows it; this rule is
#     for the accidental and the shape-shifted, and `CODES` above -- which has no size
#     floor at all -- remains the primary net for the ordinary key form.
#   * FLOATS. The walk requires integers: no decimal point, no exponent. That is what
#     spares the 32-float latency arrays in benchmark results and every future
#     embedding, probability vector or confusion matrix, which is the single biggest
#     false-positive saving available here. It costs nothing against real codes, which
#     are integral by construction -- dataset.py reads them straight into a
#     `torch.long` tensor -- but a payload rewritten as `1.0, 2.0` evades this rule.
NUMERIC_MIN_TOKENS = 256

_INT_LEAD = frozenset("-0123456789")
_DIGITS = frozenset("0123456789")
_ARRAY_SEP = frozenset(", \t\r\n")


def max_int_array(raw: str) -> int:
    """Largest count of integer tokens in any bracketed region holding NOTHING BUT
    integers, separators and nested brackets.

    A bracket-depth walk rather than a regex, because `audio_codes` is a list of lists
    -- sixteen tokens per frame, one list per frame -- and the count that matters is
    the whole payload, not one frame. A regex for a flat numeric array would read the
    real shape as thousands of separate 16-element arrays and never fire.

    Any character outside the integer/separator/bracket alphabet abandons the region,
    so `[0, "x"]`, `x[0:10]`, `[1, 2, ...]` with an ellipsis and a float array are all
    counted as nothing. A regex character class such as `[0-9]` yields 2 and a slice
    yields 0; neither is anywhere near the threshold.
    """
    best = 0
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] != "[":
            i += 1
            continue
        depth = 0
        count = 0
        j = i
        ok = True
        while j < n:
            c = raw[j]
            if c == "[":
                depth += 1
                j += 1
            elif c == "]":
                depth -= 1
                j += 1
                if depth == 0:
                    break
            elif c in _ARRAY_SEP:
                j += 1
            elif c in _INT_LEAD:
                k = j + 1
                while k < n and raw[k] in _DIGITS:
                    k += 1
                count += 1
                j = k
            else:
                ok = False
                break
        if ok and depth == 0:
            if count > best:
                best = count
            i = j          # the region is consumed, and its nested brackets with it
        else:
            i += 1
    return best


# Numbered clips under the research corpus's audio directory.
#
# THE DIRECTORY IS OFTEN REACHED THROUGH A VARIABLE. Matching only the literal
# path missed four shell scripts in the lab's earlier repository, every one of which
# sets DATA=$REPO/Dataset-Cantonese-Training and then names
# `$DATA/audio/8026.wav` -- beside REFTEXT holding that clip's verbatim
# transcript. A missed clip is worse than a false positive: a false positive
# gets argued with, a miss reports clean. Any `<var>/audio/<digits>.wav` counts.
# Synthesised renders are safe from this: they are named t09k101_001.wav and
# held-7668.tuned.wav, never bare digits under audio/.
CORPUS_CLIP = re.compile(
    r"Dataset-Cantonese-Training/audio/"
    r"|(?<![\w.])\./audio/\d+\.wav"
    r"|\$\{?\w+\}?/audio/\d+\.wav"
    # ...and pathlib joins it the same way python does:
    #   VOICE = DATA / "audio" / "7668.wav"
    # One script named the reference voice for a whole night of scoring
    # like this, and the two patterns above walked straight past it.
    r'|/\s*"audio"\s*/\s*"\d+\.wav"'
    r'|/\s*"audio/\d+\.wav"')
# Common Voice client_ids are 128 hex characters. Git and HuggingFace object hashes
# are 40, and a model snapshot path carries one -- the first version of this matched
# 40+ and BLOCKED a log file on
# `snapshots/0c0e3051f131929182e2c023b9537f8b1c68adfe`, a model revision with no
# person behind it. A gate that blocks on a model hash gets overridden by hand, and
# an overridden gate is not a gate.
#
# 64 DID NOT SEPARATE THEM EITHER, and "64 or more" is the reason why: a sha256
# digest is exactly 64 hex, so every Docker image digest, pip lock hash and frozen
# manifest checksum in the lab read as a contributor. That blocked two startup
# scripts, a Dockerfile, a lock file and four benchmark result files, none of which
# has a person behind it. Match the
# client_id's own length exactly instead -- 128 -- which no content digest reaches.
#
# `client_id` as a bare word is the field NAME, and this project has eight scripts
# whose job is to read that column out of Common Voice -- audit, selection, audition,
# blend verification. None of them carries a contributor. Require the JSON shape of a
# row that holds one, the same handling-versus-carrying line drawn for audio_codes.
#
# The speaker-id rule below is deliberately NOT narrowed to match. It is the one that
# guards the de-identification the lab's history was rewritten twice to achieve, and
# a lab script that collects listening answers trips it on the render levers `spk16`
# and `spk54` -- which sit beside `t0`, `t06`, `tsamp` and `wide` and are not people.
# One cosmetic false positive is the cheaper mistake.
#
# A CC-0 client_id IS NOT A BLOCK, and this control used to say it was. That was a
# third over-match, in the same family as the 40-hex and 64-hex ones above but
# worse, because it contradicted the project's own position rather than merely being
# noisy. That position places the exposure in the VOICE -- the timbre is what
# identifies a person -- and does not say the pseudonym may not be written down: the
# lab's audition keys have carried them since its first commit, as the record of which
# contributor each trial heard.
#
# So the id is now REVIEW, not BLOCK. What stays blocking is a contributor's REAL
# NAME, which is the thing CC-0 genuinely does not cover and which no amount of
# licence makes publishable.
CONTRIBUTOR = re.compile(
    r"\bspk_?\d{2,}\b")
# ...AND THE RULE IS STILL NOT NARROWED. What follows is a carve-out of three named
# tokens, not a change to the pattern, and the difference is the point: narrowing the
# regex would weaken it against identifiers nobody has seen yet, while an enumerated
# list can only ever be wrong about the three things on it.
#
# WHY IT WAS NEEDED. In the lab CONTRIBUTOR-IDS fired on 12 of 853 tracked files. Ten
# of them were the records of one comparison of data sizes, and every hit in them was
# `spk343` or `spk777`, 278 and 281 occurrences. A reviewer facing twelve undeclared
# files where ten are the same two words from the same comparison stops reading the
# list, and a list nobody reads is the same as no list.
#
# VERIFIED, NOT ASSUMED. That comparison's own specification defines the arms: `spk343`
# is 343 clips, 0.54 h; `spk777` is 777 clips, 1.19 h, of the SAME contributor; and
# `spk2457` is 2,457 distinct clips from many. The digits are a CLIP COUNT and the
# rungs of a data-size ladder. Two of the three are the same person, so the token
# cannot be a speaker identifier -- it is what distinguishes two datasets cut from one
# donor.
#
# The project's actual identifiers for real people are the 128-hex Common Voice
# client_id (PSEUDONYM, below) and a donor label. `spkNNN` is not the form it uses for
# a person anywhere in the lab.
#
# WHAT IT COSTS: if a contributor were ever assigned the literal id `spk343`, `spk777`
# or `spk2457`, this gate would not see it. That is three specific strings, chosen
# because their digits are recorded clip counts, against ten files of noise removed.
#
# WHAT IS DELIBERATELY *NOT* CARVED OUT: `spk16` and `spk54`, the render levers sitting
# beside `t0`, `t06`, `tsamp` and `wide`. They stay a reported false positive because the file's own
# self-test requires `{"spk_id": {"spk16": 3000}}` to BLOCK -- the same token in a
# speaker slot IS a speaker id, and excusing the word would break the case that proves
# the rule still works. One cosmetic false positive is still the cheaper mistake; ten
# is not.
ARM_NAMES = frozenset({"spk343", "spk777", "spk2457"})
# A pseudonymous Common Voice contributor id: the 128-hex value, or a row carrying
# one. Reported so a human looks, not refused.
PSEUDONYM = re.compile(
    r'"client_id"\s*:\s*"'
    r"|\b[0-9a-f]{128}\b")
# A donor's real-world name, attached to a voice record. This is the line CC-0 does
# not reach: a pseudonym plus a name is no longer a pseudonym.
DONOR_NAME = re.compile(
    r'"(?:donor|contributor|speaker|voice)_?(?:real_?)?name"\s*:\s*"[^"]{2,}"'
    r'|"real_name"\s*:\s*"[^"]{2,}"', re.I)
# A real person's home directory, and therefore a username.
HOMEDIR = re.compile(r"/home/([A-Za-z0-9_.-]+)/|/Users/([A-Za-z0-9_.-]+)/")
# The names of the lab's private checkouts. Split, so that this file does not itself
# spell one out.
CHECKOUT = re.compile(r"qwen3-tts-(?:hk-cantonese-finetune|cantonese-lab)")
# AN INTERNAL ID: the label of one of the lab's own experiments, listening tests, tasks
# or work packages. The records behind them are private, so a public reader can look
# none of them up. Write what was found instead, with its number and date, or link to
# something public.
#
# Four shapes, described here and never written out, because this file is scanned too:
#   * EXP in either case, then three or four digits, joined or with a dash, an
#     underscore or a space between
#   * BM, a dash, and capitals or digits: a listening test's page
#   * TASK, BUG, EPIC, STORY or POLICY, a dash, words in capitals, a dash and a number
#   * W and two digits, standing alone and not after a dash (that is a week's date): a
#     work package
#
# WHAT IT LETS THROUGH, stated rather than left to be discovered: the page and task
# shapes in lower case or with underscores, the experiment shape joined by another mark
# (a longer dash, a dot, a number sign) or spelled out as a word, an issue number (no
# scanner can tell a private repository's from a public one's), a quotation, the name of
# a file that is not here, a page's own name without its prefix, and anything outside a
# file's contents -- a commit message, a branch, a file's name.
INTERNAL_ID = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?i:exp)[-_ ]?\d{3,4}(?!\d)"
    r"|BM-[A-Z0-9]{2,}(?:-[A-Z0-9]+)*"
    r"|(?:TASK|BUG|EPIC|STORY|POLICY)(?:-[A-Z][A-Z0-9]*)+-\d+"
    r"|(?<!-)W\d{2}(?![A-Za-z0-9]))")
# Exact strings of that shape that belong to somebody else and are public. Whole
# strings, like ARM_NAMES, so an entry can only ever be wrong about itself. Empty:
# nothing in this repository needs one.
PUBLIC_IDS: frozenset[str] = frozenset()


def internal_ids(raw: str, public: frozenset[str] = PUBLIC_IDS) -> list[str]:
    """The distinct internal ids in `raw`, less those declared public."""
    return sorted(set(INTERNAL_ID.findall(raw)) - public)


def classify(raw: str) -> list[tuple[str, str, str]]:
    """[(severity, code, detail)]. severity is BLOCK or FIX."""
    out: list[tuple[str, str, str]] = []

    if CODES.search(raw):
        out.append(("BLOCK", "AUDIO-CODES",
                    "carries audio_codes, which decode back to near-original audio. "
                    "This is the exact payload that leaked in 2026-08."))

    n_ints = max_int_array(raw)
    if n_ints >= NUMERIC_MIN_TOKENS:
        out.append(("BLOCK", "NUMERIC-PAYLOAD",
                    f"a bracketed literal of {n_ints} integers. At this project's "
                    f"200 integers per second of audio that is {n_ints / 200:.1f}s of "
                    f"a codec payload, and the largest integer literal anywhere in "
                    f"the tracked tree is 48. The rule above needs the codes key "
                    f"beside the bracket, which is one word an author can rename or "
                    f"drop; this one reads the shape instead."))

    n_clip = len(CORPUS_CLIP.findall(raw))
    if n_clip:
        out.append(("BLOCK", "CORPUS-CLIPS",
                    f"{n_clip} reference(s) to research-corpus audio. Even as bare "
                    f"paths these tie published results to restricted material."))

    contrib = sorted(set(CONTRIBUTOR.findall(raw)) - ARM_NAMES)
    if contrib:
        out.append(("BLOCK", "CONTRIBUTOR-IDS",
                    f"contributor or speaker identifiers: {contrib[:5]}"))

    named = DONOR_NAME.findall(raw)
    if named:
        out.append(("BLOCK", "DONOR-NAME",
                    f"{len(named)} donor record(s) carrying a real-world name. CC-0 "
                    f"waives copyright, not privacy or personality rights, and a "
                    f"pseudonym beside a name is no longer a pseudonym."))

    ids = internal_ids(raw)
    if ids:
        out.append(("BLOCK", "INTERNAL-ID",
                    f"{len(ids)} internal id(s): {ids[:5]}. Nobody outside can look "
                    f"one up. Say what was found in plain words, or link to something "
                    f"public. If it is somebody else's public name or, in "
                    f"your own copy, a name of yours, add it to PUBLIC_IDS."))

    if PSEUDONYM.search(raw):
        out.append(("REVIEW", "CONTRIBUTOR-PSEUDONYM",
                    "a pseudonymous Common Voice contributor id. Publishable under "
                    "the project's own reading -- the exposure is the voice, not the "
                    "identifier -- provided the surrounding material is CC-0 and no "
                    "real name is attached. If it keys research-corpus audio "
                    "instead, the CORPUS-CLIPS rule above is the one that applies."))

    homes = sorted({a or b for a, b in HOMEDIR.findall(raw)})
    if homes:
        out.append(("FIX", "USERNAME",
                    f"home directories expose a username: {homes}. Rewrite to "
                    f"$HOME or a placeholder before publishing."))

    n_checkout = len(CHECKOUT.findall(raw))
    if n_checkout:
        out.append(("FIX", "CHECKOUT-PATH",
                    f"{n_checkout} absolute path(s) into a named checkout. These "
                    f"make the file inert in any other clone and cross-link the "
                    f"repositories. Rewrite to $REPO_ROOT."))

    han = HAN.findall(raw)
    if han:
        out.append(("REVIEW", "CJK",
                    f"{len(han)} CJK character(s): {''.join(sorted(set(han))[:12])}. "
                    f"Transcripts are corpus content; prose ABOUT the language is "
                    f"not. A human decides which this is."))
    return out


# Fixtures for the NUMERIC-PAYLOAD rule.
#
# CLEAN ROOM: every integer below comes from an arithmetic progression written on this
# line. None of it was read from a manifest, a corpus file or any tokenizer, and none
# of it decodes to anything. What is under test is the gate's reaction to a SHAPE. They
# are also BUILT rather than written out, so this file does not itself acquire a
# 256-integer literal and start tripping the rule it defines -- the same reasoning
# check_clean_room.py's make_fixture() records for its must-be-refused page.
_PAYLOAD_300 = ", ".join(str((i * 7 + 13) % 1024) for i in range(300))
_PAYLOAD_255 = ", ".join(str((i * 7 + 13) % 1024) for i in range(255))
# 16 tokens per frame, 20 frames, nested exactly as dataset.py reads it: 320 integers.
_PAYLOAD_FRAMES = ", ".join(
    "[" + ", ".join(str((f * 16 + c) % 2048) for c in range(16)) + "]"
    for f in range(20))
# The measured ceiling of the real tree: a 24-pair defect-loci list, 48 integers.
_LOCI_48 = "[" + ", ".join(f"[{i}, {(i * 7) % 97}]" for i in range(24)) + "]"
# A 300-float latency array -- past the threshold in token count, and not integers.
_FLOATS_300 = "[" + ", ".join(f"{7.0 + i / 1000:.6f}" for i in range(300)) + "]"

# Joined here for the same reason: written whole, they would trip the rule they test.
_CHECKOUTS = ["-".join(("qwen3-tts", tail)) for tail in ("hk-cantonese-finetune",
                                                         "cantonese-lab")]

# Invented ids, one of each shape INTERNAL_ID names, joined at run time for that reason
# again. None is a real record's.
_IDS = ["EXP" + "-000", "exp" + "000", "_exp" + "0000_arm", "BM" + "-000-MADE-UP",
        "BM" + "-MADE-UP-1", "TASK" + "-MADE-UP-000", "BUG" + "-MADEUP-00", "W" + "00"]

SELF_TEST = [
    ("a prepared manifest -- the thing that actually leaked",
     '{"audio": "./audio/40.wav", "text": "你好", "audio_codes": [1,2,3]}',
     {"AUDIO-CODES", "CORPUS-CLIPS", "CJK"}),
    ("a queue log of synthesised renders",
     '{"t": "2026-09-05", "stage": "topk", "rc": 0, "note": "t09k101_001.wav"}',
     set()),
    ("the same, with a real home directory in it",
     '{"stage": "render", "run_dir": "/home/analyst/longtopk"}',
     {"USERNAME"}),
    ("a stage log naming a checkout",
     '{"stage": "x", "note": "/mnt/d/work/' + _CHECKOUTS[0] + '/scripts/a.py"}',
     {"CHECKOUT-PATH"}),
    ("the same, naming the other one",
     '{"stage": "x", "note": "/mnt/d/work/' + _CHECKOUTS[1] + '/scripts/a.py"}',
     {"CHECKOUT-PATH"}),
    ("a model revision hash, which is not a person",
     '{"model": "snapshots/0c0e3051f131929182e2c023b9537f8b1c68adfe"}',
     set()),
    ("a benchmark keyed to a corpus speaker",
     '{"speaker": "spk_021", "clips": 1065}',
     {"CONTRIBUTOR-IDS"}),
    ("a corpus clip reached through a shell variable, beside its transcript",
     "DATA=$REPO/Dataset-Cantonese-Training\n"
     "REF=$DATA/audio/8026.wav\n"
     "REFTEXT='近日天氣'",
     {"CORPUS-CLIPS", "CJK"}),
    ("a synthesised render under an audio directory, which is not corpus",
     '{"note": "$OUT/audio/t09k101_001.wav"}',
     set()),
    ("a sha256 content digest, which is not a person",
     '{"image": "bench@sha256:'
     '04446ee2144fdca35715bed3eb3771b7a1f0eda67ccff4cea639789bfca19f41"}',
     set()),
    ("a Common Voice client_id, which is pseudonymous and therefore NOT a block",
     '{"client": "' + "3f566093" + "f" * 120 + '"}',
     {"CONTRIBUTOR-PSEUDONYM"}),
    ("code-handling script, which carries no codes",
     'have_codes = sum(1 for r in rows if r.get("audio_codes"))',
     set()),
    ("a corpus clip joined with pathlib rather than written as a path",
     'VOICE = DATA / "audio" / "7668.wav"',
     {"CORPUS-CLIPS"}),
    ("a script reading the client_id column, which carries no contributor",
     'speakers = {r.get("client_id") for r in rows if r.get("client_id")}',
     set()),
    ("an audition row holding one, which is a pseudonym and for a person to review",
     '{"trial": 1, "client_id": "' + "a" * 128 + '"}',
     {"CONTRIBUTOR-PSEUDONYM"}),
    ("the same row with a real name beside it, which CC-0 does not reach",
     '{"trial": 1, "client_id": "' + "a" * 128 + '", "donor_name": "Chan Siu Ming"}',
     {"CONTRIBUTOR-PSEUDONYM", "DONOR-NAME"}),
    ("a baked speaker slot, which is still a block",
     '{"spk_id": {"spk16": 3000}}',
     {"CONTRIBUTOR-IDS"}),

    # --- NUMERIC-PAYLOAD: the key-split evasion, red then green -----------------
    ("the payload under a renamed key, which is a one-word edit CODES cannot see",
     '{"codes": [' + _PAYLOAD_300 + ']}',
     {"NUMERIC-PAYLOAD"}),
    ("the payload from Python repr rather than json.dumps -- SINGLE quotes, which "
     "is what print() on a dict writes and what CODES' double quotes miss",
     "{'audio_codes': [" + _PAYLOAD_300 + "]}",
     {"NUMERIC-PAYLOAD"}),
    ("codes in the shape dataset.py actually reads -- 16 per frame, nested, under no "
     "key at all. A flat-array regex would see twenty small arrays and never fire",
     "[" + _PAYLOAD_FRAMES + "]",
     {"NUMERIC-PAYLOAD"}),
    ("the ordinary key form still fires the ORIGINAL rule, which keeps its own job: "
     "it has no size floor and refuses three codes where this one would not",
     '{"audio_codes": [[1, 2], [3, 4]]}',
     {"AUDIO-CODES"}),
    ("both nets on one file, which is what an unrenamed full manifest row looks like",
     '{"audio_codes": [' + _PAYLOAD_300 + ']}',
     {"AUDIO-CODES", "NUMERIC-PAYLOAD"}),
    # The green half. A gate that refuses the repository's own benchmark data gets
    # switched off, which is the failure every calibration note in this file exists to
    # prevent.
    ("the largest integer literal in the whole tracked tree: a 24-pair defect-loci "
     "list, which is benchmark data and must never be refused",
     '{"marks": ' + _LOCI_48 + '}',
     set()),
    ("a 300-float latency array: past the count, and floats are not codec tokens",
     '{"latencies_s": ' + _FLOATS_300 + '}',
     set()),
    ("one integer under the threshold -- asserted so what the rule LETS THROUGH is "
     "a test result and not a guess",
     '{"x": [' + _PAYLOAD_255 + ']}',
     set()),
    ("a numeric array with a string in it, which is a record and not a payload",
     '{"rows": [1, 2, "spk", 4]}',
     set()),

    # --- CONTRIBUTOR-IDS: the arm-name carve-out, both directions ----------------
    ("a training arm's name, whose digits are the clip count its own spec records",
     '{"arms": {"spk343": "one contributor, 343 clips, 0.54 h", '
     '"spk777": "777 clips, 1.19 h, the SAME contributor"}}',
     set()),
    ("the frankenspeaker rung, same reason",
     '{"arm": "spk2457", "clips": 2457}',
     set()),
    ("a token that merely BEGINS like an arm name is still a block -- the carve-out "
     "is three whole words, not a prefix",
     '{"speaker": "spk3430"}',
     {"CONTRIBUTOR-IDS"}),
    ("an arm name beside a real speaker id: carving the arm must not excuse the row",
     '{"arm": "spk343", "speaker": "spk_021"}',
     {"CONTRIBUTOR-IDS"}),

    # --- INTERNAL-ID: every shape on its own, then what must stay green ----------
    *[(f"an internal id in a comment, shape {i} of {len(_IDS)}",
       f"# measured in {x}: 3 of 200 clips", {"INTERNAL-ID"})
      for i, x in enumerate(_IDS, 1)],
    ("the same finding in plain words, with its number and its date",
     "# measured on 2026-10-19: 3 of 200 clips skipped text",
     set()),
    ("code and prose that come near the shapes and are none of them",
     "np.exp(100) expect 1000 regexp 200 EXPERIMENTS exp-12 BM25 --bm LISTEN-ID "
     "W3C W100 2026-W00 TASK-1 BUG-FREE sha256:aW44b0exp123 #44",
     set()),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.dry_run:
        print(f"  {len(SELF_TEST)} self-test cases")
        print("  DRY RUN OK")
        return 0

    if args.self_test:
        bad = 0
        for name, raw, want in SELF_TEST:
            got = {c for _, c, _ in classify(raw)}
            ok = got == want
            bad += not ok
            print(f"  {'PASS' if ok else '*** FAIL ***'}  {name}")
            if not ok:
                print(f"        expected {sorted(want) or '(clean)'}")
                print(f"        got      {sorted(got) or '(clean)'}")
        # An entry in PUBLIC_IDS excuses itself and nothing beside it.
        both = " ".join(_IDS[:2])
        ok = internal_ids(both, frozenset(_IDS[:1])) == _IDS[1:2]
        bad += not ok
        print(f"  {'PASS' if ok else '*** FAIL ***'}  a declared public id is excused, "
              f"and the internal one beside it is not")
        # A control nobody has watched fail is not a control. These rules are
        # asserted in both directions, so deleting one -- or widening it until it
        # refuses everything -- fails here rather than on a real file.
        for code in ("NUMERIC-PAYLOAD", "CONTRIBUTOR-IDS", "INTERNAL-ID"):
            red = sum(1 for _, _, w in SELF_TEST if code in w)
            green = sum(1 for _, _, w in SELF_TEST if code not in w)
            ok = red and green
            bad += not ok
            print(f"  {'PASS' if ok else '*** FAIL ***'}  {code} is proven in both "
                  f"directions ({red} red, {green} green)")
        print("  all controls behaved" if not bad
              else f"  {bad} control(s) misbehaved -- do not trust this gate")
        return 1 if bad else 0

    if not args.path:
        print("  give --path, or --self-test")
        return 2
    if not args.path.exists():
        print(f"  no such file: {args.path}")
        return 2

    raw = io.open(args.path, encoding="utf-8", errors="replace").read()
    hits = classify(raw)
    print(f"  {args.path}  ({len(raw)/1024:.0f} KB)")
    if not hits:
        print("  PUBLISHABLE -- nothing restricted, nothing reconstructable, "
              "no local identifiers")
        return 0
    for sev, code, detail in hits:
        print(f"  {sev:<6} {code}: {detail}")
    blocking = [h for h in hits if h[0] == "BLOCK"]
    fixable = [h for h in hits if h[0] == "FIX"]
    review = [h for h in hits if h[0] == "REVIEW"]
    print()
    hard = [h for h in blocking if h[1] != "INTERNAL-ID"]
    if hard:
        print(f"  BLOCKED. {len(hard)} condition(s) that no rewrite fixes.")
    elif blocking:
        print("  BLOCKED until each internal id is replaced by what was found.")
    elif fixable:
        print(f"  NOT YET. {len(fixable)} rewritable condition(s); no blocking one. "
              f"Rewrite, re-run this, then have a human sign off.")
    else:
        print(f"  {len(review)} item(s) for human review; nothing blocking.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

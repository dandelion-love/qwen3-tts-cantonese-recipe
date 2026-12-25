# The release gate

A candidate is tested against **v0.0.1**, the first release, on the same lines, seeds and backend, and **every voice it ships** is tested on its own. The tests may veto; they never close. Release needs no veto, the owner's listen, the GGUF loading in Studio with its voices listed, and weights trained by this repository alone.

**v0.0.6** adds a Mandarin row to v0.0.5 and changes nothing else in the model, so Parts A and B were not run again: in the check of the added row, its Cantonese takes had the same samples as v0.0.5's. For Part C, one Cantonese speaker listened to its Mandarin and its English and accepted both. It was released without being loaded in Studio. It was loaded in ggtts, which lists its two voices, and in qwen3-tts.cpp, which spoke in both of them.

![Part A, Part B and Part C, and what release needs](images/gate.svg)

Part A, short lines (200 held-out lines x 2 draws per voice), implemented in `src/release_gate.py`:

| # | Test | Rule | Kind |
|---|---|---|---|
| A1 | edges: `peak_db_rel_speech`, lead and trail | Wilcoxon one-sided candidate lower, at 0.05 / 4 | PRIMARY |
| A2 | length bars | worse at p < 0.05 | VETO, **not implemented here** |
| A3 | last character (Qwen3-ASR) | exact McNemar one-sided, worse at p < 0.05 | VETO |
| A4 | CER (Qwen3-ASR) | Wilcoxon one-sided higher at p < 0.05 **and** median more than 0.03 above | VETO |
| A5 | tone (tonefit, the donor's templates) | paired bootstrap 2000, seed 20261018; 95% interval wholly below zero | VETO |
| A6 | runaways | speech over twice v0.0.1's: more than v0.0.1's count the other way + 5 | VETO |
| A7 | liveliness: loudness range p10-p90 | at least 0.5 dB narrower at p < 0.0125 | VETO |
| A8 | skipped text: runs of 4+ characters not heard | more clips than v0.0.1, exact McNemar p < 0.05 | VETO |

DAMAGE_VETO if any veto fires; OBJECTIVELY_BETTER if A1 shows the candidate quieter at an end; NOT_SHOWN otherwise.

**A3 and A4 fold script.** The reference lines are traditional Chinese. The recogniser sometimes writes the same words in simplified characters, and that is not an error. So the gate converts both the reference and the transcript to simplified (OpenCC t2s) before it scores A3 and A4. The stored, unfolded values are still in the output, with what they would have ruled. The limit: folding is many-to-one, so a swap between two traditional characters that share a simplified form reads as correct. The gate needs OpenCC (`opencc-python-reimplemented`, imported as `opencc`) and refuses to run without it.

**A7 was set aside for v0.0.5, by the owner (2026-10-22).** v0.0.6 has the same Cantonese weights. H1, the build behind v0.0.5, read a loudness range 0.83 dB narrower than v0.0.1's, which A7 vetoes. The owner reads that as likely confounded by room acoustics: v0.0.1's renders change room from chunk to chunk, H1's do not. The planted-room test checked that explanation the same day and found the opposite direction: a planted room **narrows** this measure (-5.0 dB median on 120 of H1's lines, reverb filling the gaps between syllables), so room acoustics in v0.0.1's renders would lower its range, not raise it. What makes the raw-trained voice measure livelier is not established. **The waiver is the owner's judgement, not a measured confound.** `[gate].waived` carries it: A7 is still measured, a firing is reported as `waived_vetoes` and does not decide the verdict, and the model card must state the measured flatness. Delete the entry to restore the veto.

Part B, long prose at ceiling 45 (not implemented here; the thresholds are listed below):

| # | Test | Rule | Kind |
|---|---|---|---|
| B1 | first-draw runaways (over twice the voice's median s/char) and silences (under 0.07 s/char), per chunk | more than v0.0.1's at one-sided Fisher p < 0.05 and by at least 5 points | VETO |
| B2 | chunk CER (Qwen3-ASR) | median more than 0.03 above v0.0.1's | VETO |
| B3 | internal pauses of 1 s or more | | REPORTED |
| B4 | chunks with a lost run of 4+ characters | more than v0.0.1's at one-sided Fisher p < 0.05, or any chunk losing 10+ characters that v0.0.1 does not | VETO |

Part C is the owner's ear: the page `recipe.py pages` builds, registered before it is heard.

**The checkpoint card** (`src/checkpoint_card.py`) reports, never decides: dropped characters both recognisers miss (long prose), the loud and soft ends and pitch ends, sentence-final particles' final F0, tone match per tone and the Hong Kong mergers, cepstral peak prominence, and ECAPA similarity to the donor, each against v0.0.1 with a bootstrap interval.

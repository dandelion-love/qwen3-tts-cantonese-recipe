# The release gate

A build has to get through two kinds of test here. Both can reject it, and neither says that it sounds good.

- **Every language: `recipe.py languages`.** Does the build still speak each language that its file lists? This is the test that v0.0.5 did not have.
- **Cantonese in detail: `recipe.py gate`.** Parts A, B and C below. Every line in it is Cantonese, and the recogniser is told to expect Cantonese. v0.0.5's voice `hk_voice_343` passed every test of it but A7, which was set aside, while [its Mandarin was gone](what-went-wrong.md#mandarin-was-lost). (The files also hold a second voice, `hk_voice_777`. It failed on runaways and long pauses, and it is not supported.)

## Every language

`python recipe.py languages` lets the build and the untouched base read the same sentences in the same voice. Two recognisers, Qwen3-ASR and Whisper large-v3, write down what they hear. Then each language gets one word:

| Word | When |
|---|---|
| **pass** | For both recognisers, the build's error is less than 0.05 above the base's, with the margin of error counted. 0.05 is 5 words in 100, or 5 characters in Mandarin, Cantonese, Japanese and Korean |
| **veto** | For one recogniser, the error is more than 0.05 above the base's, with the margin of error counted. Or a quarter more of its clips failed. Or half or fewer of its Mandarin clips are heard as Mandarin, and for Cantonese the same |
| **not shown** | Nobody tested the language, or a clip with a known answer came out wrong, or the clips differ too much to say. This is never a pass |

One veto rejects the build: the command writes its records and then ends with an error.

- **Which languages.** Every name that the model file lists, and the ten languages of the base. A name that nobody explained is not shown. Say what a name means in your model under `[languages.meant]` in `recipe.toml`. Here `chinese` means Cantonese.
- **Mandarin and Cantonese** are written with the same characters, so the text cannot show which one was spoken. A third recogniser, SenseVoice, says that. A file that has no name of its own for Mandarin is asked for `chinese`, as the base is. That is how a lost Mandarin shows.
- **Cantonese is compared with v0.0.1,** because the base does not speak it. Without `BASELINE_GGUF` it is not shown.
- **The sentences** are not in this repository. They come from google/fleurs, which [you download](commands.md#every-language-recipepy-languages), by the rule written in `src/language_lines.py`. Or give your own. The first look is 24 sentences, one clip each. A language that stays open gets 24 more, and a second clip of all 48.
- **Every file is tested by itself.** `convert` makes an 8-bit file and a 4-bit one, and both are rendered. The 4-bit file is compared with the 8-bit file it was made from, and with the base. It passes when it passes against the 8-bit file and shows no clear loss against the base. A 4-bit file that you name without its 8-bit file is compared with the base alone.

**Clips with a known answer come first.** Some have to pass, and some have to fail. If one comes out wrong, that language gets no verdict, and no veto either:

| Has to pass | Has to fail |
|---|---|
| Recordings of people who read the sentences: an error of 0.25 at most | The same recordings, held against the next sentence |
| The base: within 0.05 of the people | Eight of its clips with the middle fifth cut out: each recogniser has to read at least 7 of them worse |
| SenseVoice names the Chinese right in people's Mandarin and Cantonese, in the base's Mandarin and in v0.0.1's Cantonese | Those two kinds of Chinese are each other's wrong answer |

The rule tries itself too, before every use: `[languages.rule]` has to give the right word for thirteen made-up builds, or nothing runs.

**What it says about our own releases.** We gave this code the saved readings of our own tests of these files. Cantonese was not in those tests.

| File | Rejected | Not shown | Passed |
|---|---|---|---|
| v0.0.5, 8-bit | Mandarin: none of 24 clips is heard as Mandarin, and Whisper's error is 0.092 above the base's | Japanese: its loss may be under or over 0.05, and that test had no more sentences | the other eight |
| v0.0.6, 8-bit | | | all ten |
| v0.0.6, 4-bit | Japanese, Portuguese | Italian | the other seven |

**What it cannot hear.** A pass means that two programs could read the words back. It does not mean that a speaker would like them.

- An accent, a wrong tone, a click, a clipped consonant, or a voice that no longer sounds like itself. Recognisers forgive those. Only a listener who speaks the language can say.
- Numbers, names in another script and long passages. They are not in the sentences.
- A loss under 0.05. A few lost endings among many clips hardly move the average ([long sentences](what-went-wrong.md#long-sentences-lose-their-last-words)).
- Everyday Cantonese wording. SenseVoice goes by the wording as well: of 34 such clips that a listener heard as Mandarin, it was right for 18. So give it formal sentences if you use your own.

**What is not proven.** The command has not yet run from end to end on a card. Its rule and its scoring gave the words in the table above. The three recognisers read eight recordings through it, on a processor. Its other steps, the rendering among them, ran only with [stand-ins for the models](clean-room.md#what-was-checked-and-what-was-not).

## Cantonese in detail

A candidate is tested against **v0.0.1**, the first release, on the same lines, seeds and backend, and **every voice it ships** is tested on its own. The tests may veto; they never close. Release needs no veto, the owner's listen, the GGUF loading in Studio with its voices listed, and weights trained by this repository alone. v0.0.6 did not meet the last two in full (below).

**v0.0.6** adds a Mandarin row to v0.0.5 and changes nothing else in the model, so Parts A and B were not run again: in the check of the added row, its Cantonese takes had the same samples as v0.0.5's. For Part C, one Cantonese speaker listened to its Mandarin and its English and accepted both. It was released without being loaded in Studio. It was loaded in ggtts, which lists its two voices, and in qwen3-tts.cpp, which spoke in both of them. Its Mandarin row was trained with this repository's code, on clips chosen with [a second recogniser that the step does not use here](rebuild-v0.0.6.md#how-the-clips-are-chosen).

![Part A, Part B and Part C, and what release needs](images/gate.svg)

Part A, short lines (200 held-out lines x 2 draws per voice), implemented in `src/release_gate.py`:

| # | Test | Rule | Kind |
|---|---|---|---|
| A1 | edges: `peak_db_rel_speech`, lead and trail | Wilcoxon one-sided candidate lower, at 0.05 / 2 (one voice, two ends) | PRIMARY |
| A2 | length bars | worse at p < 0.05 | VETO, **not implemented here** |
| A3 | last character (Qwen3-ASR) | exact McNemar one-sided, worse at p < 0.05 | VETO |
| A4 | CER (Qwen3-ASR) | Wilcoxon one-sided higher at p < 0.05 **and** median more than 0.03 above | VETO |
| A5 | tone (tonefit, the donor's templates) | paired bootstrap 2000, seed 20261018; 95% interval wholly below zero | VETO |
| A6 | runaways | speech without its pauses of 0.25 s or more, over twice v0.0.1's: more than v0.0.1's count the other way + 5 | VETO |
| A7 | liveliness: loudness range p10-p90 | at least 0.5 dB narrower at p < 0.0125 | VETO |
| A8 | skipped text: runs of 4+ characters not heard | more clips than v0.0.1, exact McNemar p < 0.05 | VETO |
| A9 | pauses of 1 s or more inside a clip | more clips than v0.0.1, exact McNemar one-sided p < 0.05 | VETO |

DAMAGE_VETO if any veto fires; OBJECTIVELY_BETTER if A1 shows the candidate quieter at an end; NOT_SHOWN otherwise.

**A3 and A4 fold script.** The reference lines are traditional Chinese. The recogniser sometimes writes the same words in simplified characters, and that is not an error. So the gate converts both the reference and the transcript to simplified (OpenCC t2s) before it scores A3 and A4. The stored, unfolded values are still in the output, with what they would have ruled. The limit: folding is many-to-one, so a swap between two traditional characters that share a simplified form reads as correct. The gate needs OpenCC (`opencc-python-reimplemented`, imported as `opencc`) and refuses to run without it.

**A8 and B4 do not see short gaps.** They count only runs of four characters or more. In a trial we cut some speech out of each of 210 long-prose chunks. When we cut 0.25 s, about one syllable, this count found none of them. When we cut 0.60 s, about two, it found 3. So [the lost endings of long pieces](what-went-wrong.md#long-sentences-lose-their-last-words) mostly pass this test.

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

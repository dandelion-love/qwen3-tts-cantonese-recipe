# Open items

- **Gate A2 and Part B** are tables in [release-gate.md](release-gate.md), not code here. v0.0.5's Part B (long prose: defects, chunk CER, skipped text) was run with an implementation outside this repository and passed; porting it into this repository is open.
- **A4 on the folded CER**: the recogniser writes Sidon audio in simplified characters, which the CER counts as error. Folded to one script, the D1 build's CER equals v0.0.1's (D1 is the first build with Sidon-restored data, made before H1 and compared with v0.0.1). The gate reports the folded CER beside A4; whether A4 vetoes on it is the owner's decision.
- **The speaker set's selection**: v0.0.1's 343 clips came from an earlier Common Voice release whose number was not recorded, and their filters were not recorded either. `[data.speaker]` holds the selector's speaker-phase defaults and an `expect_clips` of 343; from 22.0 the same donor has 777 clips.
- **The card's instrument controls** (liveliness and tone plants, the script-switch plant, held-out donor clips) need plant collections built with experiment code outside this repository; `--self-test` here checks the card's arithmetic.
- **The evaluation material** (the held-out lines, the long prose and its `about.json`) is not in this text-free repository; candidate and baseline must be rendered from the same files.

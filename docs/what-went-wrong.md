# What went wrong

v0.0.5 could no longer speak Mandarin, although the model we started from can. That was our mistake: we trained on Cantonese alone, tested only Cantonese before the release, and noticed almost two months later. If you build a voice, first let your model and the untouched base read the same sentences in every language you want to keep, and compare them.

The most costly mistake comes first. "The base" is Qwen's public model, before our training. A speech recogniser is a program that writes down what it hears. It finds wrong and missing words, and cannot say how a voice sounds.

## Mandarin was lost

- **What happened.** You ask the model for a language by name, and the base speaks Mandarin for `chinese`. We trained on Cantonese clips only, and gave no language name with them, so nothing in training kept Mandarin in place. That is the likely cause. We have not tested it by training another way. v0.0.5 read Mandarin sentences in Cantonese, and our pages did not say so. In the other nine languages v0.0.6's 8-bit file, the larger of its two files, passed a later check by recognisers. It reads them with v0.0.5's weights. Its Japanese is a little worse than the base's.
- **How we found out.** On 2026-12-22 we tested ten other languages. SenseVoice, a recogniser that also names the language, heard Cantonese in all 48 of v0.0.5's Mandarin clips, and Mandarin in all of the base's.
- **Why we missed it.** Every test in [the release gate](release-gate.md#cantonese-in-detail) asked for Cantonese only.
- **What fixed it.** v0.0.6 adds Mandarin under its own name, `cmn`, and changes nothing else. `chinese` is still Cantonese. One Cantonese speaker listened to short sentences and accepted the Mandarin. No native Mandarin speaker has judged it.
- **In your build:** run [`recipe.py languages`](release-gate.md#every-language) before you publish. It lets your build and the base read the same sentences in the same voice, in every language that your file lists, and gives each language one word: pass, veto or not shown. Its rule rejects v0.0.5 for its Mandarin.

  ```bash
  export FLEURS_ROOT=~/datasets/fleurs                        # sentences that people read aloud, which you download
  python recipe.py languages --profile 1_7b
  ```

  [Commands](commands.md#every-language-recipepy-languages) says what to download. A pass means that programs could read the words back. So also listen to each language that you promise, or ask somebody who speaks it.

  The default profile, `1_7b`, also trains on Cantonese alone. So `run` now [adds a Mandarin row](other-languages.md#what-run-does) to the model it has trained, and ends with this test. A lost language ends it with an error. The stages after the training ran on a graphics card once, and that test [rejected a 4-bit file](other-languages.md#if-the-run-rejects-a-file-at-its-end).

## Our first checks for Mandarin were wrong

- **What happened.** We first compared what two recognisers wrote. By one recogniser v0.0.5 had about 4 more wrong characters in 100 than the base, and by the other about 10. Our limit was 5 for each of them, so Mandarin failed. But 10 in 100 looks like a small loss, and it was a whole language. Mandarin and Cantonese are written with the same characters, so the text does not show which one was spoken. Two extra checks were there to show it, and both were wrong. In one, Whisper named the language right for only 1 of 24 recordings of people speaking Cantonese.
- **How we found out.** The same test held recordings of people, and we knew their language. Whisper called nearly all of them Mandarin, the Cantonese ones too. We then tried SenseVoice. It was right for all 72 recordings of people speaking either language.
- **Why we missed it.** Before the test, we had not tried either check on clips whose answer we knew. That takes about a minute.
- **What fixed it.** We use SenseVoice, on formal sentences only. Everyday Cantonese wording misleads it: of 34 such clips that a listener heard as Mandarin, it was right for 18.
- **In your build:** try every new check on clips whose answer you know: some that must pass and some that must fail. `recipe.py languages` does this in every run, before it judges anything, and gives no verdict where one of them comes out wrong. One of them is v0.0.1's Cantonese, so set `BASELINE_GGUF` too. `python src/test_language_check.py` shows it on made-up models.

## Long sentences lose their last words

- **What happened.** We advised pieces of up to 45 characters, and some long pieces stop early. In ten other languages, both recognisers missed the end of 13 of 528 clips from v0.0.6's 8-bit file, and of none from the base. In Cantonese the model read three stories aloud, cut into pieces, and it read the long pieces many times. A clip is one reading of one piece. Both recognisers missed the end of 7 of v0.0.5's 530 clips of pieces over 35 characters, and of none of its 219 clips of shorter pieces. One piece alone failed 4 times, and the long pieces were read more often than the short ones, so this is not how often you would meet it.
- **How we found out.** We read the results clip by clip, after every language had passed.
- **Why we missed it.** One lost ending hardly moves an average, and the gate counts skipped text only from four characters up.
- **What fixed it.** Nothing yet. We do not yet know why the model sometimes stops before the end of a long passage; in our tests it happened more often after training on some recordings than on others, and short training clips alone do not explain it.
- **In your build:** keep a piece under about 10 seconds, or 35 Cantonese characters with punctuation. Set `chunk_hi = 35` under `[eval]` in `recipe.toml`, or give `src/render_story.py` `--hi 35`. This lowers the risk only. Run `recipe.py endings` too. It counts lost endings by themselves, and [rejects a file that loses more of them](release-gate.md#lost-endings) than the one it is compared with. It reads Cantonese only, so listen to the ends of your longest pieces in other languages.

## The 4-bit file came out too early

- **What happened.** The 4-bit file is a smaller, faster copy of the 8-bit one. We added it to v0.0.5 on 2026-12-03 and wrote that it dropped no text. In the 530 clips of long pieces above it lost 27 endings, where the 8-bit file lost 7. Nobody has listened to those 4-bit clips. v0.0.6's 4-bit file did not pass in Japanese and Portuguese, and Italian stayed unclear.
- **How we found out.** We tested both files on long pieces and in ten languages.
- **Why we missed it.** One listener had compared 12 pairs of short lines, and we skipped the release gate.
- **What fixed it.** Nothing in the file. The model pages now tell you to use the 8-bit file for those three languages, and to keep Cantonese pieces to about 35 characters with the 4-bit file.
- **In your build:** `convert` makes a 4-bit file unless you set `q4_0 = false` under `[convert]`. If you keep it, test it like another model. Every test here does that now, and `recipe.py ready` refuses a 4-bit file that has only the 8-bit file's results. On the clips above, `recipe.py endings` rejects v0.0.5's 4-bit file.

## Our first Mandarin lost first characters

- **What happened.** Our first training for `cmn` spoke Mandarin, but in 24 of 119 clips both recognisers missed the first character. The likely cause: we had cut the quiet start off 590 of the 640 training clips. No speech was cut. We never released it.
- **How we found out.** We looked at where in the sentence the errors were.
- **Why we missed it.** Our rule looked at the average error and at the language of the whole clip. One wrong first character hardly moves either.
- **What fixed it.** The same clips, left whole: 0 of 120. How the cut does its harm is not known.
- **In your build:** give `trainer/train_language_rows.py` the options `--opening_frames 2 --max_opening_loss 3`, and your held-out clips with `--dev_jsonl`. It then refuses to start when the clips are cut like these. `run` uses both options. It also counts lost first characters when it [chooses the step](other-languages.md#how-the-step-is-chosen), and refuses a step that lost one. That rule refuses all three steps of the training described here. For a row that you train by hand, the options are the guard: `recipe.py languages` does not count lost first characters, and `recipe.py ready` does not ask for such a count.

## You cannot rebuild our exact Mandarin

- **What happened.** We trained it inside our own copy of v0.0.5. A copy made from the public files differs in its last digits, so training on it gives another result than ours.
- **How we found out.** We ran the whole recipe from public files before the release.
- **Why we missed it.** From our own copy, every file repeats exactly.
- **What fixed it.** Nothing yet: that copy is not published. [Two rebuilt files](rebuild-v0.0.6.md#does-the-rebuilt-mandarin-work) passed the recognisers' check, and nobody has listened to them.
- **In your build:** keep and publish the exact merged model you train from. `bake` writes its sha256 to `$RECIPE_WORK/records/bake.json`.

## A listening page failed its own check

- **What happened.** On a few cards of a blind page, both sides were the same clip. A difference was reported on more of them than our rule allows. So we did not use the page's counts, and v0.0.6 has not passed a blind test.
- **How we found out.** Those cards were there for this.
- **Why we missed it.** The likely cause is the page: when you answer one card, the next card starts to play at once, so you can miss its beginning.
- **What fixed it.** Pages from `recipe.py pages` now stay silent until you press the space bar or the letter of a side. Nobody has listened to such a page yet, so we do not know whether that was the cause.
- **In your build:** keep `same_clip = 4` under `[pages]` in `recipe.toml`. Four cards then play one clip on every side. `recipe.py listened` says how many of them the listener called different, and with more than one the listening does not count.

## An averaged voice was flatter

- **What happened.** After v0.0.1 we stored the voice as the average of many clips. In those builds, which we did not release, the range between loud and soft speech was about 2 dB smaller.
- **How we found out.** We swapped only the stored voice between two models, and the change went with it. The average alone made v0.0.1's own range 2.6 dB smaller.
- **Why we missed it.** We had no gate yet. Its test A7 now measures this.
- **What fixed it.** Storing the voice from one clip again brought the whole range back in the two builds where we tried it, and the released voice uses that clip. But v0.0.5 was trained later, and it and v0.0.6 still have a range 1.4 dB narrower than v0.0.1's. Test A7 refuses that, and we [set the test aside](release-gate.md) for the release. We do not know the cause. Our GGUF page for v0.0.5 gave the 1.4 dB and still said that it passed every release test, and that was wrong. One clip is no rule either: for our second voice, three single clips did no better than the average.
- **In your build:** give each voice one clip in `[bake].voice_audio`, then try a list, and compare by ear. After each `bake`, give the `run` command again: the Mandarin row is made again for the new voice, and only then is the model converted. On the 1.7B base, also leave `VOICE_SOURCE` unset, or the recipe copies our voice over yours.

## What we tried that did not work

- **Using a language v0.0.5 already had.** We asked for Mandarin through 34 other rows of its table. SenseVoice heard Mandarin in 16 of 204 clips, and the best row had too many wrong characters.
- **Training longer on the cut clips.** The training loss kept falling, but 4, 4 and 7 of 24 clips missed their first character after 100, 200 and 300 steps.
- **A second voice.** The files also list `hk_voice_777`. It failed our Cantonese tests on runaways and long pauses. Use `hk_voice_343`.

# What went wrong

v0.0.5 could no longer speak Mandarin, although the model we started from can. That was our mistake: we trained on Cantonese alone, tested only Cantonese before the release, and noticed almost two months later. If you build a voice, first let your model and the untouched base read the same sentences in every language you want to keep, and compare them.

The most costly mistake comes first. "The base" is Qwen's public model, before our training. A speech recogniser is a program that writes down what it hears. It finds wrong and missing words, and cannot say how a voice sounds.

## Mandarin was lost

- **What happened.** You ask the model for a language by name, and the base speaks Mandarin for `chinese`. We trained on Cantonese clips with no language name, so nothing in training kept Mandarin in place. v0.0.5 then read Mandarin sentences in Cantonese, and our pages did not say so. The other nine languages passed a later check.
- **How we found out.** On 2026-12-22 we tested ten other languages. SenseVoice, a recogniser that also names the language, heard Cantonese in all 48 of v0.0.5's Mandarin clips, and Mandarin in all of the base's.
- **Why we missed it.** [The release gate](release-gate.md) asks for Cantonese only.
- **What fixed it.** v0.0.6 adds Mandarin under its own name, `cmn`, and changes nothing else. `chinese` is still Cantonese. One Cantonese speaker listened to short sentences and accepted the Mandarin. No native Mandarin speaker has judged it.
- **In your build:** make [the base with our voice](rebuild-v0.0.5.md#the-released-voice-on-the-untouched-base). Let both models read about 24 Mandarin sentences, and listen. Each line of `mandarin.jsonl` is like `{"digest": "m01", "text": "今天天气很好。"}`, with its own `digest`.

  ```bash
  mkdir -p ~/.qwen-tts-gguf/recipe-h1-q4_0                    # the 4-bit file moves out: one model in each folder
  mv ~/.qwen-tts-gguf/recipe-h1/*-q4_0.gguf ~/.qwen-tts-gguf/recipe-h1-q4_0/
  for m in recipe-h1 base-hk-voice; do
    python src/render_short.py --arm $m --gguf ~/.qwen-tts-gguf/$m --speaker hk_voice_343 \
        --lines mandarin.jsonl --out heard --draws 1
  done
  ```

  No command here names the language for you; `part_sensevoice` in `src/row_clips.py` shows how we ask SenseVoice. The default profile, `1_7b`, also trains on Cantonese alone, so it most likely loses Mandarin too. We have not tested that. You can [give the language back](other-languages.md#giving-a-finished-model-one-language-back).

## Our first checks for Mandarin were wrong

- **What happened.** We first compared what two recognisers wrote. v0.0.5 had only about 4 and 10 more wrong characters in 100 than the base, because Mandarin and Cantonese are written with the same characters. Our two extra checks were wrong as well. In one, Whisper named the language right for only 1 of 24 recordings of people speaking Cantonese.
- **How we found out.** SenseVoice disagreed, and it was right for all 72 recordings of people speaking either language.
- **Why we missed it.** We had not tried the checks on clips whose answer we knew.
- **What fixed it.** We use SenseVoice, on formal sentences only. With everyday Cantonese wording it was right for 18 of 34 clips.
- **In your build:** give every new test something that must fail. `python src/release_gate.py --self-test` shows how the gate does it.

## Long sentences lose their last words

- **What happened.** We advised pieces of up to 45 characters, and some long pieces stop early. In ten other languages, both recognisers missed the end of 13 of 528 clips from v0.0.6's 8-bit file, and of none from the base. In Cantonese stories, v0.0.5 lost the end of 7 of 530 pieces over 35 characters, and of none of 219 shorter ones.
- **How we found out.** We read the results clip by clip, after every language had passed.
- **Why we missed it.** One lost ending hardly moves an average, and the gate counts skipped text only from four characters up.
- **What fixed it.** Nothing yet. The likely cause is short training clips: half are under 4.1 seconds, and 48 of about 62,600 are over 12. We have not tested that.
- **In your build:** keep a piece under about 10 seconds, or 35 Cantonese characters with punctuation. Set `chunk_hi = 35` under `[eval]` in `recipe.toml`, or give `src/render_story.py` `--hi 35`. This lowers the risk only. `recipe.py card` counts all dropped characters together, and nothing here counts lost endings by themselves, so listen to the ends of your longest pieces.

## The 4-bit file came out too early

- **What happened.** The 4-bit file is a smaller, faster copy of the 8-bit one. We added it to v0.0.5 on 2026-12-03 and wrote that it dropped no text. On the 530 long pieces above it lost 27 endings, where the 8-bit file lost 7. v0.0.6's 4-bit file did not pass in Japanese and Portuguese, and Italian stayed unclear.
- **How we found out.** We tested both files on long pieces and in ten languages.
- **Why we missed it.** One listener had compared 12 pairs of short lines, and we skipped the release gate.
- **What fixed it.** Nothing in the file. The model pages now send those three languages to the 8-bit file.
- **In your build:** `convert` makes a 4-bit file unless you set `q4_0 = false` under `[convert]`. If you keep it, test it like another model, from its own folder.

## Our first Mandarin lost first characters

- **What happened.** Our first training for `cmn` spoke Mandarin, but in 24 of 119 clips both recognisers missed the first character. We never released it.
- **How we found out.** We looked at where in the sentence the errors were.
- **Why we missed it.** We had cut the quiet start off 590 of the 640 training clips. No speech was cut, and the average error stayed small.
- **What fixed it.** The same clips, left whole: 0 of 120. How the cut does its harm is not known.
- **In your build:** give `trainer/train_language_rows.py` the options `--opening_frames 2 --max_opening_loss 3`. It then refuses such clips.

## You cannot rebuild our exact Mandarin

- **What happened.** We trained it inside our own copy of v0.0.5. A copy made from the public files differs in its last digits, and training then ends somewhere else.
- **How we found out.** We ran the whole recipe from public files before the release.
- **Why we missed it.** From our own copy, every file repeats exactly.
- **What fixed it.** Nothing yet: that copy is not published. [Two rebuilt files](rebuild-v0.0.6.md#does-the-rebuilt-mandarin-work) passed the recognisers' check, and nobody has listened to them.
- **In your build:** keep and publish the exact merged model you train from. `bake` writes its sha256 to `$RECIPE_WORK/records/bake.json`.

## A listening page failed its own check

- **What happened.** On four cards of a blind page, both sides were the same clip. The listener reported a difference on three, and our rule allowed one. So we did not use the page's counts, and v0.0.6 has not passed a blind test.
- **How we found out.** Those cards were there for this.
- **Why we missed it.** The likely cause: a card starts to play at the tap that answers the one before.
- **What fixed it.** Nothing here yet. Pages from `recipe.py pages` still do that.
- **In your build:** press the space bar to hear a card again before you answer. No command here adds cards with one clip on both sides.

## An averaged voice was flatter

- **What happened.** After v0.0.1 we stored the voice as the average of many clips. The range between loud and soft speech became 2.6 dB smaller.
- **How we found out.** We swapped only the stored voice between two models, and the change went with it.
- **Why we missed it.** We had no gate yet. Its test A7 now measures this.
- **What fixed it.** The released voice comes from one chosen clip. That is no rule: for our second voice, three single clips did no better than the average.
- **In your build:** give each voice one clip in `[bake].voice_audio`, then try a list, and compare by ear. On the 1.7B base, also leave `VOICE_SOURCE` unset, or the recipe copies our voice over yours.

## What we tried that did not work

- **Using a language v0.0.5 already had.** We asked for Mandarin through 34 other rows of its table. 16 of 204 clips came out in Mandarin, and the best row had too many wrong characters.
- **Training longer on the cut clips.** The training loss kept falling, but 4, 4 and 7 of 24 clips missed their first character after 100, 200 and 300 steps.

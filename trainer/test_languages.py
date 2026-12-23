# SPDX-License-Identifier: Apache-2.0
"""Training each language under its own id: the prompt, the rows, the replay, the loss per language, and a resume.

    python trainer/test_languages.py

CPU only, and nothing to download: the model is a tiny random Qwen3-TTS built here, with the real codec table layout
(3,072 rows, the real special ids and language ids) and a 262-token text vocabulary. Needs the trainer's own imports
(torch, qwen_tts, peft, accelerate, mlflow, soundfile). The GGUF round trip also needs the runtime's converter,
scripts/convert_tts_to_gguf.py under $QWEN_TTS_CPP (default ~/.qwen-tts-cpp), and skips without it.

WHAT IS REAL. The end-to-end tests drive the trainer's own train(): its parser, model load, adapters, loop, resume
and both exports. The prompt it trains on is captured at the talker's input and compared, position by position, with
the one qwen_tts's own generate_voice_clone sends to its talker for the same text, voice and language. Only the
speech tokenizer is a stub (it plays no part in training).

EVERY CHECK IS SHOWN BOTH WAYS: the real code passes, and a plant (a wrong id, a second copy, a skipped restore) must
fail; and a feature that is off, or on and empty, must read as no change.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["QWEN_ALLOW_CPU_TRAIN"] = "1"
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
import languages as lg  # noqa: E402
import resume_position as rp  # noqa: E402
import score_checkpoints as sc  # noqa: E402
import sft_12hz_lora_mlflow as T  # noqa: E402
import voice_bank as vb  # noqa: E402
from dataset import TTSDataset  # noqa: E402
from qwen_tts.core.models import modeling_qwen3_tts as M  # noqa: E402
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig  # noqa: E402
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402

torch.set_num_threads(2)
try:
    import bitsandbytes  # noqa: F401
    HAVE_BNB = True
except ImportError:
    HAVE_BNB = False
CONVERTER = Path(os.environ.get("QWEN_TTS_CPP", Path.home() / ".qwen-tts-cpp")) / "src/scripts/convert_tts_to_gguf.py"
if not CONVERTER.is_file():
    CONVERTER = Path(os.environ.get("QWEN_TTS_CPP", "")) / "scripts/convert_tts_to_gguf.py"
BASE_LANGUAGES = {"chinese": 2055, "english": 2050, "german": 2053, "italian": 2070, "portuguese": 2071,
                  "spanish": 2054, "japanese": 2058, "korean": 2064, "french": 2061, "russian": 2069}
PLAN = {"names": {"cantonese": 2055, "yue": 2055, "cmn": 2087, "mandarin": 2087},
        "copy": {"cmn": "chinese"}, "train": ["chinese"]}
D = 32
TABLE = "talker.model.codec_embedding.weight"


# --------------------------------------------------------------------------------------------- the v0.0.5 collate
class V005:
    """collate_fn as it stood at the v0.0.5 release, verbatim, as the reference for rows with no language."""

    def __init__(self, config, lag_num=-1):
        self.config, self.lag_num = config, lag_num

    def collate_fn(self, batch):
        assert self.lag_num == -1

        item_length = [b['text_ids'].shape[1] + b['audio_codes'].shape[0] for b in batch]
        max_length = max(item_length) + 8
        b,t = len(batch),max_length

        input_ids   = torch.zeros((b,t,2),dtype=torch.long)
        codec_ids   = torch.zeros((b,t,16),dtype=torch.long)
        text_embedding_mask     = torch.zeros((b,t),dtype=torch.bool)
        codec_embedding_mask    = torch.zeros((b,t),dtype=torch.bool)
        codec_mask      = torch.zeros((b,t),dtype=torch.bool)
        attention_mask  = torch.zeros((b,t),dtype=torch.long)
        codec_0_labels  = torch.full((b, t), -100, dtype=torch.long)

        for i,data in enumerate(batch):
            text_ids        = data['text_ids']
            audio_codec_0   = data['audio_codes'][:,0]
            audio_codecs    = data['audio_codes']

            text_ids_len = text_ids.shape[1]
            codec_ids_len = audio_codec_0.shape[0]
            
            # text channel
            input_ids[i,  :3, 0] = text_ids[0,:3]
            input_ids[i, 3:7, 0] = self.config.tts_pad_token_id
            input_ids[i,   7, 0] = self.config.tts_bos_token_id
            input_ids[i, 8:8+text_ids_len-3, 0] = text_ids[0,3:]
            input_ids[i,   8+text_ids_len-3, 0] = self.config.tts_eos_token_id
            input_ids[i, 8+text_ids_len-2:8+text_ids_len+codec_ids_len , 0] = self.config.tts_pad_token_id
            text_embedding_mask[i,  :8+text_ids_len+codec_ids_len] = True

            # codec channel
            # input_ids[i,   :3, 1] = 0
            input_ids[i,    3:8 ,1] = torch.tensor(
                                        [
                                            self.config.talker_config.codec_nothink_id,
                                            self.config.talker_config.codec_think_bos_id,
                                            self.config.talker_config.codec_think_eos_id,
                                            0,     # for speaker embedding
                                            self.config.talker_config.codec_pad_id       
                                        ]
                                    )
            input_ids[i,    8:8+text_ids_len-3  ,1] = self.config.talker_config.codec_pad_id
            input_ids[i,    8+text_ids_len-3    ,1] = self.config.talker_config.codec_pad_id
            input_ids[i,    8+text_ids_len-2    ,1] = self.config.talker_config.codec_bos_id
            input_ids[i,    8+text_ids_len-1:8+text_ids_len-1+codec_ids_len,    1] = audio_codec_0
            input_ids[i,    8+text_ids_len-1+codec_ids_len,    1] = self.config.talker_config.codec_eos_token_id

            codec_0_labels[i,    8+text_ids_len-1:8+text_ids_len-1+codec_ids_len] = audio_codec_0
            codec_0_labels[i,    8+text_ids_len-1+codec_ids_len] = self.config.talker_config.codec_eos_token_id

            codec_ids[i, 8+text_ids_len-1:8+text_ids_len-1+codec_ids_len,:] = audio_codecs

            codec_embedding_mask[i, 3:8+text_ids_len+codec_ids_len] = True
            codec_embedding_mask[i, 6] = False       # for speaker embedding

            codec_mask[i,   8+text_ids_len-1:8+text_ids_len-1+codec_ids_len] = True
            attention_mask[i, :8+text_ids_len+codec_ids_len] = True
        
        # Collect reference mel spectrograms and pad them to a common length
        # Each ref_mel may be shaped (1, T, mel_dim) or (T, mel_dim)
        ref_mels_list = []
        for r in (data['ref_mel'] for data in batch):
            if r.dim() == 3 and r.size(0) == 1:
                r2 = r.squeeze(0)
            elif r.dim() == 2:
                r2 = r
            else:
                raise RuntimeError(f"Unexpected ref_mel shape: {r.shape}")
            ref_mels_list.append(r2)

        lengths = [r.size(0) for r in ref_mels_list]
        max_len = max(lengths)
        mel_dim = ref_mels_list[0].size(1)

        # Stack into (batch, max_len, mel_dim) with zero-padding
        ref_mels = torch.zeros((b, max_len, mel_dim), dtype=ref_mels_list[0].dtype)
        for i, r in enumerate(ref_mels_list):
            L = r.size(0)
            ref_mels[i, :L, :] = r

        return {
            'input_ids':input_ids,
            'ref_mels':ref_mels,
            'attention_mask':attention_mask,
            'text_embedding_mask':text_embedding_mask.unsqueeze(-1),
            'codec_embedding_mask':codec_embedding_mask.unsqueeze(-1),
            'codec_0_labels':codec_0_labels,
            'codec_ids': codec_ids,
            'codec_mask':codec_mask
        }


# ------------------------------------------------------------------------------------------------- the tiny model
def tiny_config() -> dict:
    layer = {"hidden_size": D, "intermediate_size": 2 * D, "num_attention_heads": 2, "num_key_value_heads": 1,
             "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 1000000, "hidden_act": "silu",
             "attention_bias": False, "attention_dropout": 0, "max_position_embeddings": 4096}
    return {"architectures": ["Qwen3TTSForConditionalGeneration"], "model_type": "qwen3_tts",
            "assistant_token_id": 261, "im_start_token_id": 256, "im_end_token_id": 257, "tts_pad_token_id": 258,
            "tts_bos_token_id": 259, "tts_eos_token_id": 260, "tokenizer_type": "qwen3_tts_tokenizer_12hz",
            "tts_model_size": "1b7", "tts_model_type": "base",
            "speaker_encoder_config": {"enc_dim": D, "sample_rate": 24000, "enc_channels": [16, 16, 16, 16, 48],
                                       "enc_attention_channels": 8, "enc_se_channels": 8, "enc_res2net_scale": 2},
            "talker_config": {**layer, "model_type": "qwen3_tts_talker", "num_hidden_layers": 2, "vocab_size": 3072,
                              "text_vocab_size": 262, "text_hidden_size": 16, "num_code_groups": 16,
                              "position_id_per_seconds": 13,
                              "rope_scaling": {"interleaved": True, "mrope_section": [4, 2, 2],
                                               "rope_type": "default", "type": "default"},
                              "codec_pad_id": 2148, "codec_bos_id": 2149, "codec_eos_token_id": 2150,
                              "codec_think_id": 2154, "codec_nothink_id": 2155, "codec_think_bos_id": 2156,
                              "codec_think_eos_id": 2157, "codec_language_id": dict(BASE_LANGUAGES),
                              "spk_id": {}, "spk_is_dialect": {},
                              "code_predictor_config": {**layer, "model_type": "qwen3_tts_talker_code_predictor",
                                                        "num_hidden_layers": 1, "vocab_size": 2048,
                                                        "num_code_groups": 16}}}


def tiny_checkpoint(path: Path) -> Path:
    """A base checkpoint on disk, bf16 like the public one, with the unnamed language rows near zero as they are
    there."""
    path.mkdir(parents=True)
    cfg = tiny_config()
    torch.manual_seed(7)
    model = M.Qwen3TTSForConditionalGeneration(Qwen3TTSConfig(**copy.deepcopy(cfg))).to(torch.bfloat16)
    with torch.no_grad():
        w = model.talker.model.codec_embedding.weight
        w[2048:2148] = torch.randn(100, D).to(w.dtype) * 0.02 / D ** 0.5
        for r in BASE_LANGUAGES.values():
            w[r] = torch.randn(D).to(w.dtype) / D ** 0.5
    save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, path / "model.safetensors",
              metadata={"format": "pt"})
    (path / "config.json").write_text(json.dumps(cfg, indent=1))
    (path / "generation_config.json").write_text("{}")
    (path / "preprocessor_config.json").write_text(json.dumps({"processor_class": "Qwen3TTSProcessor"}))
    (path / "speech_tokenizer").mkdir()
    (path / "speech_tokenizer" / "config.json").write_text("{}")
    from transformers.models.qwen2.tokenization_qwen2 import bytes_to_unicode
    vocab = {c: i for i, c in enumerate(bytes_to_unicode().values())}
    added = ["<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "assistant"]
    (path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen2Tokenizer", "processor_class": "Qwen3TTSProcessor", "model_max_length": 4096,
        "unk_token": None, "bos_token": None, "eos_token": "<|im_end|>", "pad_token": "<tts_pad>",
        "added_tokens_decoder": {str(256 + i): {"content": t, "lstrip": False, "rstrip": False, "normalized": False,
                                                "single_word": False, "special": t != "assistant"}
                                 for i, t in enumerate(added)}}))
    return path


class StubTokenizer:
    """In place of the speech tokenizer, a 682 MB model that training never calls."""

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def encode(self, wavs, sr=None):
        return mock.Mock(audio_codes=[None] * len(wavs))


def make_rows(folder: Path, languages, first=0, speaker="v1") -> list:
    """One training row per entry of `languages` (None: no `language` field), each with its own text and voice clip."""
    rows = []
    for j, lang in enumerate(languages):
        i = first + j
        rng = np.random.default_rng(1000 + i)
        wav = folder / f"clip{i}.wav"
        sf.write(wav, (0.1 * rng.standard_normal(9600 + 480 * (i % 5))).astype(np.float32), 24000)
        row = {"audio": str(wav), "text": f"text {i} " + "x" * (i % 4), "ref_audio": str(wav), "speaker_id": speaker,
               "audio_codes": rng.integers(0, 2048, size=(4 + i % 6, 16)).tolist()}
        rows.append(row if lang is None else {**row, "language": lang})
    return rows


def write_jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class Killed(Exception):
    pass


_MLFLOW = tempfile.TemporaryDirectory()             # one store for the whole file: creating one takes seconds
MLFLOW_URI = f"sqlite:///{_MLFLOW.name}/mlflow.db"


def trainer(out: Path, init: Path, train: Path, *extra, plan=None, kill_at=None, trainer_module=T) -> tuple[str, list]:
    """Run the trainer's own train(). Returns what it printed and the embeddings each micro-batch gave the talker."""
    out.mkdir(parents=True, exist_ok=True)
    argv = ["train", "--init_model_path", init, "--output_model_path", out, "--train_jsonl", train, "--batch_size", 1,
            "--gradient_accumulation_steps", 2, "--lr", "1e-3", "--num_epochs", 1, "--lora_rank", 4,
            "--sub_talker_weight", 0, "--checkpoint_every_epochs", 0, "--seed", 3, "--keep_speaker_encoder",
            "--mlflow_tracking_uri", MLFLOW_URI]
    argv += ["--language_loss_every", 2] if plan is not None else []
    if plan is not None:
        (out / "plan.json").write_text(json.dumps(plan))
        argv += ["--language_plan", out / "plan.json"]
    argv = [str(a) for a in argv + list(extra)]
    argv = [a for a in argv if a != "--bake"] if "--bake" not in argv else \
        [a for a in argv if a not in ("--bake", "--keep_speaker_encoder")]
    seen, load, write = [], Qwen3TTSModel.from_pretrained, trainer_module.write_resume_checkpoint

    def loading(*a, **k):
        q = load(*a, **k)
        q.model.talker.register_forward_pre_hook(
            lambda m, args, kw: seen.append(kw["inputs_embeds"].detach().clone()), with_kwargs=True)
        return q

    def writing(*a, **k):
        done = write(*a, **k)
        if kill_at is not None and a[2] == kill_at:
            raise Killed
        return done

    write.__defaults__[0][0] = None         # the module keeps the last checkpoint's path; a new process starts empty
    text = io.StringIO()
    with mock.patch.object(sys, "argv", argv), mock.patch.object(M, "Qwen3TTSTokenizer", StubTokenizer), \
            mock.patch.object(Qwen3TTSModel, "from_pretrained", loading), \
            mock.patch.object(trainer_module, "write_resume_checkpoint", writing), contextlib.redirect_stdout(text):
        try:
            trainer_module.train()
        except Killed:
            pass
    return text.getvalue(), seen


def weights(out: Path) -> dict:
    return load_file(out / "final_merged" / "model.safetensors")


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def renderer_prompt(checkpoint: Path, row: dict, language) -> torch.Tensor:
    """The embeddings qwen_tts sends its talker to render `row`'s text in `row`'s voice and `language`."""
    with mock.patch.object(M, "Qwen3TTSTokenizer", StubTokenizer):
        q = Qwen3TTSModel.from_pretrained(str(checkpoint), dtype=torch.bfloat16)
    got = []

    def capture(*a, **k):
        got.append(k["inputs_embeds"])
        raise Killed

    q.model.talker.generate = capture
    try:
        q.generate_voice_clone(text=row["text"], language=language, ref_audio=row["ref_audio"],
                               x_vector_only_mode=True, non_streaming_mode=True)
    except Killed:
        pass
    return got[0][0]


def differs_at(trained: torch.Tensor, rendered: torch.Tensor) -> list:
    """Positions where the trained prompt is not the rendered one. The training sequence goes on into the audio."""
    if trained.size(1) < rendered.size(0):
        return ["shorter"]
    return (trained[0, : rendered.size(0)] != rendered).any(dim=1).nonzero().flatten().tolist()


class Work(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.base = tiny_checkpoint(cls.dir / "base")
        cls.config = Qwen3TTSConfig(**json.loads((cls.base / "config.json").read_text()))
        with mock.patch.object(M, "Qwen3TTSTokenizer", StubTokenizer):
            cls.processor = Qwen3TTSModel.from_pretrained(str(cls.base), dtype=torch.bfloat16).processor

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def langs(self, plan=PLAN, base=None) -> lg.Languages:
        return lg.Languages(plan, json.loads(((base or self.base) / "config.json").read_text()))

    def planned(self) -> Path:
        """The starting checkpoint with the plan's rows and names written, untrained."""
        out = self.dir / "planned"
        if not out.exists():
            langs = self.langs()
            sd = load_file(self.base / "model.safetensors")
            langs.write_copies(sd[TABLE])
            subprocess.run(["cp", "-r", str(self.base), str(out)], check=True)
            save_file(sd, out / "model.safetensors", metadata={"format": "pt"})
            cfg = json.loads((self.base / "config.json").read_text())
            (out / "config.json").write_text(json.dumps(langs.write_config(cfg)))
        return out


# ------------------------------------------------------------------------------------------------------ the prompt
class Prompt(Work):
    def test_no_language_is_the_v005_batch(self):
        """Rows with no language, one at a time and batched with padding: every tensor equals the v0.0.5 collate's,
        with the feature off and with it on."""
        rows = make_rows(self.dir, [None] * 7)
        old = V005(self.config)
        for languages in (None, self.langs()):
            ds = TTSDataset(rows, self.processor, self.config, languages=languages)
            items = [ds[i] for i in range(len(ds))]
            for batch in ([items[0]], [items[3]], items):
                want, got = old.collate_fn(batch), ds.collate_fn(batch)
                extra = set() if languages is None else {"speaker_pos", "language"}
                self.assertEqual(set(got) - set(want), extra)
                for k, v in want.items():
                    self.assertEqual((v.dtype, v.shape), (got[k].dtype, got[k].shape), k)
                    self.assertTrue(torch.equal(v, got[k]), k)
                if languages is not None:
                    self.assertEqual(got["speaker_pos"].tolist(), [6] * len(batch))
        # The comparison sees a difference: one batch with a language is not the v0.0.5 batch.
        tagged = TTSDataset([{**rows[0], "language": "chinese"}], self.processor, self.config, languages=self.langs())
        self.assertFalse(torch.equal(tagged.collate_fn([tagged[0]])["input_ids"][:, :9],
                                     old.collate_fn([items[0]])["input_ids"][:, :9]))
        # With the feature off, a `language` field changes nothing.
        ignored = TTSDataset([{**rows[0], "language": "chinese"}], self.processor, self.config)
        for k, v in old.collate_fn([items[0]]).items():
            self.assertTrue(torch.equal(v, ignored.collate_fn([ignored[0]])[k]), k)

    def test_the_trainer_trains_on_the_renderers_prompt(self):
        """Every language the base ships, the plan's four names, and no language, through the real train() and the
        real generate_voice_clone. One optimizer step ends the run, so every row trains on the starting weights. They
        are a second phase's: after the copy the two Chinese rows hold one vector, and a prompt could not tell them
        apart."""
        start = self.planned()
        sd = load_file(start / "model.safetensors")
        sd[TABLE][2055] = sd[TABLE][2055].flip(0)
        save_file(sd, start / "model.safetensors", metadata={"format": "pt"})
        names = [*BASE_LANGUAGES, "cantonese", "yue", "cmn", "mandarin", None]
        rows = make_rows(self.dir, names, first=20)
        data, one_step = write_jsonl(self.dir / "p.jsonl", rows), ("--gradient_accumulation_steps", len(rows))
        _, seen = trainer(self.dir / "prompt", start, data, *one_step, plan=PLAN)
        self.assertEqual(len(seen), len(rows))
        matched, prompts = {}, {}
        for row, name in zip(rows, names):
            prompts[name] = prompt = renderer_prompt(start, row, name)
            hits = [i for i, x in enumerate(seen) if differs_at(x, prompt) == []]
            self.assertEqual(len(hits), 1, f"{name}: the renderer's prompt matches {len(hits)} training rows")
            matched[name] = hits[0]
            text = self.processor(text=row["text"])["input_ids"][0]
            self.assertEqual(prompt.size(0), 3 + (5 if name is None else 6) + len(text) + 2, name)
        self.assertEqual(sorted(matched.values()), list(range(len(rows))))

        # PLANT: a wrong id. Mandarin's rows sent to `chinese` differ from the renderer's prompt at the language's
        # position and nowhere else.
        real = lg.Languages.id_of
        with mock.patch.object(lg.Languages, "id_of", lambda s, n: 2055 if n == "cmn" else real(s, n)):
            _, wrong = trainer(self.dir / "prompt-wrong", start, data, *one_step, plan=PLAN)
        self.assertEqual(differs_at(wrong[matched["cmn"]], prompts["cmn"]), [5])
        self.assertEqual(differs_at(wrong[matched["english"]], prompts["english"]), [])

        # PLANT: the feature off, so every row has the no-language prefix v0.0.5 wrote. Only that row matches.
        _, off = trainer(self.dir / "prompt-off", start, data, *one_step)
        self.assertEqual([n for n in prompts if any(differs_at(x, prompts[n]) == [] for x in off)], [None])

    def test_an_unknown_language_is_refused_before_the_model_loads(self):
        rows = make_rows(self.dir, ["chinese", "klingon"], first=50)
        with self.assertRaisesRegex(SystemExit, "klingon"), \
                mock.patch.object(T, "Accelerator", side_effect=AssertionError("got as far as the accelerator")):
            trainer(self.dir / "unknown", self.base, write_jsonl(self.dir / "u.jsonl", rows), plan=PLAN)


# -------------------------------------------------------------------------------------------------------- the rows
class Rows(Work):
    def test_the_copy_is_exact_and_runs_once(self):
        table = load_file(self.base / "model.safetensors")[TABLE]
        before = table.clone()
        self.assertEqual(self.langs().write_copies(table), [(2087, 2055)])
        self.assertTrue(torch.equal(table[2087], before[2055]))
        self.assertEqual((table != before).any(dim=1).nonzero().flatten().tolist(), [2087])
        # The next phase starts from an export whose 2055 has been trained into something else.
        table[2055] += 0.5
        after = table.clone()
        second = self.langs(base=self.planned())
        self.assertTrue(second.applied_before)
        self.assertEqual(second.write_copies(table), [])
        self.assertTrue(torch.equal(table, after))
        # PLANT: the names lost from the config, so the plan would copy again. The row is in use, so it refuses.
        with self.assertRaisesRegex(lg.LanguagePlanError, "row 2087: its norm"):
            self.langs().write_copies(table)

    def test_a_swap_reads_every_source_first(self):
        table = load_file(self.base / "model.safetensors")[TABLE]
        before = table.clone()
        self.langs({**PLAN, "copy": {"chinese": "japanese", "cmn": "chinese"}}).write_copies(table)
        self.assertTrue(torch.equal(table[2087], before[2055]) and torch.equal(table[2055], before[2058]))

    def test_plans_that_would_not_do_what_they_say(self):
        table = load_file(self.base / "model.safetensors")[TABLE]
        for plan, why in (({"names": {"cmn": 3000}}, "not a language row"),
                          ({"names": {"cmn": 2150}}, "not a language row"),
                          ({"names": {"cmn": 40}}, "not a language row"),
                          ({"names": {"chinese": 2087}}, "is row 2055"),
                          ({"names": {"yue_dialect": 2087}}, "dialect"),
                          ({"names": {"auto": 2087}}, "auto"),
                          ({"copy": {"cmn": "chinese"}}, "neither a known language"),
                          ({"names": {"chinese": 2055}, "copy": {"chinese": 2058}}, "must also add a language name"),
                          ({"trian": ["chinese"]}, "unknown key"),
                          ({"primary_language": "cmn"}, "primary_language"),
                          ({"primary_untagged_share": 2}, "between 0 and 1")):
            with self.assertRaisesRegex(lg.LanguagePlanError, why):
                self.langs(plan)
        for plan, why in (({"names": {"cmn": 2087}}, "holds nothing"),
                          ({"names": {"yue": 2055, "cmn": 2087}, "copy": {"cmn": "chinese", "english": "chinese"}},
                           "row 2050: its norm")):
            with self.assertRaisesRegex(lg.LanguagePlanError, why):
                self.langs(plan).write_copies(table.clone())

    def test_a_trained_row_is_what_the_export_writes(self):
        """The forward of an attached row equals a lookup in the exported table, before training (no change at all)
        and after; the other rows get no gradient; and fp32 is what lets a small step land."""
        emb = torch.nn.Embedding.from_pretrained(load_file(self.base / "model.safetensors")[TABLE], freeze=True)
        ids = torch.tensor([[5, 2055, 2087, 2055, 2149]])
        before = emb(ids).clone()
        param = lg.attach_rows(emb, [2055])
        self.assertTrue(torch.equal(emb(ids), before))
        self.assertEqual(param.dtype, torch.float32)
        emb(ids).float().sum().backward()
        self.assertTrue(torch.equal(param.grad, torch.full((1, D), 2.0)))
        self.assertIsNone(emb.weight.grad)
        with torch.no_grad():
            for _ in range(40):
                param -= 1e-5
        bf16 = before[0, 1].clone()
        for _ in range(40):
            bf16 -= 1e-5
        table = lg.fold_rows({"talker.model.codec_embedding." + k: v for k, v in emb.state_dict().items()}, [2055])
        self.assertEqual(list(table), [TABLE])
        self.assertTrue(torch.equal(table[TABLE][ids], emb(ids)))
        moved = (table[TABLE][2055] != before[0, 1]).sum().item()
        self.assertGreater(moved, 2 * (bf16 != before[0, 1]).sum().item())
        self.assertTrue(torch.equal(emb.weight[2055], before[0, 1]), "the live table must not change on export")


# ---------------------------------------------------------------------------------------------- chained phases, GGUF
class RoundTrip(Work):
    """Two chained phases through the real trainer, as a release is built, then the GGUF."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        plan = {**PLAN, "primary_language": "chinese", "primary_untagged_share": 0.25}
        main = write_jsonl(cls.dir / "main.jsonl", make_rows(cls.dir, [None] * 12, first=100))
        cls.replay_rows = make_rows(cls.dir, ["cmn", "english", "japanese", "cmn", "french", None], first=130,
                                    speaker="other")
        replay = write_jsonl(cls.dir / "replay.jsonl", cls.replay_rows)
        voice = write_jsonl(cls.dir / "voice.jsonl", make_rows(cls.dir, [None] * 6, first=150))
        more = ("--replay_jsonl", replay, "--replay_share", 0.25)
        cls.log1, _ = trainer(cls.dir / "lang", cls.base, main, *more, "--checkpoint_every_epochs", 1, plan=plan)
        cls.log2, cls.seen2 = trainer(cls.dir / "spk", cls.dir / "lang" / "final_merged", voice, *more, "--bake",
                                      "--speaker_name", "v1", plan=plan)
        cls.voice_rows = [json.loads(x) for x in voice.read_text().splitlines()]

    def test_the_rows_through_both_phases(self):
        start = load_file(self.base / "model.safetensors")[TABLE]
        for phase in ("lang", "spk"):
            got, final = weights(self.dir / phase), self.dir / phase / "final_merged"
            changed = (got[TABLE] != start).any(dim=1).nonzero().flatten().tolist()
            self.assertEqual(changed, [2055, 2087] + ([3000] if phase == "spk" else []))
            self.assertTrue(torch.equal(got[TABLE][2087], start[2055]), "Mandarin's row is the base's, bit for bit")
            self.assertNotIn("talker.model.codec_embedding." + lg.ROWS_PARAM, got)
            self.assertEqual({v.dtype for v in got.values()}, {torch.bfloat16})
            cfg = json.loads((final / "config.json").read_text())["talker_config"]
            self.assertEqual(cfg["codec_language_id"], {**BASE_LANGUAGES, **PLAN["names"]})
            side = load_file(final / "lora_adapter" / lg.ROWS_FILE)
            self.assertEqual({k: v.tolist() for k, v in side.items()},
                             {f"{TABLE}.{r}": got[TABLE][r].tolist() for r in (2055, 2087)})
        self.assertIn("already in this checkpoint", self.log2)
        # The epoch export writes the same rows and names as the final one. (Its adapted layers may differ in the last
        # bit: the epoch export merges and unmerges the adapters in bf16 before the final merge, with or without a plan.)
        epoch = load_file(self.dir / "lang/checkpoint-epoch-0/model.safetensors")
        self.assertEqual(epoch.keys(), weights(self.dir / "lang").keys())
        self.assertTrue(torch.equal(epoch[TABLE], weights(self.dir / "lang")[TABLE]))
        self.assertEqual((self.dir / "lang/checkpoint-epoch-0/config.json").read_bytes(),
                         (self.dir / "lang/final_merged/config.json").read_bytes())
        # qwen_tts takes the new names from the export's config, with no code change.
        self.assertEqual(renderer_prompt(self.dir / "lang/final_merged", self.voice_rows[0], "cmn").size(0),
                         renderer_prompt(self.dir / "lang/final_merged", self.voice_rows[0], "chinese").size(0))

    def test_every_export_links_to_the_one_speech_tokenizer(self):
        """Both phases' exports link to the base's own folder, not to each other's. The second phase loaded through the
        first one's link, and qwen_tts is handed a folder it can read."""
        real = os.path.realpath(self.base / "speech_tokenizer")
        for export in ("lang/checkpoint-epoch-0", "lang/final_merged", "spk/final_merged"):
            link = self.dir / export / "speech_tokenizer"
            self.assertEqual(os.readlink(link), real)
        with mock.patch.object(StubTokenizer, "from_pretrained", side_effect=lambda d, *a, **k: (
                json.loads((Path(d) / "config.json").read_text()), StubTokenizer())[1]) as loaded:
            renderer_prompt(self.dir / "lang/final_merged", self.voice_rows[0], "cmn")
        self.assertEqual(Path(loaded.call_args[0][0]), self.dir / "lang/final_merged/speech_tokenizer")

    def test_the_baked_voice_leaves_the_replay_rows_out(self):
        """Row 3000 is the mean over the voice's own six clips, although other speakers' rows trained beside them."""
        sd = load_file(self.dir / "lang/final_merged/model.safetensors")
        enc = M.Qwen3TTSSpeakerEncoder(self.config.speaker_encoder_config).to(torch.bfloat16)
        enc.load_state_dict({k[len("speaker_encoder."):]: v for k, v in sd.items() if k.startswith("speaker_encoder.")})
        ds = TTSDataset(self.voice_rows + self.replay_rows, self.processor, self.config)
        with torch.no_grad():
            emb = torch.cat([enc(ds.collate_fn([ds[i]])["ref_mels"].to(torch.bfloat16)).float() for i in range(len(ds))])
        baked = weights(self.dir / "spk")[TABLE][3000].float()
        n = len(self.voice_rows)
        near = (baked - emb[:n].mean(0)).abs().max().item()
        far = (baked - emb.mean(0)).abs().max().item()
        self.assertLess(near, 0.01 * baked.abs().max().item())
        self.assertGreater(far, 3 * near, "the check could not tell a mean that includes the replay rows")

    def test_two_voices_with_replay(self):
        own = vb.VoiceMeans(["a", "b"])
        emb = torch.tensor([[1.0], [3.0], [50.0], [5.0]])
        lg.add_own_rows(own, emb, {"voice_idx": torch.tensor([0, 1, 0, 1]), "replay": torch.tensor([0, 0, 1, 0]).bool()})
        lg.add_own_rows(own, emb[2:3], {"voice_idx": torch.tensor([0]), "replay": torch.tensor([True])})
        self.assertEqual({k: v.item() for k, v in own.vectors().items()}, {"a": 1.0, "b": 4.0})
        self.assertEqual(own.count, {"a": 1, "b": 2})

    @unittest.skipUnless(CONVERTER.is_file(), f"no converter at {CONVERTER}")
    def test_the_gguf_holds_the_rows_bit_for_bit(self):
        import gguf

        def read(checkpoint: Path, kind: str):
            out = self.dir / f"{checkpoint.parent.name}-{checkpoint.name}-{kind}.gguf"
            subprocess.run([sys.executable, str(CONVERTER), "-i", str(checkpoint), "-o", str(out), "-t", kind],
                           check=True, capture_output=True)
            g = gguf.GGUFReader(out)
            names = [str(bytes(g.fields["qwen3-tts.codec.language_names"].parts[i]), "utf-8")
                     for i in g.fields["qwen3-tts.codec.language_names"].data]
            ids = [int(g.fields["qwen3-tts.codec.language_ids"].parts[i][0])
                   for i in g.fields["qwen3-tts.codec.language_ids"].data]
            table = next(t for t in g.tensors if t.name.endswith("codec_embd.weight") and t.name.startswith("talker"))
            return dict(zip(names, ids)), table

        final = self.dir / "spk/final_merged"
        trained, start = weights(self.dir / "spk")[TABLE], load_file(self.base / "model.safetensors")[TABLE]
        for kind in ("f32", "q8_0"):
            langs, table = read(final, kind)
            self.assertEqual(langs, {**BASE_LANGUAGES, **PLAN["names"]})
            _, old = read(self.base, kind)
            rows = np.asarray(table.data).reshape(3072, -1)
            old_rows = np.asarray(old.data).reshape(3072, -1)
            want = trained.float().numpy()
            if kind == "q8_0":
                self.assertEqual(table.tensor_type, gguf.GGMLQuantizationType.Q8_0)
                want = gguf.quants.quantize(want, gguf.GGMLQuantizationType.Q8_0)
            self.assertEqual(rows.tobytes(), want.reshape(3072, -1).tobytes(), "every row, the trained one included")
            # Mandarin in the new file is, byte for byte, `chinese` in the base's file; `chinese` is not.
            self.assertEqual(rows[langs["cmn"]].tobytes(), old_rows[2055].tobytes())
            self.assertNotEqual(rows[langs["chinese"]].tobytes(), old_rows[2055].tobytes())
            # PLANT: one bit of one value.
            bad = rows[2055].copy().view(np.uint8)
            bad[3] ^= 1
            self.assertNotEqual(bad.tobytes(), want.reshape(3072, -1)[2055].tobytes())
        self.assertTrue(torch.equal(trained[2087], start[2055]))

    def test_loss_per_language_is_logged(self):
        """12 main rows at a quarter untagged and 4 replay rows: the counts, the lines and MLflow agree."""
        epoch = re.search(r"LANGLOSS epoch=0 (.*)", self.log1).group(1)
        counts = {k: int(n) for k, n in re.findall(r"(\w+) [\d.]+ \(n (\d+)\)", epoch)}
        self.assertEqual(counts["chinese"], 9)
        self.assertEqual(sum(counts.values()), 16)
        windows = re.findall(r"LANGLOSS step=(\d+) (.*)", self.log1)
        self.assertEqual([int(s) for s, _ in windows], [2, 4, 6, 8])
        total = {}
        for _, line in windows:
            for k, m, n in re.findall(r"(\w+) ([\d.]+) \(n (\d+)\)", line):
                s, c = total.get(k, (0.0, 0))
                total[k] = (s + float(m) * int(n), c + int(n))
        self.assertEqual({k: c for k, (_, c) in total.items()}, counts)
        # Summed over languages it is the epoch's talker loss, which the trainer computes separately.
        talker = float(re.search(r"\| talker ([\d.]+)", self.log1).group(1))
        self.assertAlmostEqual(sum(s for s, _ in total.values()) / 16, talker, places=3)
        import mlflow
        mlflow.flush_async_logging()
        client = mlflow.MlflowClient(MLFLOW_URI)
        run, = [r for r in client.search_runs([e.experiment_id for e in client.search_experiments()])
                if r.data.params["output_model_path"] == str(self.dir / "lang")]
        logged = {k: len(client.get_metric_history(run.info.run_id, f"loss_language/{k}")) for k in counts}
        self.assertEqual(logged, {k: sum(f"{k} " in line for _, line in windows) for k in counts})


class Loss(unittest.TestCase):
    def test_forgetting_one_language_moves_only_its_line(self):
        torch.manual_seed(0)
        logits, targets = torch.randn(4, 9, 50), torch.randint(0, 50, (4, 9))
        targets[0, 5:] = targets[2, :3] = -100
        groups = torch.tensor([1, 2, 2, 0])
        loss = lg.LanguageLoss(["none", "chinese", "cmn"])
        loss.add(logits, targets, groups)
        first = loss.take_window()
        ce = lambda i: torch.nn.functional.cross_entropy(logits[i], targets[i], ignore_index=-100).item()
        self.assertAlmostEqual(first["chinese"][0], ce(0), places=5)
        self.assertAlmostEqual(first["cmn"][0], (ce(1) + ce(2)) / 2, places=5)
        self.assertEqual({k: n for k, (_, n) in first.items()}, {"none": 1, "chinese": 1, "cmn": 2})
        self.assertEqual(loss.take_window(), {})
        logits[1:3] = -logits[1:3] * 3                                          # the plant: cmn is forgotten
        loss.add(logits, targets, groups)
        second = loss.take_window()
        self.assertGreater(second["cmn"][0], first["cmn"][0] + 0.5)
        self.assertEqual((second["chinese"], second["none"]), (first["chinese"], first["none"]))
        self.assertEqual(sum(n for _, n in loss.take_epoch().values()), 8)


# -------------------------------------------------------------------------------------------- replay, off, and resume
class Replay(Work):
    def test_the_share_and_the_draws(self):
        s = lg.ReplaySampler(90, 7, 0.1, torch.Generator().manual_seed(1))
        self.assertEqual((s.drawn, len(s)), (10, 100))
        one, two = list(s), list(s)
        for order in (one, two):
            self.assertEqual(sorted(i for i in order if i < 90), list(range(90)))
            picks = [order.count(90 + i) for i in range(7)]
            self.assertEqual((sum(picks), max(picks) - min(picks)), (10, 1))       # seven rows, ten draws
        self.assertNotEqual(one, two)
        again = lg.ReplaySampler(90, 7, 0.1, torch.Generator().manual_seed(1))
        self.assertEqual([list(again), list(again)], [one, two])
        self.assertNotEqual(one, sorted(one))
        for bad in ((90, 7, 0), (90, 7, 1), (0, 7, 0.1), (90, 0, 0.1)):
            with self.assertRaises(ValueError):
                lg.ReplaySampler(*bad)

    def test_the_untagged_share_is_fixed_by_the_seed(self):
        langs = self.langs({**PLAN, "primary_language": "chinese", "primary_untagged_share": 0.25})
        rows = [{"text": str(i)} for i in range(40)] + [{"text": "own", "language": "cmn"}, {"text": "a", "language": "Auto"}]
        one = langs.tag_primary(rows, 1)
        self.assertEqual(langs.counts(one), {"chinese": 30, "none": 11, "cmn": 1})
        self.assertEqual(one, langs.tag_primary(rows, 1))
        self.assertNotEqual(one, langs.tag_primary(rows, 2))
        self.assertNotIn("language", rows[0])
        self.assertEqual(self.langs().tag_primary(rows, 1), rows)


class OffAndResume(Work):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plain = write_jsonl(cls.dir / "plain.jsonl", make_rows(cls.dir, [None] * 10, first=200))
        cls.mixed = write_jsonl(cls.dir / "mixed.jsonl", make_rows(
            cls.dir, ["chinese", None, "chinese", "cmn", "chinese", None, "chinese", "english", "chinese"], first=220))
        cls.replay = write_jsonl(cls.dir / "replay.jsonl", make_rows(
            cls.dir, ["cmn", "korean", "japanese", None], first=240))

    def test_an_empty_plan_changes_nothing(self):
        """Off, and on with nothing to do: the same embeddings into the talker and the same exported bytes."""
        _, off = trainer(self.dir / "off", self.base, self.plain)
        _, on = trainer(self.dir / "on", self.base, self.plain, plan={})
        self.assertEqual(len(off), 10)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(off, on)))
        self.assertTrue(same(weights(self.dir / "off"), weights(self.dir / "on")))
        self.assertEqual((self.dir / "off/final_merged/config.json").read_bytes(),
                         (self.dir / "on/final_merged/config.json").read_bytes())
        # The comparison sees a difference: the same rows with a language train another model.
        trainer(self.dir / "tagged", self.base, self.plain, plan={"primary_language": "chinese"})
        self.assertFalse(same(weights(self.dir / "off"), weights(self.dir / "tagged")))

    def test_a_mixed_language_resume_is_the_same_draw(self):
        """Two epochs of mixed languages with replay, killed inside the second and resumed: every micro-batch after
        the checkpoint, and the exported model, equal the uninterrupted run's bit for bit."""
        args = (self.base, self.mixed, "--replay_jsonl", self.replay, "--replay_share", 0.25, "--num_epochs", 2,
                "--checkpoint_every_steps", 4)
        _, whole = trainer(self.dir / "whole", *args, plan=PLAN)
        self.assertEqual(len(whole), 24)                                             # (9 + 3) x 2
        _, first = trainer(self.dir / "cut", *args, plan=PLAN, kill_at=8)
        ckpt = self.dir / "cut" / "resume" / "step-8"
        state = json.loads((ckpt / "resume_state.json").read_text())
        self.assertEqual((state["epoch"], state["epoch_micro_batches"], len(first)), (1, 4, 16))
        self.assertEqual(load_file(ckpt / "model.safetensors")
                         ["base_model.model.talker.model.codec_embedding." + lg.ROWS_PARAM].dtype, torch.float32)
        log, rest = trainer(self.dir / "resumed", *args, "--resume_from", ckpt, plan=PLAN)
        self.assertIn("the SAME draw", log)
        self.assertEqual(len(rest), 8, "a resumed run must replay no data")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first + rest, whole)))
        self.assertTrue(same(weights(self.dir / "whole"), weights(self.dir / "resumed")))
        start, end = load_file(self.base / "model.safetensors"), weights(self.dir / "whole")
        self.assertGreater(sum(not torch.equal(start[k], end[k]) for k in start), 5, "the run must have trained")

        # PLANT: the finished epoch's draws left out. The order is another one, and the resume says so.
        with mock.patch.object(rp, "fast_forward"), self.assertRaisesRegex(SystemExit, "data generator"):
            trainer(self.dir / "plant1", *args, "--resume_from", ckpt, plan=PLAN)
        # PLANT: the same number of replay rows with other content. No generator can show that; the digest does.
        other = write_jsonl(self.dir / "other.jsonl", make_rows(self.dir, ["cmn", "korean", "japanese", None], first=300))
        with self.assertRaisesRegex(SystemExit, "replay_jsonl_sha256"):
            trainer(self.dir / "plant2", *args[:3], other, *args[4:], "--resume_from", ckpt, plan=PLAN)
        with self.assertRaisesRegex(SystemExit, "Different: plan"):
            trainer(self.dir / "plant3", *args, "--resume_from", ckpt, plan={**PLAN, "train_lr_scale": 2})
        with self.assertRaisesRegex(SystemExit, "without it"):
            trainer(self.dir / "plant4", self.base, self.mixed, "--resume_from", ckpt)

    def test_replay_needs_a_plan(self):
        for extra in (("--replay_jsonl", self.replay, "--replay_share", 0.2), ("--replay_jsonl", self.replay)):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                trainer(self.dir / "refused", self.base, self.mixed, *extra)


# ------------------------------------------------------------------------------------------- the full fine-tune
# Every optimizer and precision --full_ft can build: (name, needs bitsandbytes, arguments).
FULL = [("fp32 masters", False, ("--full_ft_precision", "bf16_master_fp32")),
        ("fp32 masters, 8-bit moments", True, ("--full_ft_precision", "bf16_master_fp32", "--full_ft_optimizer", "adamw8bit")),
        ("fp32 masters in host memory, 8-bit moments", True,
         ("--full_ft_precision", "bf16_master_fp32", "--full_ft_optimizer", "adamw8bit", "--offload_master")),
        ("stochastic rounding", True, ("--full_ft_precision", "bf16_sr", "--full_ft_optimizer", "adamw8bit")),
        ("plain bf16", False, ("--full_ft_precision", "bf16")),
        ("fp32 weights", False, ("--full_ft_precision", "fp32"))]
TEXT = "talker.model.text_embedding.weight"


class FullFineTune(Work):
    """--full_ft trains the whole codec table. The plan has to mean there what it means under LoRA."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.rows = write_jsonl(cls.dir / "ft.jsonl", make_rows(
            cls.dir, ["chinese", None, "cmn", "chinese", "english", None, "chinese", "cmn"], first=400))
        cls.replay = write_jsonl(cls.dir / "ft-replay.jsonl", make_rows(cls.dir, ["cmn", "korean", "french"], first=420))
        cls.more = ("--replay_jsonl", cls.replay, "--replay_share", 0.2, "--full_ft")
        cls.start = load_file(cls.base / "model.safetensors")

    def configs(self):
        for name, bnb, args in FULL:
            if HAVE_BNB or not bnb:
                yield name, args

    def changed_languages(self, table) -> list:
        want = self.start[TABLE].clone()
        want[2087] = want[2055]
        rows = [*sorted(set(BASE_LANGUAGES.values())), 2087]
        return [r for r in rows if not torch.equal(table[r], want[r])]

    def test_every_optimizer_trains_one_language_row_and_holds_the_rest(self):
        _, lora = trainer(self.dir / "ft-lora", self.base, self.rows, *self.more[:-1], plan=PLAN)
        for i, (name, args) in enumerate(self.configs()):
            frozen = () if i in (1, 5) else ("--freeze_text_embedding",)
            with self.subTest(name):
                out = self.dir / f"ft{i}"
                log, seen = trainer(out, self.base, self.rows, *self.more, *args, *frozen, plan=PLAN)
                got = weights(out)
                self.assertEqual(self.changed_languages(got[TABLE]), [2055])
                self.assertEqual(got.keys(), self.start.keys())
                self.assertEqual({v.dtype for v in got.values()}, {torch.bfloat16})
                self.assertFalse((out / "final_merged" / "lora_adapter").exists())
                self.assertEqual(json.loads((out / "final_merged" / "config.json").read_text())["talker_config"]
                                 ["codec_language_id"], {**BASE_LANGUAGES, **PLAN["names"]})
                # The run trained: the codec rows of the audio moved, and the text table did unless it was frozen.
                self.assertFalse(torch.equal(got[TABLE][:2048], self.start[TABLE][:2048]))
                self.assertEqual(torch.equal(got[TEXT], self.start[TEXT]), bool(frozen))
                self.assertIn("LANGLOSS epoch=0", log)
                # The same prompts, in the same order, as under LoRA, until the first update.
                self.assertEqual(len(seen), len(lora))
                if name != "fp32 weights":
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(seen[:2], lora[:2])))

    @unittest.skipUnless(HAVE_BNB, "bitsandbytes not installed (pip install -r requirements-8bit.txt)")
    def test_plants_show_why_the_rows_are_held(self):
        """Stochastic rounding turns weight decay on a row with no gradient into changed values, so without the restore
        the frozen languages drift; without the gradient cut they train."""
        args = (self.base, self.rows, *self.more, "--full_ft_precision", "bf16_sr", "--full_ft_optimizer", "adamw8bit",
                "--lr", "0.1")
        trainer(self.dir / "sr", *args, plan=PLAN)
        self.assertEqual(self.changed_languages(weights(self.dir / "sr")[TABLE]), [2055])
        with mock.patch.object(lg.HeldRows, "restore", lambda self: None):
            trainer(self.dir / "sr-drift", *args, plan=PLAN)
        self.assertGreater(len(self.changed_languages(weights(self.dir / "sr-drift")[TABLE])), 6)

    def test_a_held_row_gets_no_gradient_and_the_others_keep_theirs(self):
        emb = torch.nn.Embedding.from_pretrained(self.start[TABLE].float(), freeze=False)
        plain = torch.nn.Embedding.from_pretrained(self.start[TABLE].float(), freeze=False)
        ids = torch.tensor([[5, 2050, 2055, 2055, 2149, 3]])
        held = lg.HeldRows(emb, [2050, 2087])
        param = lg.attach_rows(emb, [2055])
        for e in (emb, plain):
            (e(ids) * torch.arange(6).view(1, 6, 1)).sum().backward()
        self.assertTrue(torch.equal(emb(ids), plain(ids)))
        self.assertEqual(emb.weight.grad[[2050, 2055]].abs().sum(), 0)
        self.assertGreater(plain.weight.grad[2050].abs().sum(), 0)              # the check sees a gradient
        self.assertTrue(torch.equal(emb.weight.grad[[5, 2149, 3]], plain.weight.grad[[5, 2149, 3]]))
        self.assertTrue(torch.equal(param.grad[0], plain.weight.grad[2055]))
        with torch.no_grad():
            emb.weight += 1
        held.restore()
        self.assertTrue(torch.equal(emb.weight[[2050, 2087]], plain.weight[[2050, 2087]]))
        self.assertTrue(torch.equal(emb.weight[2058], plain.weight[2058] + 1))

    def test_a_resume_continues_from_the_trained_row(self):
        """A full fine-tune does not restore its moments, so the resumed run is not the same draw. Its rows, its data and
        its starting weights must still be the checkpoint's."""
        for i, (name, args) in enumerate(self.configs()):
            with self.subTest(name):
                run = (self.base, self.rows, *self.more, *args, "--num_epochs", 2, "--checkpoint_every_steps", 3)
                _, whole = trainer(self.dir / f"r{i}", *run, plan=PLAN)
                _, first = trainer(self.dir / f"r{i}-cut", *run, plan=PLAN, kill_at=3)
                ckpt = self.dir / f"r{i}-cut" / "resume" / "step-3"
                log, rest = trainer(self.dir / f"r{i}-again", *run, "--resume_from", ckpt, plan=PLAN)
                self.assertEqual((len(first), len(first) + len(rest)), (6, len(whole)))
                self.assertTrue(torch.equal(rest[0], whole[6]), "the first batch after the resume")
                self.assertEqual("re-seeded" in log, "masters" in name)
                self.assertEqual(self.changed_languages(weights(self.dir / f"r{i}-again")[TABLE]), [2055])

    def test_the_small_model(self):
        """tts_model_size 0b6 goes through both kinds of training with a plan and stays 0b6."""
        small = self.dir / "small"
        subprocess.run(["cp", "-r", str(self.base), str(small)], check=True)
        cfg = json.loads((small / "config.json").read_text())
        (small / "config.json").write_text(json.dumps({**cfg, "tts_model_size": "0b6"}))
        for kind, args in (("lora", ()), ("full", ("--full_ft", "--freeze_text_embedding", *FULL[0][2]))):
            trainer(self.dir / f"small-{kind}", small, self.rows, *args, "--copy_speech_tokenizer",
                    "--checkpoint_every_epochs", 1, plan=PLAN)
            for export in ("checkpoint-epoch-0", "final_merged"):
                copied = self.dir / f"small-{kind}" / export / "speech_tokenizer"
                self.assertTrue(copied.is_dir() and not copied.is_symlink(), "--copy_speech_tokenizer")
            out = json.loads((self.dir / f"small-{kind}" / "final_merged" / "config.json").read_text())
            self.assertEqual((out["tts_model_size"], out["talker_config"]["codec_language_id"]["cmn"]), ("0b6", 2087))
            self.assertEqual(self.changed_languages(weights(self.dir / f"small-{kind}")[TABLE]), [2055])

    def test_the_code_predictor_scope(self):
        """It freezes the talker: a plan that trains a row is refused, one that only names and tags works."""
        scope = ("--full_ft", "--full_ft_scope", "code_predictor", "--sub_talker_weight", 0.3)
        err = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
            trainer(self.dir / "cp-refused", self.base, self.rows, *scope, plan=PLAN)
        self.assertIn("code_predictor freezes", err.getvalue())
        trainer(self.dir / "cp", self.base, self.rows, *scope, plan={k: v for k, v in PLAN.items() if k != "train"})
        got = weights(self.dir / "cp")
        self.assertEqual(self.changed_languages(got[TABLE]), [])
        self.assertTrue(any(not torch.equal(got[k], self.start[k]) for k in got if "code_predictor" in k))

    def test_a_step_checkpoint_becomes_the_same_export(self):
        """src/score_checkpoints.py turns a saved step into an export. At the last step that is the run's own export: the
        rows are in the table and the names in the config, for an adapter run and for a full fine-tune."""
        for kind, args, scale in (("lora", (), 4.0), ("full", ("--full_ft", *FULL[0][2]), None)):
            out = self.dir / f"step-{kind}"
            trainer(out, self.base, self.rows, *args, "--checkpoint_every_steps", 4, plan=PLAN)
            step = out / "resume" / "step-4"
            made = sc.materialize(step, self.base, self.dir / f"made-{kind}", scale)
            got, want = load_file(made / "model.safetensors"), weights(out)
            self.assertEqual(got.keys(), want.keys())
            self.assertTrue(torch.equal(got[TABLE], want[TABLE]))
            self.assertEqual(self.changed_languages(got[TABLE]), [2055])
            if kind == "full":
                self.assertTrue(same(got, want))
            self.assertEqual(json.loads((made / "config.json").read_text())["talker_config"],
                             json.loads((out / "final_merged" / "config.json").read_text())["talker_config"])
            # PLANT: a state that does not say which rows it trained.
            state = json.loads((step / "resume_state.json").read_text())
            state["languages"].pop("trained_rows")
            (step / "resume_state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(SystemExit, "names 0"):
                sc.materialize(step, self.base, self.dir / f"refused-{kind}", scale)


class CheckPlan(Work):
    def test_the_command_line_check(self):
        """What `recipe.py check` runs before the data stages: the trainer's own refusals, in seconds."""
        plan, bad = self.dir / "good.json", self.dir / "bad.json"
        plan.write_text(json.dumps(PLAN))
        bad.write_text(json.dumps({"names": {"cmn": 3000}}))
        rows = write_jsonl(self.dir / "ok.jsonl", [{"language": "cmn"}, {"language": "English"}, {}])
        odd = write_jsonl(self.dir / "odd.jsonl", [{"language": "klingon"}])
        for args, code, words in (((plan, self.base, rows), 0, "language plan ok"), ((bad, self.base), 1, "not a language row"),
                                  ((plan, self.base, odd), 1, "klingon"), ((plan, self.dir / "absent"), 1, "No such file")):
            text = io.StringIO()
            with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
                self.assertEqual(lg.main([str(a) for a in args]), code, text.getvalue())
            self.assertIn(words, text.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)

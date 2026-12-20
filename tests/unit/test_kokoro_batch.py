"""Fast unit tests for data/kokoro_batch.py using a tiny fake KModel."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from data.kokoro_batch import (
    FRAMES_TO_SAMPLES,
    BatchedKModel,
    bucket_by_length,
    build_metadata_row,
    parse_devices,
    resolve_dtype,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeTextEncoder(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.hidden = hidden

    def forward(self, d_en, s, input_lengths, text_mask):
        # d_en: (B, hidden, T) -> return distinct per-token vectors (B, T, hidden)
        # so exact pred_aln_trg token->frame alignment can be asserted via `en`.
        b, _, t = d_en.shape
        tok_ids = torch.arange(1, t + 1, dtype=d_en.dtype, device=d_en.device)
        return tok_ids.view(1, t, 1).expand(b, t, self.hidden).clone()


class _FakeKTextEncoder(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.hidden = hidden
        self.recorded_masks: list[torch.Tensor] = []
        self.recorded_lengths: list[torch.Tensor] = []

    def forward(self, input_ids, input_lengths, text_mask):
        self.recorded_lengths.append(input_lengths.detach().cpu())
        self.recorded_masks.append(text_mask.detach().cpu())
        b, t = input_ids.shape
        return torch.ones((b, self.hidden, t), device=input_ids.device, dtype=torch.float32)


class _FakeDecoder(nn.Module):
    def forward(self, asr, f0_pred, n_pred, ref_s_dec):
        # asr: (B, C, max_frames) -> emit max_frames * 600 samples per item
        b, _, max_frames = asr.shape
        return torch.arange(b * max_frames * FRAMES_TO_SAMPLES, dtype=asr.dtype, device=asr.device).reshape(
            b, max_frames * FRAMES_TO_SAMPLES
        )


class _FakeKModel(nn.Module):
    """Minimal mock of kokoro.KModel with deterministic alignment & duration."""

    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.vocab = {"a": 1, "b": 2, "c": 3}
        self.context_length = 64
        self.hidden = hidden
        self.recorded_attention_masks: list[torch.Tensor] = []
        self.recorded_pred_aln_trg: list[torch.Tensor] = []

        self.bert_encoder = nn.Linear(hidden, hidden)
        self.text_encoder = _FakeKTextEncoder(hidden=hidden)
        self.decoder = _FakeDecoder()

        lstm = nn.LSTM(hidden, hidden, batch_first=True)
        duration_proj = nn.Linear(hidden, 2)
        with torch.no_grad():
            duration_proj.weight.zero_()
            duration_proj.bias.fill_(10.0)  # sigmoid(10) ~ 1.0 -> sum=2 -> pred_dur=2 per valid token

        self.predictor = SimpleNamespace(
            text_encoder=_FakeTextEncoder(hidden=hidden),
            lstm=lstm,
            duration_proj=duration_proj,
            F0Ntrain=self._fake_f0n,
        )

    def bert(self, input_ids, attention_mask):
        self.recorded_attention_masks.append(attention_mask.detach().cpu())
        b, t = input_ids.shape
        return torch.zeros((b, t, self.hidden), device=input_ids.device, dtype=torch.float32)

    def _fake_f0n(self, en, s):
        self.recorded_pred_aln_trg.append(en.detach().cpu())
        b, _, max_frames = en.shape
        f0 = torch.zeros((b, max_frames), device=en.device, dtype=en.dtype)
        n = torch.zeros((b, max_frames), device=en.device, dtype=en.dtype)
        return f0, n


def test_parse_devices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert parse_devices("auto") == ["cpu"]
    assert parse_devices("cpu") == ["cpu"]
    assert parse_devices("cuda") == ["cuda:0"]
    assert parse_devices("cuda:0, cuda:1") == ["cuda:0", "cuda:1"]
    assert parse_devices("  ,  ") == ["cpu"]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert parse_devices("auto") == ["cuda:0", "cuda:1"]
    assert parse_devices("cuda") == ["cuda:0", "cuda:1"]


def test_resolve_dtype():
    assert resolve_dtype("fp32", "cpu") is torch.float32
    assert resolve_dtype("bf16", "cpu") is torch.bfloat16
    assert resolve_dtype("fp16", "cuda:0") is torch.float16
    with pytest.warns(RuntimeWarning, match="falling back to fp32"):
        assert resolve_dtype("fp16", "cpu") is torch.float32
    with pytest.raises(ValueError, match="Unsupported dtype"):
        resolve_dtype("int8", "cpu")


def test_bucket_by_length():
    items = [
        {"phonemes": "aaaa"},
        {"phonemes": "a"},
        {"phonemes": "aaa"},
        {"phonemes": "aa"},
        {"phonemes": "aaaaa"},
    ]
    buckets = bucket_by_length(items, batch_size=2)
    assert [[len(x["phonemes"]) for x in b] for b in buckets] == [[1, 2], [3, 4], [5]]
    assert bucket_by_length([], batch_size=2) == []
    with pytest.raises(ValueError, match="batch_size"):
        bucket_by_length(items, batch_size=0)


def test_forward_batch_padding_alignment_and_trimming():
    fake_model = _FakeKModel(hidden=8)
    # Force distinct per-token durations and make bert_encoder output non-zero
    # so we can inspect pred_aln_trg columns via `en`.
    with torch.no_grad():
        fake_model.bert_encoder.weight.zero_()
        fake_model.bert_encoder.bias.fill_(1.0)

    batched = BatchedKModel(fake_model, device="cpu", dtype="fp32")
    # Sequence lengths after BOS/EOS wrapping: "a" -> 3, "abca" -> 6
    phonemes_list = ["a", "abca"]
    ref_s_list = [torch.zeros(256), torch.ones(256)]

    outputs = batched.forward_batch(phonemes_list, ref_s_list, speed=1.0)
    assert len(outputs) == 2

    # 1. Check attention mask and text_mask padding positions
    attn_mask = fake_model.recorded_attention_masks[0]
    text_mask = fake_model.text_encoder.recorded_masks[0]
    lengths = fake_model.text_encoder.recorded_lengths[0]
    assert lengths.tolist() == [3, 6]
    assert attn_mask.tolist() == [
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
    ]
    assert text_mask.tolist() == [
        [False, False, False, True, True, True],
        [False, False, False, False, False, False],
    ]

    # 2. Check pred_dur is trimmed to valid length (zeroed on padding)
    wav0, dur0 = outputs[0]
    wav1, dur1 = outputs[1]
    assert dur0.tolist() == [2, 2, 2]
    assert dur1.tolist() == [2, 2, 2, 2, 2, 2]

    # 3. Check alignment matrix frames match exact token->frame mapping and zeroed padding
    en = fake_model.recorded_pred_aln_trg[0]  # (B=2, hidden=8, max_frames=12)
    assert en.shape == (2, 8, 12)
    # Item 0 has 3 valid tokens (ids 1, 2, 3), each repeated 2 frames; frames 6..11 padded to 0
    assert en[0, 0].tolist() == [1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0]
    assert torch.all(en[0, :, 6:] == 0)
    # Item 1 has 6 valid tokens (ids 1..6), each repeated 2 frames
    assert en[1, 0].tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]

    # 4. Check waveform trimming to total_frames * 600
    assert wav0.shape == (int(dur0.sum().item()) * FRAMES_TO_SAMPLES,)
    assert wav1.shape == (int(dur1.sum().item()) * FRAMES_TO_SAMPLES,)
    assert wav0.dtype == torch.float32
    assert wav1.dtype == torch.float32


def test_forward_batch_edge_cases():
    fake_model = _FakeKModel(hidden=8)
    batched = BatchedKModel(fake_model, device="cpu", dtype="fp32")

    assert batched.forward_batch([], []) == []
    with pytest.raises(ValueError, match="same length"):
        batched.forward_batch(["a"], [torch.zeros(256), torch.zeros(256)])

    # Single item and equal-length batch (non-packed LSTM branch)
    out_single = batched.forward_batch(["ab"], [torch.zeros(256)], speed=2.0)
    assert out_single[0][1].tolist() == [1, 1, 1, 1]
    assert out_single[0][0].shape == (4 * FRAMES_TO_SAMPLES,)

    out_eq = batched.forward_batch(["ab", "bc"], [torch.zeros(256), torch.ones(256)], speed=1.0)
    assert [d.tolist() for _, d in out_eq] == [[2, 2, 2, 2], [2, 2, 2, 2]]

    # Unknown phonemes skipped; context length enforced
    assert batched.encode_phonemes("a?b") == [0, 1, 2, 0]
    with pytest.raises(AssertionError, match="too long"):
        batched.encode_phonemes("a" * 63)


def test_build_metadata_row_schema(tmp_path: Path):
    wav_path = tmp_path / "wavs" / "000001.wav"
    row = build_metadata_row(
        sample_id="000001",
        text="hello world",
        voice="af_heart",
        lang_code="a",
        speed=1.0,
        wav_path=wav_path,
        out_dir=tmp_path,
        sample_rate=24000,
        audio_len=48000,
        phonemes=["həloʊ", "wɜːld"],
        durations=[{"text": "hello", "phonemes": "həloʊ", "dur": 0.5, "start": 0.0, "end": 0.5}],
        pred_dur=[2, 2, 2],
    )
    assert list(row.keys()) == [
        "id",
        "text",
        "voice",
        "lang_code",
        "speed",
        "wav",
        "sample_rate",
        "duration_s",
        "phonemes",
        "durations",
        "pred_dur",
    ]
    assert row["wav"] == "wavs/000001.wav"
    assert row["duration_s"] == 2.0
    assert row["phonemes"] == "həloʊ wɜːld"


def test_dry_run_skips_torch_and_kokoro(tmp_path: Path):
    in_csv = tmp_path / "text.csv"
    in_csv.write_text("text\nHello world.\nSecond line.\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    code = (
        "import sys; "
        "from data.generate_kokoro_dataset import main; "
        f"rc = main(['--input', {str(in_csv)!r}, '--out-dir', {str(out_dir)!r}, '--dry-run']); "
        "assert rc == 0; "
        "assert 'torch' not in sys.modules, 'torch was imported during --dry-run'; "
        "assert 'kokoro' not in sys.modules, 'kokoro was imported during --dry-run'; "
        "print('DRY_RUN_NO_TORCH_KOKORO_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY_RUN_NO_TORCH_KOKORO_OK" in proc.stdout

    meta_lines = (out_dir / "metadata.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(meta_lines) == 2
    row = json.loads(meta_lines[0])
    assert row["id"] == "000001"
    assert row["dry_run"] is True


def test_dry_run_cli_flags(tmp_path: Path):
    in_csv = tmp_path / "text.csv"
    in_csv.write_text("text\nFirst line.\nSecond line.\nThird line.\n", encoding="utf-8")
    out_dir = tmp_path / "out_flags"

    proc = subprocess.run(
        [
            sys.executable,
            "data/generate_kokoro_dataset.py",
            "--input", str(in_csv),
            "--out-dir", str(out_dir),
            "--voices", "af_heart,am_adam",
            "--lang-code", "b",
            "--speed", "1.2",
            "--sample-rate", "22050",
            "--offset", "1",
            "--limit", "2",
            "--append",
            "--workers", "2",
            "--batch-size", "4",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[done] metadata" in proc.stdout
    rows = [json.loads(line) for line in (out_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert [r["id"] for r in rows] == ["000002", "000003"]
    assert [r["voice"] for r in rows] == ["af_heart", "am_adam"]
    assert all(r["lang_code"] == "b" and r["speed"] == 1.2 and r["sample_rate"] == 22050 for r in rows)

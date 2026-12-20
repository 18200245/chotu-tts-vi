from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def test_read_text_csv_header(tmp_path):
    sys.path.insert(0, str(DATA))
    try:
        from generate_kokoro_dataset import read_text_csv

        p = tmp_path / "t.csv"
        p.write_text('text\n"One."\n"Two, with comma."\n', encoding="utf-8")
        assert read_text_csv(p) == ["One.", "Two, with comma."]
    finally:
        sys.path.pop(0)


def test_read_text_csv_no_header(tmp_path):
    sys.path.insert(0, str(DATA))
    try:
        from generate_kokoro_dataset import read_text_csv

        p = tmp_path / "t.csv"
        p.write_text("One.\nTwo.\n", encoding="utf-8")
        assert read_text_csv(p) == ["One.", "Two."]
    finally:
        sys.path.pop(0)


def test_generate_captures_kokoro_durations(tmp_path, monkeypatch):
    import numpy as np

    sys.path.insert(0, str(DATA))
    try:
        import generate_kokoro_dataset as gen

        class _Tok:
            def __init__(self, text, phonemes, start, end):
                self.text, self.phonemes = text, phonemes
                self.start_ts, self.end_ts = start, end

        class _Out:
            def __init__(self):
                self.audio = np.zeros(2400, dtype=np.float32)
                self.phonemes = "h@l"
                self.tokens = [_Tok("hello", "h@l", 0.1, 0.4), _Tok(" ", None, None, None)]
                self.pred_dur = np.array([3, 2, 1, 1])

        class _FakePipe:
            def __call__(self, text, voice=None, speed=1.0):
                yield _Out()

        monkeypatch.setattr(gen, "_load_kokoro", lambda voice, lang_code="a": _FakePipe())
        csv = tmp_path / "t.csv"
        csv.write_text("text\nhello\n", encoding="utf-8")
        out = tmp_path / "out"
        assert gen.main(["--input", str(csv), "--out-dir", str(out)]) == 0

        rows = [json.loads(line) for line in (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line]
        durs = rows[0]["durations"]
        assert len(durs) == 1  # token without phonemes is skipped
        assert durs[0]["phonemes"] == "h@l"
        assert durs[0]["dur"] == 0.3
        assert durs[0]["start"] == 0.1 and durs[0]["end"] == 0.4
        assert rows[0]["pred_dur"] == [3, 2, 1, 1]
        assert (out / "wavs" / "000001.wav").exists()
    finally:
        sys.path.pop(0)


def test_generate_chunked_offset_append(tmp_path):
    sys.path.insert(0, str(DATA))
    try:
        import generate_kokoro_dataset as gen

        csv = tmp_path / "t.csv"
        csv.write_text("text\na\nb\nc\n", encoding="utf-8")
        out = tmp_path / "out"
        gen.main(["--input", str(csv), "--out-dir", str(out), "--dry-run", "--limit", "2"])
        gen.main([
            "--input", str(csv), "--out-dir", str(out), "--dry-run",
            "--offset", "2", "--limit", "2", "--append",
        ])
        rows = [
            json.loads(line)
            for line in (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [r["id"] for r in rows] == ["000001", "000002", "000003"]
        assert [r["text"] for r in rows] == ["a", "b", "c"]
    finally:
        sys.path.pop(0)


def test_generate_voices_cycle(tmp_path):
    sys.path.insert(0, str(DATA))
    try:
        import generate_kokoro_dataset as gen

        csv = tmp_path / "t.csv"
        csv.write_text("text\na\nb\nc\n", encoding="utf-8")
        out = tmp_path / "out"
        gen.main([
            "--input", str(csv), "--out-dir", str(out), "--dry-run",
            "--voices", "af_heart,am_adam",
        ])
        rows = [
            json.loads(line)
            for line in (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [r["voice"] for r in rows] == ["af_heart", "am_adam", "af_heart"]
    finally:
        sys.path.pop(0)


def test_generate_worker_row(tmp_path):
    import numpy as np

    sys.path.insert(0, str(DATA))
    try:
        import generate_kokoro_dataset as gen

        class _Out:
            audio = np.zeros(2400, dtype=np.float32)
            phonemes = "h@l"
            tokens: list = []
            pred_dur = np.array([4, 4])

        class _Pipe:
            def __call__(self, text, voice=None, speed=1.0):
                yield _Out()

        (tmp_path / "wavs").mkdir()
        gen._WORKER.update(
            pipe=_Pipe(), out_dir=tmp_path, sample_rate=24000, speed=1.0, offset=0, lang_code="a"
        )
        row = gen._worker_generate((1, "hello", "am_adam"))
        assert row["id"] == "000001"
        assert row["voice"] == "am_adam"
        assert row["pred_dur"] == [4, 4]
        assert (tmp_path / "wavs" / "000001.wav").exists()
    finally:
        sys.path.pop(0)


def test_pipeline_dry_run(tmp_path):
    out = tmp_path / "out"
    csv = tmp_path / "text.csv"
    csv.write_text("text\nHello world.\nAnother line.\n", encoding="utf-8")
    r = subprocess.run(
        [
            sys.executable,
            str(DATA / "run_pipeline.py"),
            "--input",
            str(csv),
            "--out-dir",
            str(out),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert (out / "metadata.jsonl").exists()
    assert (out / "alignment.jsonl").exists()
    assert (out / "manifest.jsonl").exists()
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 2
    assert rows[0]["text"]
    # Dry-run produces no audio, so the manifest must not point at fake wavs.
    assert rows[0]["audio_path"] is None
    assert rows[0]["dry_run"] is True


def test_build_manifest_fields(tmp_path):
    meta = tmp_path / "metadata.jsonl"
    row = {
        "id": "000001",
        "text": "Hello.",
        "voice": "af_bella",
        "wav": "wavs/000001.wav",
        "sample_rate": 24000,
        "duration_s": 1.5,
        "phonemes": "h @ l oU",
        "durations": [{"phonemes": "h", "dur": 0.1}],
    }
    meta.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "manifest.jsonl"

    r = subprocess.run(
        [sys.executable, str(DATA / "build_manifest.py"), "--meta", str(meta), "--out", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 1
    m = lines[0]
    for key in ("id", "text", "audio_path", "duration_s", "sample_rate", "voice", "phonemes", "durations"):
        assert key in m
    assert m["id"] == "000001"
    assert m["audio_path"] == "wavs/000001.wav"
    assert m["duration_s"] == 1.5
    assert m["dry_run"] is False

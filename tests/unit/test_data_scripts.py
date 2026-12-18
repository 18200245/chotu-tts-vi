from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scripts" / "data"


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


def test_pipeline_dry_run(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run(
        [
            sys.executable,
            str(DATA / "run_pipeline.py"),
            "--input",
            str(DATA / "text.example.csv"),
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
    assert len(rows) == 5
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

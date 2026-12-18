from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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

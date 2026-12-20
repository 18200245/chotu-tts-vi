from __future__ import annotations

import numpy as np
import pytest

from chotu_tts.cli._cli import RunStats


def test_stats_measures_audio_and_rtf():
    stats = RunStats(mode="quiet", sample_rate=24000)
    chunks = [np.zeros(2400, dtype=np.float32), np.zeros(7200, dtype=np.float32)]
    out = list(stats.wrap(iter(chunks)))
    assert len(out) == 2
    assert stats.n_samples == 9600
    assert stats.audio_s == pytest.approx(0.4)
    assert stats.ttfa_s is not None
    assert stats.total_s >= 0
    assert stats.rtf >= 0


def test_stats_skips_empty_chunks():
    stats = RunStats(mode="quiet", sample_rate=24000)
    out = list(stats.wrap(iter([np.zeros(0, dtype=np.float32), np.ones(240, dtype=np.float32)])))
    assert len(out) == 1
    assert stats.n_chunks == 1


def test_stats_not_polluted_by_slow_consumer():
    """Generation time must not include time the consumer spends playing audio."""
    import time

    stats = RunStats(mode="quiet", sample_rate=24000)
    chunks = [np.zeros(2400, dtype=np.float32) for _ in range(3)]
    for _ in stats.wrap(iter(chunks)):
        time.sleep(0.2)  # simulate blocking playback
    # Generation itself is milliseconds; consumer took ~0.6s.
    assert stats.total_s < 0.5
    assert stats.audio_s == pytest.approx(0.3)


def test_stats_rejects_unknown_mode():
    with pytest.raises(ValueError):
        RunStats(mode="nope")


def test_stats_report_quiet_is_silent(capsys):
    stats = RunStats(mode="quiet")
    list(stats.wrap(iter([np.ones(10, dtype=np.float32)])))
    stats.report()
    assert capsys.readouterr().err == ""


def test_stats_verbose_prints_per_chunk(capsys):
    stats = RunStats(mode="verbose", sample_rate=24000)
    list(stats.wrap(iter([np.ones(240, dtype=np.float32), np.ones(480, dtype=np.float32)])))
    err = capsys.readouterr().err
    assert "[chunk 001]" in err
    assert "[chunk 002]" in err


def test_stats_report_default(capsys):
    stats = RunStats(mode="default", sample_rate=24000, label="synth")
    list(stats.wrap(iter([np.ones(2400, dtype=np.float32)])))
    stats.report()
    err = capsys.readouterr().err
    assert "[stats:synth]" in err
    assert "ttfa=" in err
    assert "rtf=" in err

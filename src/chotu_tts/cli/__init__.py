"""Chotu-TTS: small, fast, streaming text-to-speech."""

from .._version import __version__

from ._cli import main  # noqa: E402

__all__ = ["__version__", "main"]

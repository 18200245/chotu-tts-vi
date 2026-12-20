"""Re-export of the top-level `models` package for the installed wheel.

Model definitions live in the repo-level `models/` package (shared with
training). This module keeps imports stable from inside `cli`.
"""

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

__all__ = ["ChotuV03Predictor", "ChotuV03Vocoder"]

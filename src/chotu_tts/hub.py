from __future__ import annotations

from pathlib import Path
from huggingface_hub import hf_hub_download
from .config import DEFAULT_ONNX_FILE, DEFAULT_PT_FILE, HF_REPO_ID, ONNX_FILES, VERSION


def fetch_file(filename: str, repo_id: str = HF_REPO_ID, revision: str | None = None) -> Path:
    """Download a file from the HF model repo and return its local cached path."""
    path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    return Path(path)


def resolve_onnx_name(choice: str = "int8_mm") -> str:
    if choice in ONNX_FILES:
        return ONNX_FILES[choice]
    # Allow passing an actual filename.
    if choice.endswith(".onnx"):
        return choice
    raise ValueError(f"Unknown ONNX model choice: {choice}. Options: {sorted(ONNX_FILES)}")


def resolve_voice_file(voice: str) -> str:
    name = voice if voice.endswith(".bin") else f"{voice}.bin"
    return f"voices/{name}"


def get_onnx_model_path(choice: str = "int8_mm", repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(resolve_onnx_name(choice), repo_id=repo_id)


def get_pt_model_path(repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(DEFAULT_PT_FILE, repo_id=repo_id)


def get_vocab_path(repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file("vocab.json", repo_id=repo_id)


def get_config_path(repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file("config.json", repo_id=repo_id)


def get_voice_path(voice: str, repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(resolve_voice_file(voice), repo_id=repo_id)


def get_model_version_label() -> str:
    # Hardcoded for now per v0.3 plan.
    return VERSION

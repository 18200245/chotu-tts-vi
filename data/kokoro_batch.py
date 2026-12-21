"""Batched Kokoro TTS wrapper and multi-device dataset generation runner.

Wraps ONE ``kokoro.KModel`` instance per worker process with true batched
inference, length bucketing, CPU / multi-GPU device handling, and async WAV
writes via a background thread pool.
"""
from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import re
from types import SimpleNamespace
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

FRAMES_TO_SAMPLES = 600


def parse_devices(spec: str) -> list[str]:
    """Parse a device specification string into a list of PyTorch device strings."""
    raw = (spec or "auto").strip()
    lower = raw.lower()
    if lower == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        return ["cpu"]
    if lower == "cuda":
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n > 0:
            return [f"cuda:{i}" for i in range(n)]
        return ["cuda:0"]
    devices = [part.strip() for part in raw.split(",") if part.strip()]
    return devices or ["cpu"]


def resolve_dtype(name: str, device: str) -> torch.dtype:
    """Resolve a dtype string ('fp32', 'fp16', 'bf16') for a target device."""
    key = (name or "fp32").strip().lower()
    dev = torch.device(device)
    if key == "fp32":
        return torch.float32
    if key == "fp16":
        if dev.type == "cpu":
            warnings.warn(
                "fp16 requested on CPU; falling back to fp32.",
                RuntimeWarning,
                stacklevel=2,
            )
            return torch.float32
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name!r}. Expected one of 'fp32', 'bf16', 'fp16'.")


def _resolve_asset(path_or_file: str | None, repo_id: str | None = None) -> str | None:
    """Resolve a local file path or download a file from a Hugging Face repo."""
    if not path_or_file:
        return None
    p = Path(path_or_file)
    if p.exists():
        return str(p.resolve())
    if repo_id:
        from huggingface_hub import hf_hub_download

        return str(hf_hub_download(repo_id=repo_id, filename=path_or_file))
    return str(p)


def _split_vi_text(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    for match in re.finditer(r'[.!?…]+(?:["”’)]*)', normalized):
        end = match.end()
        if end < len(normalized) and not normalized[end].isspace():
            continue
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    remainder = normalized[start:].strip()
    if remainder:
        chunks.append(remainder)
    return chunks


class _ViG2PPipeline:
    """Lightweight Vietnamese G2P + voicepack loader backed by vig2p."""

    def __init__(self, repo_id: str | None = None, voicepack: str | None = None) -> None:
        self.repo_id = repo_id
        self.voicepack = voicepack

    def __call__(self, text: str, voice: str | None = None):
        from vig2p import phonemize_text  # type: ignore

        for chunk in _split_vi_text(text):
            ph = str(phonemize_text(chunk)).strip()
            if ph:
                yield SimpleNamespace(phonemes=ph, tokens=None)

    def load_voice(self, voice: str) -> torch.Tensor:
        candidates: list[str] = []
        if self.voicepack:
            vp = Path(self.voicepack)
            if vp.is_dir():
                candidates.append(str(vp / f"{voice}.pt"))
            else:
                candidates.append(self.voicepack)
        else:
            candidates.append(voice if voice.endswith(".pt") else f"{voice}.pt")
            candidates.append(f"voicepacks/{voice}.pt")

        last_err: Exception | None = None
        for cand in candidates:
            try:
                resolved = _resolve_asset(cand, repo_id=self.repo_id)
                if resolved and Path(resolved).exists():
                    try:
                        return torch.load(resolved, map_location="cpu", weights_only=True)
                    except Exception:
                        return torch.load(resolved, map_location="cpu", weights_only=False)
            except Exception as exc:
                last_err = exc
        raise FileNotFoundError(
            f"Could not resolve Vietnamese voicepack for {voice!r} "
            f"(voicepack={self.voicepack!r}, repo_id={self.repo_id!r})"
        ) from last_err


def _build_g2p_pipeline(
    lang_code: str,
    *,
    repo_id: str | None = None,
    voicepack: str | None = None,
) -> Any:
    if (lang_code or "").strip().lower() == "vi":
        return _ViG2PPipeline(repo_id=repo_id, voicepack=voicepack)
    from kokoro import KPipeline  # type: ignore

    return KPipeline(lang_code=lang_code, model=False)


class BatchedKModel:
    """True-batching wrapper around a single ``kokoro.KModel`` instance."""

    def __init__(
        self,
        model: Any,
        device: str = "cpu",
        dtype: str = "fp32",
        repo_id: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = resolve_dtype(dtype, device)
        self.repo_id = repo_id
        self.model = model.to(self.device).eval()
        self.vocab = model.vocab
        self.context_length = model.context_length

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | None = None,
        device: str = "cpu",
        dtype: str = "fp32",
        model_path: str | None = None,
        config_path: str | None = None,
    ) -> "BatchedKModel":
        """Load exactly ONE ``KModel`` instance and wrap it."""
        try:
            from kokoro_vietnamese._kokoro import KModel  # type: ignore
        except ImportError:
            from kokoro import KModel  # type: ignore

        resolved_repo = repo_id or "hexgrad/Kokoro-82M"
        resolved_model = _resolve_asset(model_path, repo_id=repo_id)
        resolved_config = _resolve_asset(config_path, repo_id=repo_id)
        if resolved_model or resolved_config:
            model = KModel(repo_id=resolved_repo, config=resolved_config, model=resolved_model)
            # Re-load custom checkpoint weights safely: upstream KModel.__init__ blindly slices
            # k[7:] in its except block when InstanceNorm affine keys (norm.weight/norm.bias) are
            # absent, which mangles non-'module.' keys and leaves predictor/decoder uninitialized.
            if resolved_model:
                raw = torch.load(resolved_model, map_location="cpu", weights_only=False)
                if isinstance(raw, dict):
                    for key, sd in raw.items():
                        if not (isinstance(sd, dict) and hasattr(model, key)):
                            continue
                        cleaned = {
                            (k[7:] if k.startswith("module.") else k): v for k, v in sd.items()
                        }
                        res = getattr(model, key).load_state_dict(cleaned, strict=False)
                        real_missing = [
                            mk
                            for mk in res.missing_keys
                            if not mk.endswith((".norm.weight", ".norm.bias", "num_batches_tracked"))
                        ]
                        if real_missing:
                            raise RuntimeError(
                                f"Custom Kokoro checkpoint {resolved_model!r} is missing "
                                f"{len(real_missing)} critical keys in '{key}': {real_missing[:5]}"
                            )
        else:
            model = KModel(repo_id=resolved_repo)
        return cls(model, device=device, dtype=dtype, repo_id=resolved_repo)

    def encode_phonemes(self, phonemes: str) -> list[int]:
        """Map phoneme characters through ``self.vocab`` and wrap with BOS/EOS zeros."""
        ids = [tok for ch in phonemes if (tok := self.vocab.get(ch)) is not None]
        seq = [0, *ids, 0]
        assert len(seq) <= self.context_length, (
            f"Phoneme sequence too long: {len(seq)} > {self.context_length}"
        )
        return seq

    def forward_batch(
        self,
        phonemes_list: list[str],
        ref_s_list: list[torch.Tensor],
        speed: float = 1.0,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Synthesize a batch of phoneme strings with matching style vectors.

        Returns a list of ``(wav_cpu_float32, pred_dur_cpu_long)`` tuples.
        """
        if not phonemes_list:
            return []
        if len(phonemes_list) != len(ref_s_list):
            raise ValueError(
                f"phonemes_list ({len(phonemes_list)}) and ref_s_list ({len(ref_s_list)}) "
                "must have the same length."
            )

        encoded = [self.encode_phonemes(p) for p in phonemes_list]
        batch_size = len(encoded)
        lengths = [len(seq) for seq in encoded]
        t_max = max(lengths)

        input_ids = torch.zeros((batch_size, t_max), dtype=torch.long, device=self.device)
        for b, seq in enumerate(encoded):
            input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

        input_lengths = torch.tensor(lengths, dtype=torch.long, device=self.device)
        text_mask = (
            torch.arange(t_max, device=self.device).unsqueeze(0).expand(batch_size, -1)
            >= input_lengths.unsqueeze(1)
        )
        ref_s = torch.stack([r.reshape(256) for r in ref_s_list], dim=0).to(
            device=self.device, dtype=torch.float32
        )

        use_autocast = self.device.type == "cuda" and self.dtype != torch.float32
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=self.dtype)
            if use_autocast
            else contextlib.nullcontext()
        )

        with torch.inference_mode(), autocast_ctx:
            bert_dur = self.model.bert(input_ids, attention_mask=(~text_mask).int())
            d_en = self.model.bert_encoder(bert_dur).transpose(-1, -2)
            s = ref_s[:, 128:]
            d = self.model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            if (
                batch_size > 1
                and isinstance(self.model.predictor.lstm, torch.nn.LSTM)
                and int(input_lengths.min().item()) < t_max
            ):
                cpu_lengths = (
                    input_lengths if input_lengths.device.type == "cpu" else input_lengths.to("cpu")
                )
                packed = torch.nn.utils.rnn.pack_padded_sequence(
                    d, cpu_lengths, batch_first=True, enforce_sorted=False
                )
                self.model.predictor.lstm.flatten_parameters()
                x, _ = self.model.predictor.lstm(packed)
                x, _ = torch.nn.utils.rnn.pad_packed_sequence(
                    x, batch_first=True, total_length=t_max
                )
            else:
                x, _ = self.model.predictor.lstm(d)
            duration = self.model.predictor.duration_proj(x)
            duration = torch.sigmoid(duration).sum(axis=-1) / speed
            pred_dur = torch.round(duration).clamp(min=1).long()
            if pred_dur.ndim == 3:
                pred_dur = pred_dur.squeeze(-1)
            pred_dur = pred_dur.masked_fill(text_mask, 0)

            total_frames = pred_dur.sum(dim=1)
            max_frames = max(1, int(total_frames.max().item()))
            pred_aln_trg = torch.zeros(
                (batch_size, t_max, max_frames), device=self.device, dtype=d.dtype
            )
            arange_t = torch.arange(t_max, device=self.device)
            for b in range(batch_size):
                idx = torch.repeat_interleave(arange_t, pred_dur[b])
                if idx.numel() > 0:
                    pred_aln_trg[b, idx, torch.arange(idx.numel(), device=self.device)] = 1.0

            en = d.transpose(-1, -2) @ pred_aln_trg
            f0_pred, n_pred = self.model.predictor.F0Ntrain(en, s)
            t_en = self.model.text_encoder(input_ids, input_lengths, text_mask)
            aln_for_t_en = pred_aln_trg if t_en.dtype == pred_aln_trg.dtype else pred_aln_trg.to(t_en.dtype)
            asr = t_en @ aln_for_t_en
            # Run iSTFTNet decoder in fp32 to avoid BComplex32 / ComplexHalf CUDA errors under bf16/fp16 autocast.
            dec_ctx = (
                torch.autocast(device_type="cuda", enabled=False)
                if use_autocast
                else contextlib.nullcontext()
            )
            with dec_ctx:
                audio = self.model.decoder(
                    asr.float(), f0_pred.float(), n_pred.float(), ref_s[:, :128].float()
                ).reshape(batch_size, -1)

        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for b in range(batch_size):
            n_frames = int(total_frames[b].item())
            n_tokens = int(input_lengths[b].item())
            wav_b = audio[b, : n_frames * FRAMES_TO_SAMPLES].detach().float().cpu()
            dur_b = pred_dur[b, :n_tokens].detach().cpu()
            outputs.append((wav_b, dur_b))
        return outputs


def bucket_by_length(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    """Sort chunk items by phoneme length ascending and chunk into batches."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not items:
        return []
    ordered = sorted(items, key=lambda item: len(item["phonemes"]))
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]


def g2p_records(
    pipe: Any,
    jobs: list[tuple[int, str, str]],
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Run G2P via a ``KPipeline(model=False)`` and return chunk items for batching."""
    records: list[dict[str, Any]] = []
    for idx, text, voice in jobs:
        sample_id = f"{offset + idx:06d}"
        job_parts: list[dict[str, Any]] = []
        for out in pipe(text, voice=voice):
            ph = getattr(out, "phonemes", None)
            if not ph:
                continue
            job_parts.append(
                {
                    "sample_id": sample_id,
                    "job_idx": idx,
                    "part_idx": len(job_parts),
                    "n_parts": 0,
                    "text": text,
                    "voice": voice,
                    "phonemes": str(ph),
                    "tokens": getattr(out, "tokens", None),
                }
            )
        total = len(job_parts)
        for part in job_parts:
            part["n_parts"] = total
        records.extend(job_parts)
    return records


def _extract_token_durations(tokens: Any) -> list[dict[str, Any]]:
    durs: list[dict[str, Any]] = []
    for tok in tokens or []:
        tok_ph = getattr(tok, "phonemes", None)
        if not tok_ph:
            continue
        start = getattr(tok, "start_ts", None)
        end = getattr(tok, "end_ts", None)
        dur = round(float(end) - float(start), 6) if start is not None and end is not None else None
        durs.append(
            {
                "text": getattr(tok, "text", None),
                "phonemes": tok_ph,
                "dur": dur,
                "start": start,
                "end": end,
            }
        )
    return durs


def build_metadata_row(
    *,
    sample_id: str,
    text: str,
    voice: str,
    lang_code: str,
    speed: float,
    wav_path: Path,
    out_dir: Path,
    sample_rate: int,
    audio_len: int,
    phonemes: list[str] | str | None,
    durations: list[dict[str, Any]] | None,
    pred_dur: list[int] | None,
) -> dict[str, Any]:
    """Build a metadata JSONL row matching ``generate_kokoro_dataset.py`` schema."""
    if isinstance(phonemes, str):
        ph_str = phonemes.strip() or None
    elif phonemes:
        ph_str = " ".join(str(p) for p in phonemes if p).strip() or None
    else:
        ph_str = None

    return {
        "id": sample_id,
        "text": text,
        "voice": voice,
        "lang_code": lang_code,
        "speed": speed,
        "wav": str(wav_path.relative_to(out_dir)).replace("\\", "/"),
        "sample_rate": sample_rate,
        "duration_s": round(float(audio_len / sample_rate), 6),
        "phonemes": ph_str,
        "durations": durations or None,
        "pred_dur": pred_dur or None,
    }


def _select_ref_s(pack: torch.Tensor, phoneme_len: int) -> torch.Tensor:
    """Pick the Kokoro style vector matching a phoneme string length."""
    idx = max(0, min(phoneme_len - 1, pack.shape[0] - 1))
    return pack[idx]


def _write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf  # lazy import

    sf.write(path, audio, sample_rate)


def _process_job_batch(
    jobs: list[tuple[int, str, str]],
    *,
    pipe: Any,
    model: BatchedKModel,
    voice_cache: dict[str, torch.Tensor],
    out_dir: Path,
    lang_code: str,
    sample_rate: int,
    speed: float,
    offset: int,
    batch_size: int,
    io_pool: ThreadPoolExecutor | None,
    pending_futures: list[Future[Any]] | None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run G2P + bucketed batched synthesis for a slice of jobs."""
    records = g2p_records(pipe, jobs, offset=offset)
    if not records:
        return []

    # Pre-resolve style vectors once per unique voice.
    for rec in records:
        v = rec["voice"]
        if v not in voice_cache:
            voice_cache[v] = pipe.load_voice(v)

    buckets = bucket_by_length(records, batch_size)
    partial: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    kpipeline_cls: Any = None

    for batch in buckets:
        ph_list = [item["phonemes"] for item in batch]
        ref_list = [_select_ref_s(voice_cache[item["voice"]], len(item["phonemes"])) for item in batch]
        outputs = model.forward_batch(ph_list, ref_list, speed=speed)

        for item, (wav_t, dur_t) in zip(batch, outputs):
            tks = item.get("tokens")
            if tks is not None:
                if kpipeline_cls is None:
                    from kokoro import KPipeline as kpipeline_cls  # type: ignore
                kpipeline_cls.join_timestamps(tks, dur_t)

            sid = item["sample_id"]
            entry = partial.get(sid)
            if entry is None:
                entry = {
                    "sample_id": sid,
                    "text": item["text"],
                    "voice": item["voice"],
                    "n_parts": item["n_parts"],
                    "parts": {},
                }
                partial[sid] = entry

            entry["parts"][item["part_idx"]] = (
                wav_t.numpy().astype(np.float32, copy=False),
                item["phonemes"],
                _extract_token_durations(tks),
                [int(v) for v in dur_t.reshape(-1).tolist()],
            )

            if len(entry["parts"]) == entry["n_parts"]:
                ordered_parts = [entry["parts"][i] for i in range(entry["n_parts"])]
                audio = np.concatenate([p[0] for p in ordered_parts]).astype(np.float32, copy=False)
                phonemes_all = [p[1] for p in ordered_parts if p[1]]
                durs_all: list[dict[str, Any]] = []
                pred_dur_all: list[int] = []
                for p in ordered_parts:
                    durs_all.extend(p[2])
                    pred_dur_all.extend(p[3])

                wav_path = wav_dir / f"{sid}.wav"
                if io_pool is not None:
                    fut = io_pool.submit(_write_wav, str(wav_path), audio, sample_rate)
                    if pending_futures is not None:
                        pending_futures.append(fut)
                else:
                    _write_wav(str(wav_path), audio, sample_rate)

                row = build_metadata_row(
                    sample_id=sid,
                    text=entry["text"],
                    voice=entry["voice"],
                    lang_code=lang_code,
                    speed=speed,
                    wav_path=wav_path,
                    out_dir=out_dir,
                    sample_rate=sample_rate,
                    audio_len=len(audio),
                    phonemes=phonemes_all,
                    durations=durs_all,
                    pred_dur=pred_dur_all,
                )
                rows.append(row)
                del partial[sid]

                if on_row is not None:
                    on_row(row)
                if on_progress is not None:
                    on_progress(1)

    return rows


# --------------------------------------------------------------------------- #
# Multi-process worker state (one KModel per spawned process).
# --------------------------------------------------------------------------- #
_MP_WORKER: dict[str, Any] = {}


def _mp_worker_init(
    device_queue: Any,
    lang_code: str,
    repo_id: str | None,
    model_path: str | None,
    config_path: str | None,
    voicepack: str | None,
    dtype: str,
    out_dir: str,
    sample_rate: int,
    speed: float,
    offset: int,
    batch_size: int,
    io_workers: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = device_queue.get()
    pipe = _build_g2p_pipeline(lang_code, repo_id=repo_id, voicepack=voicepack)
    model = BatchedKModel.from_pretrained(
        repo_id=repo_id,
        device=device,
        dtype=dtype,
        model_path=model_path,
        config_path=config_path,
    )
    io_pool = ThreadPoolExecutor(max_workers=io_workers) if io_workers > 0 else None
    _MP_WORKER.update(
        pipe=pipe,
        model=model,
        voice_cache={},
        out_dir=Path(out_dir),
        lang_code=lang_code,
        sample_rate=sample_rate,
        speed=speed,
        offset=offset,
        batch_size=batch_size,
        io_pool=io_pool,
    )


def _mp_run_job_batch(job_batch: list[tuple[int, str, str]]) -> list[dict[str, Any]]:
    io_pool: ThreadPoolExecutor | None = _MP_WORKER["io_pool"]
    futures: list[Future[Any]] | None = [] if io_pool is not None else None
    rows = _process_job_batch(
        job_batch,
        pipe=_MP_WORKER["pipe"],
        model=_MP_WORKER["model"],
        voice_cache=_MP_WORKER["voice_cache"],
        out_dir=_MP_WORKER["out_dir"],
        lang_code=_MP_WORKER["lang_code"],
        sample_rate=_MP_WORKER["sample_rate"],
        speed=_MP_WORKER["speed"],
        offset=_MP_WORKER["offset"],
        batch_size=_MP_WORKER["batch_size"],
        io_pool=io_pool,
        pending_futures=futures,
    )
    if futures:
        for fut in futures:
            fut.result()
    return rows


def _resolve_worker_devices(devices: list[str], workers: int) -> list[str]:
    if len(devices) > 1:
        return list(devices)
    dev = devices[0] if devices else "cpu"
    if workers > 1:
        return [dev] * workers
    return [dev]


def run_batched_generation(
    jobs: list[tuple[int, str, str]],
    *,
    out_dir: Path | str,
    lang_code: str = "a",
    sample_rate: int = 24000,
    speed: float = 1.0,
    offset: int = 0,
    batch_size: int = 8,
    devices: list[str] | None = None,
    dtype: str = "fp32",
    io_workers: int = 2,
    workers: int = 1,
    repo_id: str | None = None,
    model_path: str | None = None,
    config_path: str | None = None,
    voicepack: str | None = None,
    on_progress: Callable[[int], None] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run batched Kokoro dataset generation across one or more worker processes."""
    if not jobs:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    out_path = Path(out_dir)
    (out_path / "wavs").mkdir(parents=True, exist_ok=True)
    resolved_devices = devices if devices is not None else parse_devices("auto")
    worker_devices = _resolve_worker_devices(resolved_devices, workers)

    # Single worker process: run directly in-process for fast startup and zero pickle overhead.
    if len(worker_devices) == 1:
        device = worker_devices[0]
        pipe = _build_g2p_pipeline(lang_code, repo_id=repo_id, voicepack=voicepack)
        model = BatchedKModel.from_pretrained(
            repo_id=repo_id,
            device=device,
            dtype=dtype,
            model_path=model_path,
            config_path=config_path,
        )
        voice_cache: dict[str, torch.Tensor] = {}

        if io_workers > 0:
            with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
                futures: list[Future[Any]] = []
                rows = _process_job_batch(
                    jobs,
                    pipe=pipe,
                    model=model,
                    voice_cache=voice_cache,
                    out_dir=out_path,
                    lang_code=lang_code,
                    sample_rate=sample_rate,
                    speed=speed,
                    offset=offset,
                    batch_size=batch_size,
                    io_pool=io_pool,
                    pending_futures=futures,
                    on_row=on_row,
                    on_progress=on_progress,
                )
                for fut in futures:
                    fut.result()
                return rows
        return _process_job_batch(
            jobs,
            pipe=pipe,
            model=model,
            voice_cache=voice_cache,
            out_dir=out_path,
            lang_code=lang_code,
            sample_rate=sample_rate,
            speed=speed,
            offset=offset,
            batch_size=batch_size,
            io_pool=None,
            pending_futures=None,
            on_row=on_row,
            on_progress=on_progress,
        )

    # Multi-process mode: one KModel per spawned process, streaming completed batches live.
    ctx = mp.get_context("spawn")
    device_queue = ctx.Queue()
    for dev in worker_devices:
        device_queue.put(dev)

    ordered_jobs = sorted(jobs, key=lambda job: len(job[1]))
    job_batches = [ordered_jobs[i : i + batch_size] for i in range(0, len(ordered_jobs), batch_size)]
    all_rows: list[dict[str, Any]] = []
    with ctx.Pool(
        processes=len(worker_devices),
        initializer=_mp_worker_init,
        initargs=(
            device_queue,
            lang_code,
            repo_id,
            model_path,
            config_path,
            voicepack,
            dtype,
            str(out_path.resolve()),
            sample_rate,
            speed,
            offset,
            batch_size,
            io_workers,
        ),
    ) as pool:
        for batch_rows in pool.imap_unordered(_mp_run_job_batch, job_batches):
            for row in batch_rows:
                all_rows.append(row)
                if on_row is not None:
                    on_row(row)
            if batch_rows and on_progress is not None:
                on_progress(len(batch_rows))

    return all_rows

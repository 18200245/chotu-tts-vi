from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np

try:
    import torch
except Exception as exc:  # pragma: no cover - only when torch is not installed
    raise RuntimeError(
        "PyTorch is required for the PyTorch backend. Install with `pip install chotu-tts[torch]`."
    ) from exc

from .base import Backend
from chotu_tts.cli.hub import get_vocab_path, get_voice_path
from chotu_tts.cli.models import ChotuV03Predictor, ChotuV03Vocoder
from chotu_tts.cli.textnorm import text_to_phoneme_ids
from chotu_tts.cli.voices import load_voice


class TorchBackend(Backend):
    """PyTorch backend for Chotu-TTS v0.3 (predictor + DSP neural vocoder)."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        sample_rate: int = 24000,
        num_threads: int | None = None,
        vocab_path: str | None = None,
    ):
        self.model_path = str(model_path)
        self.device = torch.device(device)
        self.sample_rate = sample_rate
        if self.device.type == "cpu":
            torch.set_num_threads(2 if num_threads is None else int(num_threads))
        self.num_threads = torch.get_num_threads()

        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.predictor = ChotuV03Predictor(ckpt["predictor_config"])
        self.vocoder = ChotuV03Vocoder(ckpt["vocoder_config"])
        pred_sd = ckpt.get("pred_state_dict") or ckpt.get("predictor_state_dict")
        self.predictor.load_state_dict(pred_sd, strict=True)
        self.vocoder.load_state_dict(ckpt["vocoder_state_dict"], strict=True)
        self.predictor.to(self.device).eval()
        self.vocoder.to(self.device).eval()

        self.voices = list(ckpt.get("voices", []))
        self.voice_dim = int(self.predictor.voice_dim)
        self.vocab_path = vocab_path or get_vocab_path()

    # -- helpers -----------------------------------------------------------
    def _prepare(self, text: str, voice: str, kwargs: dict) -> tuple[list[int], torch.Tensor]:
        voice_path = kwargs.get("voice_path") or get_voice_path(voice)
        ids = text_to_phoneme_ids(text, self.vocab_path, voice, lang=kwargs.get("lang"))
        voice_vec = torch.from_numpy(load_voice(voice_path, dim=self.voice_dim)).to(
            self.device, dtype=torch.float32
        )
        return ids, voice_vec

    @staticmethod
    def _zeros_kv(loops: int, heads: int, window: int, head_dim: int, device) -> torch.Tensor:
        return torch.zeros((loops, 2, 1, heads, window, head_dim), device=device, dtype=torch.float32)

    # -- public API --------------------------------------------------------
    def synthesize(self, text: str, voice: str, **kwargs) -> np.ndarray:
        ids, voice_vec = self._prepare(text, voice, kwargs)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        enc_dim = self.predictor.enc_dim

        with torch.inference_mode():
            _, lf0, voi, mcep, bap, lat, energy = self.predictor.infer_from_voice(ids_t, voice_vec)
            dec_spk = voice_vec[:, enc_dim:]
            wav = self.vocoder(lf0, voi, mcep, bap, lat, energy, dec_spk)
        return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def stream(self, text: str, voice: str, **kwargs) -> Iterable[np.ndarray]:
        chunk_size = int(kwargs.get("chunk_size", 8))
        lookahead = int(kwargs.get("lookahead", 8))
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if lookahead < 0:
            raise ValueError("lookahead must be >= 0")

        ids, voice_vec = self._prepare(text, voice, kwargs)
        yield from self._stream_ids(ids, voice_vec, chunk_size=chunk_size, lookahead=lookahead)

    # -- streaming ---------------------------------------------------------
    def _stream_ids(
        self, ids: list[int], voice_vec: torch.Tensor, chunk_size: int = 8, lookahead: int = 8
    ) -> Iterator[np.ndarray]:
        p = self.predictor
        voc = self.vocoder
        dev = self.device
        enc_dim = p.enc_dim
        enc_spk = voice_vec[:, :enc_dim].unsqueeze(1)
        dec_spk = voice_vec[:, enc_dim:]

        enc_kv = self._zeros_kv(p.enc_loops, p.enc_heads, p.enc_window, p.enc_dim // p.enc_heads, dev)
        dec_kv = self._zeros_kv(p.dec_loops, p.dec_heads, p.dec_window, p.dec_dim // p.dec_heads, dev)
        enc_pos = torch.zeros((1,), device=dev, dtype=torch.int64)
        dec_pos = torch.zeros((1,), device=dev, dtype=torch.int64)
        stem_buf, conv_buf, phase_state, ola_tail, noise_pos = voc.init_states(1, device=dev)
        dec_film = p._film_from_voice(dec_spk)
        dec_bias = p.dec_spk_proj(dec_spk).unsqueeze(1)

        n = len(ids)
        pos = 0
        c_len_buf = torch.empty((1,), device=dev, dtype=torch.int64)
        commit_buf = torch.empty((1,), device=dev, dtype=torch.int64)
        with torch.inference_mode():
            while pos < n:
                c_len = min(chunk_size, n - pos)
                win = ids[pos : min(n, pos + c_len + lookahead)]
                chunk = torch.tensor([win], dtype=torch.long, device=dev)
                c_len_buf[0] = c_len

                # 1. Phoneme encoder
                x_enc = p.emb(chunk) + enc_spk
                enc_chunk, enc_kv, enc_pos = p.encoder.forward_step(
                    x_enc, enc_kv, enc_pos, commit_len=c_len_buf, film=None
                )
                log_dur = p.dur_head(enc_chunk).squeeze(-1)

                # 2. Duration -> frame expansion
                durs_all = torch.clamp(
                    torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5))), min=1.0
                ).to(torch.int64)
                ends = torch.cumsum(durs_all, dim=0)
                starts = ends - durs_all
                t_all = int(ends[-1])
                t_commit = int(ends[c_len - 1])

                frame_idx = torch.arange(t_all, device=dev, dtype=torch.int64)
                phoneme_idx = torch.repeat_interleave(
                    torch.arange(durs_all.shape[0], device=dev, dtype=torch.int64), durs_all
                )
                exp_enc = enc_chunk[:, phoneme_idx, :]
                dur_f = durs_all[phoneme_idx].to(torch.float32)
                j_within = (frame_idx - starts[phoneme_idx]).to(torch.float32)
                frac = torch.where(
                    dur_f > 1.0,
                    j_within / torch.clamp(dur_f - 1.0, min=1.0),
                    torch.full_like(dur_f, 0.5),
                )
                pos_start = torch.clamp(j_within, max=10.0) / 10.0
                pos_end = torch.clamp(dur_f - 1.0 - j_within, max=10.0) / 10.0
                log_dur_f = torch.log(dur_f)
                t_abs = frame_idx.to(torch.float32) + dec_pos[0].to(torch.float32)
                stream_pos = torch.tanh(t_abs / 300.0)
                pos_feats = torch.stack(
                    [frac, frac * frac, pos_start, pos_end, log_dur_f, stream_pos], dim=-1
                ).unsqueeze(0)

                # 3. Frame decoder
                h_dec = p.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_bias
                commit_buf[0] = t_commit
                h_dec, dec_kv, dec_pos = p.decoder.forward_step(
                    h_dec, dec_kv, dec_pos, commit_len=commit_buf, film=dec_film
                )
                out = p.out_head(h_dec)
                log_f0, voi, mcep, bap, lat, energy = p._split_outputs(out)

                # 4. Vocoder (1-frame lookahead halo)
                feat80 = torch.cat(
                    [
                        ((log_f0 - 5.2) * 2.5).unsqueeze(-1),
                        torch.clamp(voi, 0.0, 1.0).unsqueeze(-1),
                        mcep * 0.25,
                        bap,
                        lat,
                        energy.unsqueeze(-1),
                    ],
                    dim=-1,
                ).transpose(1, 2)
                feat80_pad = torch.nn.functional.pad(feat80, (0, 1), mode="constant", value=0.0)
                next_x80 = feat80_pad[:, :, t_commit : t_commit + 1]

                audio, stem_buf, conv_buf, phase_state, ola_tail, noise_pos = voc.forward_stream(
                    log_f0[:, :t_commit],
                    voi[:, :t_commit],
                    mcep[:, :t_commit, :],
                    bap[:, :t_commit, :],
                    lat[:, :t_commit, :],
                    energy[:, :t_commit],
                    dec_spk,
                    stem_buf,
                    conv_buf,
                    phase_state,
                    ola_tail,
                    noise_pos,
                    next_x80,
                )
                chunk_audio = audio.reshape(-1).detach().cpu().numpy().astype(np.float32)
                pos += c_len
                if chunk_audio.size:
                    yield chunk_audio

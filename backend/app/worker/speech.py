"""Ses dosyalarını tek GPU worker içinde yerel olarak yazıya döker."""

import ctypes
import gc
import logging
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

from ..config import get_settings
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from .vision import _free_cuda

log = logging.getLogger("visroom.worker.speech")


def resolve_whisper_runtime(device: str, compute_type: str, cuda_available: bool) -> tuple[str, str]:
    if device == "auto":
        device = "cuda" if cuda_available else "cpu"
    if compute_type == "auto":
        compute_type = "int8_float16" if device == "cuda" else "int8"
    return device, compute_type


def _preload_cuda_libs() -> None:
    """CTranslate2, cuBLAS 12 ve cuDNN 9 kitaplıklarını bulabilsin."""
    if not sys.platform.startswith("linux"):
        return
    for name in ("cublas", "cudnn"):
        try:
            package = import_module(f"nvidia.{name}")
            for root in package.__path__:
                for lib in (Path(root) / "lib").glob(f"lib{name}*.so*"):
                    try:
                        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        continue
        except (ImportError, OSError):
            continue


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _decode_audio(audio_path: str) -> np.ndarray:
    """Whisper'a doğrudan verilecek 16 kHz tek kanallı PCM örneklerini çöz."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-threads", "0", "-i", audio_path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("ses dosyası çözülemedi")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe_audio(audio_path: str, initial_prompt: str | None = None) -> str:
    if not Path(audio_path).is_file():
        raise FileNotFoundError(audio_path)
    audio = _decode_audio(audio_path)
    if audio.size == 0:
        return ""

    s = get_settings()
    with gpu_lock():
        device, compute_type = resolve_whisper_runtime(s.whisper_device, s.whisper_compute_type, _cuda_available())
        download_root = Path(s.whisper_download_root)
        download_root.mkdir(parents=True, exist_ok=True)
        if device == "cuda":
            unload_ollama_if_loaded(s.ollama_url)
            _preload_cuda_libs()

        from faster_whisper import WhisperModel

        def _run(dev: str, ctype: str) -> str:
            model = None
            options = dict(device=dev, compute_type=ctype, download_root=str(download_root))
            try:
                try:
                    model = WhisperModel(s.whisper_model, local_files_only=True, **options)
                except (OSError, ValueError):
                    model = WhisperModel(s.whisper_model, local_files_only=False, **options)
                segments, _ = model.transcribe(
                    audio, language=s.whisper_language, beam_size=s.whisper_beam_size, vad_filter=True,
                    condition_on_previous_text=False, initial_prompt=initial_prompt or None,
                )
                # Bölümler üretildikçe işlenir. Kilidi bırakmadan önce tamamını tüket.
                return " ".join(seg.text.strip() for seg in segments if seg.text.strip())
            finally:
                del model
                gc.collect()
                _free_cuda()

        try:
            return _run(device, compute_type)
        except RuntimeError:
            if s.whisper_device != "auto" or device != "cuda":
                raise
            log.warning("Whisper CUDA üzerinde çalışamadı, CPU ile yeniden deneniyor")
        return _run("cpu", "int8")

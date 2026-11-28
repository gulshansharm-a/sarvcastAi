"""Indic-Transcribe Core (8-bit local checkpoint) endpoint decoder.

The LiveKit stream still supplies low-latency draft partials from SraVaani, but
every finished user turn is decoded here with Indic-Transcribe Core and the
corrected text is what reaches the LLM.
"""

from __future__ import annotations

import sys
import threading
import time
import warnings

import numpy as np
import torch

MODEL_DIR = "/root/llmExp/models/indic-transcribe-core-8bit"
ALLOWED_CODES = ("en", "hi", "te", "ta", "mr", "gu", "kn")

warnings.filterwarnings("ignore", message="MatMul8bitLt.*")
warnings.filterwarnings("ignore", message="identified .*one of this model's weakest classes.*")

sys.path.insert(0, MODEL_DIR)
from indic_transcribe import IndicTranscribe  # noqa: E402


class IndicTranscribeEngine:
    """One GPU-loaded Core model, serialised across LiveKit sessions."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        started = time.perf_counter()
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.asr = IndicTranscribe.from_pretrained(
            MODEL_DIR, device=self.device, dtype=dtype, max_seconds=45.0
        )
        self.load_seconds = time.perf_counter() - started
        self._lock = threading.Lock()
        self.warm()
        print(
            f"Indic-Transcribe Core ready in {self.load_seconds:.2f}s "
            f"(device={self.device}, dtype={dtype})",
            flush=True,
        )

    def warm(self):
        """Warm the encoder/decoder for every task token we may use."""
        silence = np.zeros(16000, dtype=np.float32)
        with self._lock:
            for code in ALLOWED_CODES:
                try:
                    self.asr(silence, lang=code, max_new_tokens=16)
                except Exception as exc:
                    print(f"Indic warmup {code}: {exc}", flush=True)
        return True

    def transcribe(self, pcm, lang_code: str | None = None):
        """Return (text, detected_code, elapsed_ms, lid_confidence).

        A supplied language is always used as-is. When it is absent, Core's own
        LID runs; weak top-1 scores are reported as an empty code so the caller
        never locks the conversation to the wrong script.
        """
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return "", "", 0, 0.0
        if lang_code is not None and lang_code not in ALLOWED_CODES:
            lang_code = None
        started = time.perf_counter()
        with self._lock:
            if lang_code:
                text = self.asr(audio, lang=lang_code)
                detected, confidence = lang_code, 1.0
            else:
                text, lid = self.asr.transcribe(
                    audio,
                    lang=None,
                    return_lid=True,
                    allowed_langs=list(ALLOWED_CODES),
                )
                topk = (lid or {}).get("topk") or []
                confidence = float(topk[0][1]) if topk else 0.0
                detected = (lid or {}).get("lang", "")
                # Core LID is strong for Indic speech but confused by short
                # English clips. Never lock a session on a weak top-1.
                if confidence < 0.75:
                    detected = ""
        ms = int((time.perf_counter() - started) * 1000)
        return str(text or "").strip(), detected, ms, confidence

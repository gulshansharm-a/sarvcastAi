"""Vaani-LID_v0: detect the spoken language before handing audio to STT/LLM.

The model card's custom code needs two training-only imports and an older
transformers loader, so we load the local copy in vaani_lid_model.py directly.
"""

import importlib.util
import sys
import threading
import types

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, WhisperFeatureExtractor

LID_DIR = "/root/llmExp/models/vaani-lid-v0"
WHISPER_DIR = "/root/llmExp/models/whisper-large-v3-turbo"
MODEL_FILE = "/root/llmExp/vaani_lid_model.py"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HINDI_DIALECTS = {
    "Hindi", "Khariboli", "Haryanvi", "Bhojpuri", "Marwari", "Rajasthani",
    "Malvani", "Magahi", "Bajjika", "Angika", "Sadri", "Khortha", "Kumaoni",
    "Garhwali", "Chhattisgarhi", "Surjapuri", "Halbi", "Konkani", "Urdu",
    "Maithili", "Nepali",
}

LANG_MAP = {name: "Hindi" for name in HINDI_DIALECTS}
for _name in ("English", "Gujarati", "Telugu", "Tamil", "Marathi", "Kannada"):
    LANG_MAP[_name] = _name

_MODEL = None
_FE = None
_LOCK = threading.Lock()


def _stub_optional_imports():
    pml = types.ModuleType("pytorch_metric_learning")
    losses = types.ModuleType("pytorch_metric_learning.losses")
    losses.SupConLoss = object
    pml.losses = losses
    sys.modules.setdefault("pytorch_metric_learning", pml)
    sys.modules.setdefault("pytorch_metric_learning.losses", losses)
    sys.modules.setdefault("librosa", types.ModuleType("librosa"))


def _load():
    global _MODEL, _FE
    with _LOCK:
        if _MODEL is not None:
            return _MODEL, _FE
        torch.set_grad_enabled(False)
        _stub_optional_imports()
        spec = importlib.util.spec_from_file_location("vaani_lid_model", MODEL_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["vaani_lid_model"] = mod
        spec.loader.exec_module(mod)

        config = AutoConfig.from_pretrained(LID_DIR, trust_remote_code=True)
        config.whisper_model = WHISPER_DIR
        model = mod.LangClassificationHead(config)
        model.load_state_dict(load_file(LID_DIR + "/model.safetensors"), strict=True)
        model.to(DEVICE, dtype=torch.float16).eval()
        _FE = WhisperFeatureExtractor.from_pretrained(LID_DIR)
        _MODEL = model
        print("Vaani LID ready (kept loaded)", flush=True)
        return _MODEL, _FE


def warm():
    """Load once at startup; safe to call from several threads."""
    _load()
    return True


def detect(audio, sr=16000, max_seconds=10):
    """Return (canonical_lang, confidence, raw_label) for up to 10 s of audio."""
    wav = np.asarray(audio if audio is not None else [], dtype=np.float32).reshape(-1)
    if sr != 16000:
        # Callers in this app already produce 16 kHz PCM; keep a simple guard.
        target = int(len(wav) * 16000 / sr)
        wav = np.interp(np.linspace(0, len(wav), target, endpoint=False), np.arange(len(wav)), wav).astype(np.float32)
    wav = wav[:16000 * max_seconds]
    if wav.size < 1600:
        return "", 0.0, ""
    model, fe = _load()
    inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
    features = inputs["input_features"].to(DEVICE, dtype=torch.float16)
    with torch.inference_mode():
        logits = model(features).logits
        probs = torch.softmax(logits.float(), dim=-1)[0]
    top = torch.topk(probs, 3)
    idx = int(top.indices[0])
    labels = model.config.id2label
    raw = labels.get(str(idx), labels.get(idx, ""))
    confidence = float(top.values[0])
    return LANG_MAP.get(raw, ""), confidence, raw

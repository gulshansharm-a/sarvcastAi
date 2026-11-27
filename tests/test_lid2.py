import importlib.util
import sys
import time
import types
import wave

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, WhisperFeatureExtractor

pml = types.ModuleType("pytorch_metric_learning")
pml_losses = types.ModuleType("pytorch_metric_learning.losses")
pml_losses.SupConLoss = object
pml.losses = pml_losses
sys.modules["pytorch_metric_learning"] = pml
sys.modules["pytorch_metric_learning.losses"] = pml_losses
sys.modules["librosa"] = types.ModuleType("librosa")

DIR = "/root/llmExp/models/vaani-lid-v0"
spec = importlib.util.spec_from_file_location("vaani_lid_model", "/root/llmExp/vaani_lid_model.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["vaani_lid_model"] = mod
spec.loader.exec_module(mod)

t0 = time.perf_counter()
config = AutoConfig.from_pretrained(DIR, trust_remote_code=True)
config.whisper_model = "/root/llmExp/models/whisper-large-v3-turbo"
model = mod.LangClassificationHead(config)
sd = load_file(DIR + "/model.safetensors")
missing, unexpected = model.load_state_dict(sd, strict=False)
print("load ms", int((time.perf_counter() - t0) * 1000), "missing", len(missing), "unexpected", len(unexpected), flush=True)
print("sample missing", missing[:3], flush=True)
model.to("cuda", dtype=torch.float16).eval()
fe = WhisperFeatureExtractor.from_pretrained(DIR)

with wave.open("/root/llmExp/test_hi.wav", "rb") as wf:
    wav = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
wav = wav[:16000 * 10]
inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
features = inputs["input_features"].to("cuda", dtype=torch.float16)
with torch.inference_mode():
    t0 = time.perf_counter()
    logits = model(features).logits
    probs = torch.softmax(logits.float(), dim=-1)[0]
    top = torch.topk(probs, 5)
print("infer ms", int((time.perf_counter() - t0) * 1000), flush=True)
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {config.id2label.get(str(i), config.id2label.get(i))}: {p:.3f}")
print("gpu mem", torch.cuda.memory_allocated() / 1e9, flush=True)

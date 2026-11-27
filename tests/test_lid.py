import sys
import time
import types
import wave

import numpy as np
import torch
from transformers import AutoModel, WhisperFeatureExtractor

# The model card imports this optional training-only dependency.
pml = types.ModuleType("pytorch_metric_learning")
pml_losses = types.ModuleType("pytorch_metric_learning.losses")
pml_losses.SupConLoss = object
pml.losses = pml_losses
sys.modules["pytorch_metric_learning"] = pml
sys.modules["pytorch_metric_learning.losses"] = pml_losses
sys.modules["librosa"] = types.ModuleType("librosa")

DIR = "/root/llmExp/models/vaani-lid-v0"
t0 = time.perf_counter()
model = AutoModel.from_pretrained(DIR, trust_remote_code=True, torch_dtype=torch.float16).to("cuda").eval()
fe = WhisperFeatureExtractor.from_pretrained(DIR)
print("load ms", int((time.perf_counter() - t0) * 1000), flush=True)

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
id2label = model.config.id2label
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {id2label[str(i)]}: {p:.3f}")
print("gpu mem", torch.cuda.memory_allocated() / 1e9, flush=True)

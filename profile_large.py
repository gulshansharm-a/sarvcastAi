
import sys
import time
import torch
sys.path.insert(0, "/root/llmExp")
from gemma_llm import LargeGemma

started = time.perf_counter()
model = LargeGemma()
print(f"LOAD_TOTAL {time.perf_counter() - started:.2f}s", flush=True)
for prompt in [
    "सर, मुझे 2BHK फ्लैट चाहिए। बजट 80 लाख है। बस यही requirements हैं।",
    "Hi, I want a two-bedroom apartment around 100000 dollars. That is all.",
]:
    t0 = time.perf_counter()
    answer = model.generate(prompt)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"GEN {elapsed:.2f}s tokens={model.last_tokens} answer={answer!r}", flush=True)
model.unload()

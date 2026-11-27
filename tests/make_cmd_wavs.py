import base64
import io
import wave

import numpy as np
import sys

sys.path.insert(0, "/root/llmExp")
from maya_tts import MayaTTSClient

OUT = [
    ("/root/llmExp/test_cmd_hi.wav", "भाषा बदलो हिंदी", "hi"),
    ("/root/llmExp/test_cmd_gu.wav", "ભાષા બદલો ગુજરાતી", "gu"),
]

client = MayaTTSClient()
for path, text, lang in OUT:
    wav = base64.b64decode(client.speak(text, lang))
    with wave.open(io.BytesIO(wav), "rb") as src:
        rate = src.getframerate()
        pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(np.float32)
    n = int(len(pcm) * 16000 / rate)
    x = np.linspace(0, len(pcm) - 1, n, endpoint=False)
    resampled = np.interp(x, np.arange(len(pcm)), pcm).astype("<i2")
    with wave.open(path, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(16000)
        dst.writeframes(resampled.tobytes())
    print(path, n / 16000, "s", flush=True)

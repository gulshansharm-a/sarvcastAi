import asyncio
import json
import time
import wave

import aiohttp
import numpy as np

WAV = "/root/llmExp/test_hi.wav"


async def main():
    with wave.open(WAV, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    print(f"audio {len(pcm)/16000:.2f}s", flush=True)
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            for i in range(0, len(pcm), 512):
                await ws.send_bytes(pcm[i:i + 512].tobytes())
                await asyncio.sleep(0.032)
            quiet_at = time.perf_counter()
            for _ in range(90):
                await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
                await asyncio.sleep(0.032)
            deadline = time.perf_counter() + 30
            while time.perf_counter() < deadline:
                msg = await ws.receive(timeout=30)
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                d = json.loads(msg.data)
                if d.get("type") == "llm":
                    print("LLM:", d.get("state"), flush=True)
                    if d.get("text"):
                        print("ANSWER:", d["text"], flush=True)
                        print(f"silence -> answer: {int((time.perf_counter()-quiet_at)*1000)}ms", flush=True)
                        continue
                elif d.get("type") == "timing":
                    print("TIMING:", d, flush=True)
                    break
                elif d.get("type") == "final":
                    print("FINAL:", d.get("text"), flush=True)


asyncio.run(main())

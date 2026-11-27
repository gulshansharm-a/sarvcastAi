import asyncio
import json
import wave

import aiohttp
import numpy as np

STEPS = [
    ("/root/llmExp/test_hi.wav", "Hindi (first 10s detect)"),
    ("/root/llmExp/test_en.wav", "English without command -> must stay Hindi"),
    ("/root/llmExp/test_cmd_en.wav", "Explicit: change language to English"),
    ("/root/llmExp/test_en.wav", "English after change"),
]


async def main():
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            await ws.send_str("session")
            bucket = {"lang": [], "text": ""}
            done = asyncio.Event()

            async def recv():
                while not done.is_set():
                    msg = await ws.receive(timeout=20)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    d = json.loads(msg.data)
                    if d.get("type") == "lang":
                        bucket["lang"].append(d.get("lang"))
                    elif d.get("type") == "llm" and d.get("text"):
                        bucket["text"] += d["text"]

            task = asyncio.create_task(recv())
            for path, label in STEPS:
                bucket["lang"], bucket["text"] = [], ""
                with wave.open(path, "rb") as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
                for i in range(0, len(pcm), 512):
                    await ws.send_bytes(pcm[i:i + 512].tobytes())
                    await asyncio.sleep(0.032)
                for _ in range(90):
                    await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
                    await asyncio.sleep(0.032)
                await asyncio.sleep(1)
                print(f"{label}\n  lang events: {bucket['lang']}\n  text: {bucket['text'][:140]}", flush=True)
            done.set()


asyncio.run(main())

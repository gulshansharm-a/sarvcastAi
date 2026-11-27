import asyncio
import json
import wave

import aiohttp
import numpy as np

STEPS = [
    ("/root/llmExp/test_hi.wav", "Hindi first turn"),
    ("/root/llmExp/test_en.wav", "English WITHOUT command (should stay Hindi)"),
    ("/root/llmExp/test_en.wav", "English WITH command (generated below is replaced at runtime)"),
]


async def speak(ws, path, label):
    with wave.open(path, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    print("---", label, flush=True)
    for i in range(0, len(pcm), 512):
        await ws.send_bytes(pcm[i:i + 512].tobytes())
        await asyncio.sleep(0.032)
    for _ in range(90):
        await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
        await asyncio.sleep(0.032)
    await asyncio.sleep(1)


async def main():
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            await ws.send_str("session")
            done = asyncio.Event()

            async def recv():
                while not done.is_set():
                    msg = await ws.receive(timeout=20)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    d = json.loads(msg.data)
                    if d.get("type") in ("lang", "timing"):
                        print(d, flush=True)
                    elif d.get("type") == "llm" and d.get("text"):
                        print("TEXT:", d["text"][:80], flush=True)

            task = asyncio.create_task(recv())
            await speak(ws, STEPS[0][0], STEPS[0][1])
            await speak(ws, STEPS[1][0], STEPS[1][1])
            # Explicit command audio generated separately.
            await speak(ws, "/root/llmExp/test_cmd_en.wav", STEPS[2][1])
            await speak(ws, "/root/llmExp/test_en.wav", "English after change")
            done.set()


asyncio.run(main())

import asyncio
import json
import wave

import aiohttp
import numpy as np

WAV = "/root/llmExp/test_hi.wav"


async def main():
    with wave.open(WAV, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            done = asyncio.Event()

            async def recv():
                while not done.is_set():
                    msg = await ws.receive(timeout=20)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    d = json.loads(msg.data)
                    if d.get("type") in ("lang", "turn_start", "timing"):
                        print(d, flush=True)

            task = asyncio.create_task(recv())
            for i in range(0, len(pcm), 512):
                await ws.send_bytes(pcm[i:i + 512].tobytes())
                await asyncio.sleep(0.032)
            for _ in range(90):
                await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
                await asyncio.sleep(0.032)
            await asyncio.sleep(2)
            done.set()


asyncio.run(main())

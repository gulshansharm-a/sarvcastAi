import asyncio
import json
import wave

import aiohttp
import numpy as np


async def send(ws, path):
    with wave.open(path, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    for i in range(0, len(pcm), 512):
        await ws.send_bytes(pcm[i:i + 512].tobytes())
        await asyncio.sleep(0.032)
    for _ in range(90):
        await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
        await asyncio.sleep(0.032)
    await asyncio.sleep(1)


async def main():
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect("http://127.0.0.1:8000/ws") as ws:
            await ws.send_str("session")

            async def recv():
                while True:
                    msg = await ws.receive(timeout=20)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    d = json.loads(msg.data)
                    if d.get("type") in ("final", "partial", "lang"):
                        print(d.get("type"), repr(d.get("text", d.get("lang", ""))), flush=True)

            task = asyncio.create_task(recv())
            print("--- hindi lock", flush=True)
            await send(ws, "/root/llmExp/test_hi.wav")
            print("--- command", flush=True)
            await send(ws, "/root/llmExp/test_cmd_en.wav")
            await asyncio.sleep(4)


asyncio.run(main())

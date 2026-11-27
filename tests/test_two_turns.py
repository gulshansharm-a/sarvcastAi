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

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            for turn in (1, 2):
                turns = {"n": 0, "text": "", "started": False}
                done = asyncio.Event()

                async def receive():
                    while not done.is_set():
                        msg = await ws.receive(timeout=20)
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            break
                        d = json.loads(msg.data)
                        if d.get("type") == "turn_start":
                            turns["started"] = True
                        elif d.get("type") == "llm" and d.get("text"):
                            turns["text"] += d["text"]
                        elif d.get("type") == "timing":
                            turns["n"] += 1
                            print(f"TURN {turn} timing: {d}", flush=True)
                            print(f"TURN {turn} answer: {turns['text']}", flush=True)
                            done.set()

                recv = asyncio.create_task(receive())
                for i in range(0, len(pcm), 512):
                    await ws.send_bytes(pcm[i:i + 512].tobytes())
                    await asyncio.sleep(0.032)
                for _ in range(90):
                    await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
                    await asyncio.sleep(0.032)
                try:
                    await asyncio.wait_for(done.wait(), 20)
                except asyncio.TimeoutError:
                    print(f"TURN {turn} TIMEOUT", flush=True)
                recv.cancel()
                print(f"turn_start seen turn {turn}: {turns['started']}", flush=True)


asyncio.run(main())

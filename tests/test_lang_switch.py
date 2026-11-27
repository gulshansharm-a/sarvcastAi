import asyncio
import json
import wave

import aiohttp
import numpy as np

FILES = [
    ("/root/llmExp/test_hi.wav", "Hindi"),
    ("/root/llmExp/test_en.wav", "English"),
    ("/root/llmExp/test_gu.wav", "Gujarati"),
]


async def main():
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            events = []
            done = asyncio.Event()

            async def recv():
                while not done.is_set():
                    msg = await ws.receive(timeout=20)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    d = json.loads(msg.data)
                    if d.get("type") == "lang":
                        events.append(("LANG", d.get("lang"), d.get("raw"), d.get("conf")))
                        print("LANG EVENT:", events[-1], flush=True)
                    elif d.get("type") == "llm" and d.get("append") and d.get("text"):
                        events.append(("TXT", d["text"]))
                        print("TXT:", d["text"], end="", flush=True)
                    elif d.get("type") == "llm" and d.get("text") and not d.get("append"):
                        print("\nFULL:", d["text"], flush=True)
                    elif d.get("type") == "timing":
                        print("TIMING:", d, flush=True)

            task = asyncio.create_task(recv())
            for path, label in FILES:
                with wave.open(path, "rb") as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
                print("--- speaking", label, flush=True)
                for i in range(0, len(pcm), 512):
                    await ws.send_bytes(pcm[i:i + 512].tobytes())
                    await asyncio.sleep(0.032)
                for _ in range(90):
                    await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
                    await asyncio.sleep(0.032)
                await asyncio.sleep(1)
            done.set()


asyncio.run(main())

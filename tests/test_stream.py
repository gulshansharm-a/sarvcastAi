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
    state = {"quiet": None, "done": False}

    async def receiver(ws):
        first_llm = first_audio = last_audio = None
        text = ""
        while not state["done"]:
            msg = await ws.receive(timeout=20)
            if msg.type != aiohttp.WSMsgType.TEXT:
                break
            d = json.loads(msg.data)
            t = state["quiet"]
            if t is None:
                continue
            now = time.perf_counter()
            if d.get("type") == "llm" and d.get("append") and d.get("text"):
                if first_llm is None:
                    first_llm = now
                    print(f"first token: {int((now-t)*1000)}ms", flush=True)
                text += d["text"]
            elif d.get("type") == "tts_chunk":
                if first_audio is None:
                    first_audio = now
                    print(f"first AUDIO: {int((now-t)*1000)}ms", flush=True)
                last_audio = now
            elif d.get("type") == "timing":
                print("TIMING:", d, flush=True)
                break
        print("answer:", text, flush=True)
        print(f"silence -> first token: {int((first_llm-state['quiet'])*1000) if first_llm else '-'}ms", flush=True)
        print(f"silence -> first audio: {int((first_audio-state['quiet'])*1000) if first_audio else '-'}ms", flush=True)
        print(f"silence -> last audio: {int((last_audio-state['quiet'])*1000) if last_audio else '-'}ms", flush=True)

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8000/ws") as ws:
            recv = asyncio.create_task(receiver(ws))
            for i in range(0, len(pcm), 512):
                await ws.send_bytes(pcm[i:i + 512].tobytes())
                await asyncio.sleep(0.032)
            state["quiet"] = time.perf_counter()
            for _ in range(120):
                await ws.send_bytes(np.zeros(512, dtype="<i2").tobytes())
                await asyncio.sleep(0.032)
            try:
                await asyncio.wait_for(recv, 20)
            except asyncio.TimeoutError:
                state["done"] = True


asyncio.run(main())

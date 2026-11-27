import asyncio
import json
import time
import wave

import numpy as np
from livekit import api, rtc

API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
ROOM = "sra-voice-" + str(int(time.time()))
STEPS = [
    ("/root/llmExp/test_hi.wav", "Hindi first turn", ["Hindi"], {"stt": "Hindi", "tts": "Hindi"}, True),
    ("/root/llmExp/test_en.wav", "English speech, no command", [], {"stt": "Hindi", "tts": "Hindi"}, False),
    ("/root/llmExp/test_cmd_en.wav", "command: English", ["English"], {"stt": "English", "tts": "English"}, True),
    ("/root/llmExp/test_en.wav", "English after change", [], {"stt": "English", "tts": "English"}, True),
    ("/root/llmExp/test_cmd_hi.wav", "command: Hindi", ["Hindi"], {"stt": "Hindi", "tts": "Hindi"}, True),
    ("/root/llmExp/test_cmd_gu.wav", "command: Gujarati", ["Gujarati"], {"stt": "Gujarati", "tts": "Gujarati"}, True),
    ("/root/llmExp/test_gu.wav", "Gujarati after change", [], {"stt": "Gujarati", "tts": "Gujarati"}, True),
]


def token(identity):
    return (
        api.AccessToken(API_KEY, API_SECRET)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(api.VideoGrants(room_join=True, room=ROOM))
        .to_jwt()
    )


async def wait_for(events, predicate, label, timeout=40):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        for event in events:
            if predicate(event):
                return event
        await asyncio.sleep(0.1)
    raise TimeoutError(f"timed out waiting for {label}")


async def settle(events, quiet=1.5, timeout=12):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        before = len(events)
        await asyncio.sleep(quiet)
        if len(events) == before:
            return


def event_lang(events, event_type):
    return next(
        (event.get("lang") for event in events if event.get("type") == event_type), None
    )


async def main():
    room = rtc.Room()
    events = []
    room.on("data_received", lambda packet: events.append(
        json.loads(bytes(packet.data).decode("utf-8"))
    ))

    await room.connect(
        "ws://127.0.0.1:7880", token("multi-" + str(int(asyncio.get_running_loop().time())))
    )
    source = rtc.AudioSource(16000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.Value("SOURCE_MICROPHONE"))
    )
    await asyncio.sleep(2)

    for index, (path, label, expected_langs, expected_lang_map, expect_reply) in enumerate(STEPS, 1):
        events.clear()
        with wave.open(path, "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()
        for i in range(0, len(pcm), 512):
            count = min(512, len(pcm) - i)
            await source.capture_frame(
                rtc.AudioFrame(pcm[i:i + count].tobytes(), 16000, 1, count)
            )
            await asyncio.sleep(0.032)
        zeros = np.zeros(512, dtype="<i2")
        for _ in range(40):
            await source.capture_frame(rtc.AudioFrame(zeros.tobytes(), 16000, 1, 512))
            await asyncio.sleep(0.032)

        stt = llm = tts = None
        if expect_reply:
            try:
                stt = await wait_for(events, lambda d: d.get("type") == "stt", f"step {index} STT")
                llm = await wait_for(events, lambda d: d.get("type") == "llm", f"step {index} LLM")
                tts = await wait_for(events, lambda d: d.get("type") == "tts", f"step {index} Maya")
                for lang in expected_langs:
                    await wait_for(
                        events,
                        lambda d, lang=lang: d.get("type") == "lang" and d.get("lang") == lang,
                        f"step {index} language {lang}",
                    )
            except TimeoutError as exc:
                print("FAIL", label, "-", exc, flush=True)
                for d in events:
                    print("  event", d, flush=True)
                continue
        else:
            await asyncio.sleep(10)
        await settle(events)

        observed_langs = [d.get("lang") for d in events if d.get("type") == "lang"]
        problems = []
        for event_type, expected_lang in expected_lang_map.items():
            actual = event_lang(events, event_type)
            if expect_reply and actual != expected_lang:
                problems.append(f"{event_type} lang={actual}, expected {expected_lang}")
            if not expect_reply and actual is not None and actual != expected_lang:
                problems.append(f"{event_type} lang={actual}, expected {expected_lang}")
        if expected_langs and not any(
            d.get("type") == "lang" and d.get("lang") in expected_langs for d in events
        ):
            problems.append("no language-change event")
        if not expected_langs and observed_langs:
            problems.append(f"unexpected language event(s): {observed_langs}")

        print("---", label, flush=True)
        if stt:
            print("  STT", stt.get("ms"), "work_ms", stt.get("lang"), repr(stt.get("text", ""))[:110], flush=True)
        else:
            print("  STT", "no response expected while language is locked", flush=True)
        if llm:
            print("  LLM", llm.get("ms"), "ms first", llm.get("first_ms"), repr(llm.get("text", ""))[:110], flush=True)
        if tts:
            print("  Maya", tts.get("ms"), "ms first", tts.get("first_ms"), flush=True)
        print("  LANG", observed_langs or "unchanged", flush=True)
        print("  RESULT", "FAIL: " + "; ".join(problems) if problems else "OK", flush=True)

    await room.disconnect()


asyncio.run(main())

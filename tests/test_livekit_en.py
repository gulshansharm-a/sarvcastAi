import asyncio
import json
import time
import wave

import numpy as np
from livekit import api, rtc

ROOM = "sra-voice-" + str(int(time.time()))
API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
STEPS = [
    ("/root/llmExp/test_hi.wav", "Hindi lock"),
    ("/root/llmExp/test_cmd_en.wav", "English command"),
]


def token(identity):
    return (
        api.AccessToken(API_KEY, API_SECRET)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(api.VideoGrants(room_join=True, room=ROOM))
        .to_jwt()
    )


async def main():
    room = rtc.Room()
    events = []
    room.on("data_received", lambda p: events.append(json.loads(bytes(p.data).decode())))
    await room.connect("ws://127.0.0.1:7880", token("en-" + str(int(asyncio.get_running_loop().time()))))
    source = rtc.AudioSource(16000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.Value("SOURCE_MICROPHONE"))
    )
    await asyncio.sleep(2)
    for path, label in STEPS:
        events.clear()
        with wave.open(path, "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()
        for i in range(0, len(pcm), 512):
            n = min(512, len(pcm) - i)
            await source.capture_frame(rtc.AudioFrame(pcm[i:i + n].tobytes(), 16000, 1, n))
            await asyncio.sleep(0.032)
        for _ in range(40):
            await source.capture_frame(rtc.AudioFrame(np.zeros(512, dtype="<i2").tobytes(), 16000, 1, 512))
            await asyncio.sleep(0.032)
        await asyncio.sleep(15)
        print("---", label, flush=True)
        for d in events:
            print(" ", d, flush=True)
    await room.disconnect()


asyncio.run(main())

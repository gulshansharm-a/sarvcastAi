import asyncio
import time
import wave

import numpy as np
from livekit import api, rtc

API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
ROOM = "sra-voice-" + str(int(time.time()))
WAV = "/root/llmExp/test_hi.wav"


def make_token(identity):
    return (
        api.AccessToken(API_KEY, API_SECRET)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(api.VideoGrants(room_join=True, room=ROOM))
        .to_jwt()
    )


async def main():
    room = rtc.Room()
    own = "listener-" + str(int(asyncio.get_running_loop().time()))
    audio_parts = []
    first_at = None
    sent_at = None

    async def capture(track, participant):
        nonlocal first_at
        if participant.identity == own:
            return
        print("agent track from", participant.identity, flush=True)
        stream = rtc.AudioStream.from_track(track=track, sample_rate=48000, num_channels=1)
        async for event in stream:
            frame = event.frame
            pcm = np.frombuffer(frame.data, dtype="<i2")
            if (first_at is None and sent_at is not None and pcm.size
                    and int(np.abs(pcm).max()) > 100):
                first_at = asyncio.get_running_loop().time()
                print("first real TTS audio after send:",
                      round(first_at - sent_at, 2), "s", flush=True)
            audio_parts.append(bytes(frame.data))

    room.on("participant_connected", lambda p: print("participant:", p.identity, flush=True))
    room.on("track_subscribed", lambda track, pub, p: asyncio.create_task(capture(track, p)))

    await room.connect("ws://127.0.0.1:7880", make_token(own))
    print("joined room", room.name, flush=True)
    source = rtc.AudioSource(16000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", source)
    opts = rtc.TrackPublishOptions(source=rtc.TrackSource.Value("SOURCE_MICROPHONE"))
    await room.local_participant.publish_track(track, opts)
    print("mic published", flush=True)
    await asyncio.sleep(2)

    with wave.open(WAV, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()
    sent_at = asyncio.get_running_loop().time()
    for i in range(0, len(pcm), 512):
        chunk = pcm[i:i + 512]
        frame = rtc.AudioFrame(chunk.tobytes(), 16000, 1, len(chunk))
        await source.capture_frame(frame)
        await asyncio.sleep(0.032)
    for _ in range(40):
        zeros = np.zeros(512, dtype="<i2")
        await source.capture_frame(rtc.AudioFrame(zeros.tobytes(), 16000, 1, 512))
        await asyncio.sleep(0.032)

    await asyncio.sleep(40)
    data = b"".join(audio_parts)
    print("agent frames:", len(audio_parts), "bytes:", len(data),
          "seconds:", round(len(data) / 2 / 48000, 2), flush=True)
    if data:
        with wave.open("/tmp/opencode/livekit_agent.wav", "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(48000)
            out.writeframes(data)
        print("saved /tmp/opencode/livekit_agent.wav", flush=True)
    await room.disconnect()


asyncio.run(main())

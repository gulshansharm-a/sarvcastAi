import asyncio, time, wave
import numpy as np
from livekit import api, rtc

API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
ROOM = "sra-voice"
URL = "wss://arctic-holders-stood-blowing.trycloudflare.com/livekit"
WAV = "/root/llmExp/test_hi.wav"

def token(identity):
    return (api.AccessToken(API_KEY, API_SECRET).with_identity(identity).with_name(identity)
            .with_grants(api.VideoGrants(room_join=True, room=ROOM)).to_jwt())

async def main():
    room = rtc.Room()
    own = "e2e-" + str(int(time.time()))
    audio = []
    first_at = None
    sent_at = None
    events = []

    async def capture(track, participant):
        nonlocal first_at
        if participant.identity == own:
            return
        print("agent track:", participant.identity, flush=True)
        stream = rtc.AudioStream.from_track(track=track, sample_rate=48000, num_channels=1)
        async for ev in stream:
            pcm = np.frombuffer(ev.frame.data, dtype="<i2")
            if first_at is None and sent_at is not None and pcm.size and int(np.abs(pcm).max()) > 100:
                first_at = asyncio.get_running_loop().time()
                print("first real TTS after send:", round(first_at - sent_at, 2), "s", flush=True)
            audio.append(bytes(ev.frame.data))

    room.on("participant_connected", lambda p: print("participant:", p.identity, flush=True))
    room.on("track_subscribed", lambda t, pub, p: asyncio.create_task(capture(t, p)))
    room.on("data_received", lambda data, p, **kw: events.append(data.decode(errors="ignore")))

    await room.connect(URL, token(own))
    print("connected:", room.name, own, flush=True)
    source = rtc.AudioSource(16000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", source)
    await room.local_participant.publish_track(track, rtc.TrackPublishOptions(source=rtc.TrackSource.Value("SOURCE_MICROPHONE")))
    print("mic published", flush=True)
    await asyncio.sleep(2)

    with wave.open(WAV, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()
    sent_at = asyncio.get_running_loop().time()
    for i in range(0, len(pcm), 512):
        chunk = pcm[i:i+512]
        await source.capture_frame(rtc.AudioFrame(chunk.tobytes(), 16000, 1, len(chunk)))
        await asyncio.sleep(0.032)
    for _ in range(40):
        z = np.zeros(512, dtype="<i2")
        await source.capture_frame(rtc.AudioFrame(z.tobytes(), 16000, 1, 512))
        await asyncio.sleep(0.032)

    for _ in range(90):
        if audio and any('"type":"tts"' in e for e in events):
            break
        await asyncio.sleep(0.5)

    print("events:", events[-8:], flush=True)
    data = b"".join(audio)
    print("audio frames:", len(audio), "bytes:", len(data), "seconds:", round(len(data)/2/48000, 2), flush=True)
    await room.disconnect()

asyncio.run(main())

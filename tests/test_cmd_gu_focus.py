import asyncio, json, time, wave
import numpy as np
from livekit import api, rtc
KEY='API3mKLMzKmEjFa'; SEC='CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB'
def tok(i, room):
    return (api.AccessToken(KEY,SEC).with_identity(i).with_name(i)
            .with_grants(api.VideoGrants(room_join=True,room=room)).to_jwt())
async def main():
    room='sra-voice-gu-'+str(int(time.time()))
    r=rtc.Room(); events=[]
    r.on('data_received', lambda p: events.append(json.loads(bytes(p.data).decode())))
    await r.connect('ws://127.0.0.1:7880', tok('gu-'+str(int(time.time())), room))
    src=rtc.AudioSource(16000,1)
    await r.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track('mic',src),
        rtc.TrackPublishOptions(source=rtc.TrackSource.Value('SOURCE_MICROPHONE')))
    await asyncio.sleep(2)
    async def send(path, wait_s):
        events.clear()
        with wave.open(path,'rb') as wf:
            pcm=np.frombuffer(wf.readframes(wf.getnframes()),dtype='<i2').copy()
        for i in range(0,len(pcm),512):
            c=pcm[i:i+512]
            await src.capture_frame(rtc.AudioFrame(c.tobytes(),16000,1,len(c)))
            await asyncio.sleep(0.032)
        z=np.zeros(512,dtype='<i2')
        for _ in range(40):
            await src.capture_frame(rtc.AudioFrame(z.tobytes(),16000,1,512))
            await asyncio.sleep(0.032)
        await asyncio.sleep(wait_s)
        print('EVENTS', json.dumps(events, ensure_ascii=False)[:1200], flush=True)
    await send('/root/llmExp/test_hi.wav', 8)
    await send('/root/llmExp/test_cmd_gu.wav', 20)
    await r.disconnect()
asyncio.run(main())

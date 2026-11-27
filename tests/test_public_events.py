import asyncio, time, wave
import numpy as np
from livekit import api, rtc
KEY='API3mKLMzKmEjFa'; SEC='CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB'
URL='wss://arctic-holders-stood-blowing.trycloudflare.com/livekit'
def tok(i):
    return (api.AccessToken(KEY,SEC).with_identity(i).with_name(i)
            .with_grants(api.VideoGrants(room_join=True,room='sra-voice')).to_jwt())
async def main():
    r=rtc.Room(); got=[]; done=asyncio.Event()
    def on_data(pkt):
        s=pkt.data.decode(errors='ignore'); got.append(s)
        print('DATA',s,flush=True)
        if '"type":"tts"' in s: done.set()
    r.on('data_received', on_data)
    await r.connect(URL,tok('evt-'+str(int(time.time()))))
    src=rtc.AudioSource(16000,1)
    await r.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track('mic',src),
        rtc.TrackPublishOptions(source=rtc.TrackSource.Value('SOURCE_MICROPHONE')))
    await asyncio.sleep(1.5)
    with wave.open('/root/llmExp/test_hi.wav','rb') as wf:
        pcm=np.frombuffer(wf.readframes(wf.getnframes()),dtype='<i2').copy()
    for i in range(0,len(pcm),512):
        c=pcm[i:i+512]; await src.capture_frame(rtc.AudioFrame(c.tobytes(),16000,1,len(c))); await asyncio.sleep(0.032)
    try: await asyncio.wait_for(done.wait(),30)
    except asyncio.TimeoutError: print('no tts event within 30s',flush=True)
    print('event count',len(got),flush=True)
    await r.disconnect()
asyncio.run(main())

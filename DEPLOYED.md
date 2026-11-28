# SarvCast AI — deployed

Public URL: https://valuation-gilbert-african-shuttle.trycloudflare.com
(also saved in `public_url.txt`; changes if Cloudflared is restarted)

Local UI: http://127.0.0.1:8000/

## Running services

| Service | Port | Log |
|---|---|---|
| LiveKit server v1.13.11 | 7880 / 7881 / 7882 | `logs/livekit-server.log` |
| Browser UI + token + signaling proxy | 8000 | `logs/lk-client.log` |
| IndicConformer realtime ASR service | 18100 | `logs/indic-asr-service.log` |
| Maya TTS (`maya3.server`, voice Ahana) | 8080 | `/root/llmExp/maya.log` |
| LiveKit agent (IndicConformer + Gemma + Maya) | 8081 | `logs/sarvcast-agent.log` |
| Cloudflared quick tunnel | HTTPS 443 | `logs/cloudflared.log` |

## Realtime STT path

- LiveKit Silero VAD owns endpointing (~220 ms silence, endpoint 40/100 ms, 30 ms prefix padding).
- On endpoint the agent sends `input.commit` to the local IndicConformer WebSocket service (`/v1/realtime/native`) and feeds its CTC final directly to Gemma. No slow batch correction pass blocks the live turn.
- Hindi, Telugu, Tamil, Marathi, Gujarati, Kannada use the IndicConformer 600M multilingual CTC path (`mode=latency`, explicit language code, server VAD disabled).
- English uses the local sherpa-onnx NeMo CTC INT8 model because IndicConformer has no `en` code.
- Default speech language is **Gujarati** (`STT_DEFAULT_LANG=Gujarati`); the UI sends an explicit `set_lang` message on join and whenever the selector changes. That single switch updates all three stages immediately: the ASR session code, Gemma's reply language, and Maya's voice. Vaani LID is disabled in the live path because LiveKit's Opus/resample/AGC chain distorts its features.
- Gemma is capped at 35 new tokens with a 2-turn history and a one-sentence reply prompt, so TTS starts as soon as the first token arrives.
- Measured warm live run: Gujarati STT 266 ms → Gemma first token 151 ms / total 2040 ms → Maya first audio 26 ms / total 715 ms, all in native Gujarati. After a UI switch to Hindi, STT/LLM/TTS events all reported `Hindi` (STT ~364–497 ms, Gemma first token ~175 ms, Maya first audio ~23 ms). End-to-end final-to-first-audio is now roughly 2–2.5 s.

## Models

- IndicConformer 600M multilingual (dereferenced HF snapshot + manifest): `models/indic-conformer-600m/`
- English sherpa NeMo CTC INT8: `models/sherpa-en/`
- Gemma 3 12B IT 4-bit: `/root/llmExp/models/gemma-3-12b-it-bnb-4bit/`
- Vaani LID v0: `/root/llmExp/models/vaani-lid-v0/`
- Maya 2 Native: `/root/llmExp/models/maya2-native/`

## Useful commands

```bash
# status
ps -eo pid,cmd | grep -E 'livekit-server|lk_client_server|app.main:app.*18100|maya3.server|agent.py dev|cloudflared tunnel' | grep -v grep

# ASR health
curl -fsS http://127.0.0.1:18100/health/ready

# restart everything (after stopping old processes)
/root/sarvcastAi/start_all.sh

# agent log
tail -f /root/sarvcastAi/logs/sarvcast-agent.log

# ASR log
tail -f /root/sarvcastAi/logs/indic-asr-service.log
```

Gujarati is selected by default. Press **Join / Start mic** on the public URL and speak; use the Language selector to switch to Hindi, English, Telugu, Tamil, Marathi, or Kannada later.

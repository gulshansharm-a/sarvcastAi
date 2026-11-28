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

- LiveKit Silero VAD owns endpointing (`STT_VAD_SILENCE_MS=180`, endpoint `20/60 ms`, 30 ms prefix padding).
- On endpoint the **last stable partial transcript is emitted immediately** as the STT final — there is no `input.commit` wait in the live path. The exact `input.commit` replay runs in an independent ASR session in the background, and is gated until Maya has pushed the first audio chunk so it cannot steal GPU cycles from the first word. Its result only rewrites the stored user turn for context; it never re-speaks and doubles audio. One-word fragments and wrong-script partials fall back to a normal commit instead.
- Hindi, Telugu, Tamil, Marathi, Gujarati, Kannada use the IndicConformer 600M multilingual CTC path (`mode=latency`, explicit language code, server VAD disabled).
- English uses the local sherpa-onnx NeMo CTC INT8 model because IndicConformer has no `en` code.
- Default speech language is **Gujarati** (`STT_DEFAULT_LANG=Gujarati`); the UI sends an explicit `set_lang` message on join and whenever the selector changes. That single switch updates all three stages immediately: Gemma's reply language, Maya's voice, and — via `ServiceSTT.set_language` → `ServiceStream.refresh_language` — the already-open ASR socket. This fixes the old bug where a Hindi switch still decoded Gujarati on the stale socket. Vaani LID is disabled in the live path because LiveKit's Opus/resample/AGC chain distorts its features.
- Gemma keeps the last 8 turns (16 messages) in the conversation context so follow-ups and stories stay coherent. The model stays resident in VRAM; a new participant join clears only that session's history, so a fresh conversation starts clean. Replies are one short sentence, max 20 words / 24 new tokens, with a gate that drops bracketed translations and English-only fragments. A 1-token dummy generation during prewarm absorbs the CUDA cold-start.
- Measured warm two-turn Hindi run after the partial-first change: STT final `ms=0` via partial (exact text arrived 513 ms later in the background), Gemma first token 531/293 ms, Maya first audio 27/39 ms. Turn two recalled the earlier bird story (`आपने मुझसे उड़ते हुए पक्षियों की कहानी सुनाने के लिए कहा था`). No Gujarati script leaked after the Hindi switch. Earlier commit-based run: STT 486/233 ms → first token 194/233 ms → Maya first audio 40/34 ms. After Leave/Join (new conversation) the reset is confirmed and no old topic leaks in.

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

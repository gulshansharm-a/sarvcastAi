# SarvCast AI — LiveKit Hindi / English / Gujarati Voice Agent

Realtime voice agent using a **local LiveKit server**, a Python LiveKit agent, and permanently loaded local models:

- **STT:** SraVaani 0.5 Live (streaming, fp16-patched, language-locked)
- **LLM:** Gemma 3 12B IT (4-bit, local, streaming first sentence)
- **TTS:** Maya TTS, voice `Ahana`, 24 kHz PCM streamed to the browser
- **VAD / turn detection:** LiveKit Silero VAD + endpointing
- **Languages:** Hindi, English, Gujarati only

`SraVaani-1.0` may exist locally but is intentionally unused. All models stay permanently loaded; there is no per-turn model unload/reload.

---

## Architecture

```
Browser (LiveKit JS SDK)
   |
   | wss://<public-host>/livekit
   v
Cloudflared quick tunnel  ->  lk_client_server.py (aiohttp, port 8000)
   |                                  |
   |                                  | /token  -> LiveKit JWT + auto agent dispatch
   v                                  v
LiveKit server (port 7880)      Python agent (agent.py)
   |                                  |
   +---------------- Audio -----------+
                                      |
                    SraVaani STT -> Gemma LLM -> Maya TTS
```

Data/telemetry events are published on the LiveKit data topic `sra` and rendered in the browser log:

- `stt` — transcript, wall time from end-of-speech to final text, cumulative GPU work time, language
- `llm` — answer, total time, first-token time
- `tts` — first-audio time, total synthesis time, language
- `lang` — language lock/change event

---

## Files

| File | Purpose |
|---|---|
| `agent.py` | Main LiveKit agent: STT stream, language lock, command parsing, LLM/TTS wiring, VAD settings, timing events |
| `sravaani_torch.py` | SraVaani 0.5 Live streaming wrapper, fp16 mask patch, masked + raw parallel decoders |
| `gemma_llm.py` | Permanently loaded Gemma 3 12B 4-bit model, streaming generation |
| `maya_tts.py` | Loop-aware Maya TTS client, fixed voice `Ahana` |
| `vaani_lid.py`, `vaani_lid_model.py` | Vaani LID wrapper and local model definition |
| `lk_client_server.py` | Browser UI, `/token`, signaling WebSocket proxy, auto agent dispatch |
| `livekit.yaml` | Local LiveKit config: keys, ports, public ICE candidates |
| `web_ui.py` | Older custom WebSocket UI; kept for reference, not used by the LiveKit flow |
| `requirements.txt` | Python dependencies |
| `tests/` | Regression scripts used during development |

---

## Models are NOT included

Model weights are excluded by `.gitignore`. Download/provide these locally before running:

| Model | Expected local path |
|---|---|
| SraVaani 0.5 Live | `models/sravaani-0.5-live/` |
| Gemma 3 12B IT 4-bit | `models/gemma-3-12b-it-bnb-4bit/` |
| Vaani LID v0 | `models/vaani-lid-v0/` |
| Whisper large v3 turbo (LID feature extractor only) | `models/whisper-large-v3-turbo/` |
| Maya TTS | external Maya service/client credentials as configured in `maya_tts.py` |

The Llama/Gemma tokenizer and model files must remain at the paths above. Do **not** copy model binaries into Git.

---

## Install

```bash
cd sarvcastAi
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install livekit livekit-agents==1.9.0 livekit-plugins-silero aiohttp scipy sentencepiece soundfile transformers==5.3.0
```

A CUDA GPU is expected. The agent pins all models to GPU at startup.

---

## Run locally

### 1. LiveKit server

The repository does not include the LiveKit binary. Use LiveKit `v1.13.11` (or compatible) and the supplied config:

```bash
./livekit-server --dev --bind 0.0.0.0 --config livekit.yaml
```

Config highlights:

- signaling: `7880`
- TCP: `7881`
- UDP mux: `7882`
- `use_external_ip: true`
- `advertise_internal_ip: true`
- `enable_loopback_candidate: true`

These ICE settings are required; using only `127.0.0.1` as the node IP caused `JOIN FAILED: could not establish pc connection`.

### 2. Browser client + signaling proxy

```bash
python3 lk_client_server.py
```

Serves the UI on `http://127.0.0.1:8000/`.

Endpoints:

- `GET /` — browser UI
- `GET /token?identity=<name>` — LiveKit JWT, TTL 2 hours; recreates the agent dispatch for room `sra-voice` so a rejoining browser is always bound to a fresh agent session
- `GET /livekit`, `/livekit/rtc`, `/livekit/rtc/v1...` — proxied to LiveKit `/rtc`

The proxy strips the `/livekit` prefix and forwards `Authorization`.

### 3. Agent

```bash
LIVEKIT_URL=ws://127.0.0.1:7880 \
LIVEKIT_API_KEY=API3mKLMzKmEjFa \
LIVEKIT_API_SECRET=CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB \
python3 agent.py dev
```

At startup the agent:

1. Loads SraVaani, Gemma, Vaani LID and warms them.
2. Patches the exported SraVaani graph so its conv masks stay fp16.
3. Registers with LiveKit and dispatches into `sra-voice`.
4. Keeps the session alive across a browser disconnect (`close_on_disconnect=False`) so a refresh/rejoin does not leave the mic unbound.

### 4. Public URL

Any HTTPS tunnel to port 8000 works. Example:

```bash
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000
```

The quick-tunnel hostname changes whenever Cloudflared restarts.

---

## Language behavior

Allowed languages: **Hindi**, **English**, **Gujarati**.

- The session language is locked once, using the first real transcript script or an energy-gated LID hint from the first <= 10 seconds. Silence never locks Hindi.
- Later speech does not auto-switch the language.
- Explicit commands switch STT, LLM and TTS immediately:
  - `change language to English`
  - `भाषा बदलो हिंदी`
  - `ભાષા બદલો ગુજરાતી`
- Fragmented or mistranscribed commands are handled with a raw parallel decoder, cheap LID fallback and a two-flush retry.
- Regular turns do not pay for the expensive full-buffer re-decode.

---

## Latency profile

Current low-latency settings:

- SraVaani forced to fp16; TorchScript mask casts patched from fp32 to fp16.
- Lowest supported lookahead: `lookahead_ms=0`, `chunk_size=8`.
- Parallel masked + raw decoder streams run during speech; finalization is sub-millisecond.
- VAD: `min_speech_duration=0.08`, `min_silence_duration=0.18`, `prefix_padding_duration=0.08`.
- Endpointing: `min_delay=0.08`, `max_delay=0.25`.
- LLM context trimmed to the last 6 messages; prompt shortened for a faster first token.
- Maya first audio typically ~40 ms after the first LLM sentence.

The UI separates timing measured **after the user stops speaking** from cumulative GPU work spent during speech.

---

## Notes

- The old `web_ui.py` custom pipeline is inactive; the LiveKit agent is the production path.
- The LiveKit API key/secret in `livekit.yaml` and `agent.py` are local development credentials. Rotate them before exposing this deployment publicly.
- No Hugging Face token is stored in this repository.
- Model directories, logs, virtualenvs, caches and the LiveKit binary are ignored on purpose.

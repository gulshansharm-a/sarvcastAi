#!/bin/bash
# Start the full SarvCast AI stack: LiveKit, web client/proxy, Maya TTS, agent, public tunnel.
set -euo pipefail

ROOT=/root/sarvcastAi
PY=$ROOT/venv/bin/python
ASR_PY=$ROOT/indic-asr-service/.venv/bin/python
ASR_SITE=$ROOT/indic-asr-service/.venv/lib/python3.11/site-packages
ASR_LIBS=$(find "$ASR_SITE/nvidia" -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd:)
LK=/root/bin/livekit-server
CF=/root/bin/cloudflared
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

cd "$ROOT"
export LIVEKIT_URL=ws://127.0.0.1:7880
export LIVEKIT_API_KEY=API3mKLMzKmEjFa
export LIVEKIT_API_SECRET=CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB
# Provide HF_TOKEN in the environment only when a download is actually needed.
# Local models are already dereferenced, so startup works without it.
export HF_TOKEN=${HF_TOKEN:-}

start() {
  local name=$1 pattern=$2; shift 2
  if pgrep -f "$pattern" >/dev/null 2>&1; then
    echo "$name already running"
    return
  fi
  echo "starting $name"
  setsid nohup "$@" >"$LOGDIR/$name.log" 2>&1 < /dev/null &
  echo $! > "$LOGDIR/$name.pid"
}

start livekit-server 'livekit-server.*livekit.yaml' "$LK" --dev --bind 0.0.0.0 --config "$ROOT/livekit.yaml"
start lk-client 'lk_client_server.py' "$PY" "$ROOT/lk_client_server.py"
start indic-asr-service 'app.main:app.*18100' env \
  LD_LIBRARY_PATH="${ASR_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ASR_ENVIRONMENT=development ASR_ENGINE=official ASR_HOST=127.0.0.1 ASR_PORT=18100 \
  ASR_MODEL_DIR="$ROOT/models/indic-conformer-600m" \
  ASR_MODEL_REPO_ID=ai4bharat/indic-conformer-600m-multilingual \
  ASR_MODEL_REVISION=2a77d305038dfc502fd9464e7d028b90381976cb \
  ASR_MODEL_MANIFEST="$ROOT/models/indic-conformer-600m/model-manifest.json" \
  ASR_OFFLINE=true ASR_REQUIRE_CUDA=true ASR_VAD_PROVIDER=webrtc \
  bash -c "cd '$ROOT/indic-asr-service' && exec '$ASR_PY' -m uvicorn app.main:app --host 127.0.0.1 --port 18100"
start maya-server 'maya3.server' env HF_TOKEN="$HF_TOKEN" /root/llmExp/maya-venv/bin/python -m maya3.server \
  --ckpt /root/llmExp/models/maya2-native --host 127.0.0.1 --port 8080 --max-seats 1
start sarvcast-agent 'sarvcastAi/agent.py' env LIVEKIT_URL="$LIVEKIT_URL" LIVEKIT_API_KEY="$LIVEKIT_API_KEY" \
  LIVEKIT_API_SECRET="$LIVEKIT_API_SECRET" HF_TOKEN="$HF_TOKEN" \
  ASR_WS_URL=ws://127.0.0.1:18100/v1/realtime/native ASR_MODE=latency STT_DEFAULT_LANG=Gujarati \
  "$PY" "$ROOT/agent.py" dev
start cloudflared 'cloudflared tunnel' "$CF" tunnel --no-autoupdate --url http://127.0.0.1:8000

echo "waiting for services..."
for i in $(seq 1 240); do
  curl -fsS http://127.0.0.1:18100/health/ready >/dev/null 2>&1 && break
  sleep 0.5
done
for i in $(seq 1 120); do
  curl -fsS http://127.0.0.1:7880/ >/dev/null 2>&1 && break
  sleep 0.5
done
for i in $(seq 1 120); do
  curl -fsS http://127.0.0.1:8000/ >/dev/null 2>&1 && break
  sleep 0.5
done
for i in $(seq 1 240); do
  url=$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$LOGDIR/cloudflared.log" 2>/dev/null | head -1 || true)
  [ -n "$url" ] && break
  sleep 0.5
done
[ -n "${url:-}" ] && echo "$url" > "$ROOT/public_url.txt"

echo "local UI:   http://127.0.0.1:8000/"
echo "public URL: ${url:-<waiting for cloudflared>}"
echo "logs: $LOGDIR"

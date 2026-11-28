"""Tiny web client + token endpoint + signaling proxy for the local LiveKit server."""

import asyncio
from datetime import timedelta

import aiohttp
from aiohttp import web
from livekit import api
from livekit.protocol import agent as lk_agent, agent_dispatch, room as lk_room

API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
ROOM = "sra-voice"

HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LiveKit · Indic-Transcribe Core Agent</title>
<script src="https://cdn.jsdelivr.net/npm/livekit-client@2.15.0/dist/livekit-client.umd.js"></script>
<style>body{font-family:system-ui;background:#0b1020;color:#e8ecff;margin:0;padding:24px}
button{padding:10px 16px;font-size:16px;border-radius:8px;border:0;background:#5b7cfa;color:white;cursor:pointer}
#log{margin-top:16px;white-space:pre-wrap;font-size:15px;line-height:1.6;background:#121936;padding:14px;border-radius:8px;min-height:280px}</style>
</head><body><h2>Indic-Transcribe Core · Gemma · Maya — LiveKit</h2>
<button id="join">Join / Start mic</button> <button id="leave">Leave</button>
<label>Language: <select id="lang">
<option value="Hindi">Hindi</option>
<option value="English">English</option>
<option value="Telugu">Telugu</option>
<option value="Tamil">Tamil</option>
<option value="Marathi">Marathi</option>
<option value="Gujarati" selected>Gujarati</option>
<option value="Kannada">Kannada</option>
</select></label>
<div id="log">Ready. Language chuno, Join dabao, phir bolo.</div>
<script>
const log = document.getElementById('log');
function add(s){ log.textContent += '\\n' + s; }
window.addEventListener('error', e => add('JS error: ' + e.message));
const LK = window.LivekitClient || window.LiveKitClient;
if(!LK) add('LiveKit SDK load nahi hua — page reload karein.');
let room = null;
const langSelect = document.getElementById('lang');
const enc = new TextEncoder();
function sendLang(){
  if(!room) return;
  const msg = enc.encode(JSON.stringify({type:'set_lang', lang:langSelect.value}));
  room.localParticipant.publishData(msg, {reliable:true}).catch(e => add('lang send failed: '+e));
}
langSelect.onchange = () => { add('Language: ' + langSelect.value); sendLang(); };
const wsUrl = (location.protocol==='https:'?'wss://':'ws://') + location.host + '/livekit';
document.getElementById('join').onclick = async () => {
  if(room) return;
  if(!LK){ add('SDK missing — internet/CDN check karein'); return; }
  try {
    add('joining...');
    const r = await fetch('/token?identity=' + encodeURIComponent('user-' + Date.now()));
    if(!r.ok) throw new Error('token HTTP ' + r.status);
    const token = await r.text();
    room = new LK.Room({adaptiveStream:true, audioCaptureDefaults:{echoCancellation:true, noiseSuppression:true, autoGainControl:true}});
    room.on(LK.RoomEvent.Connected, () => add('connected · ' + room.name));
    room.on(LK.RoomEvent.ParticipantConnected, p => { add('participant: ' + p.identity); sendLang(); });
    room.on(LK.RoomEvent.DataReceived, (payload,p) => {
      try {
        const d = JSON.parse(new TextDecoder().decode(payload));
        if(d.type === 'stt') add('STT ' + d.ms + 'ms (core ' + (d.core_ms || 0) + 'ms) · ' + (d.engine || '') + ' · ' + d.lang + ' · ' + d.text);
        else if(d.type === 'stt_corrected') add('STT corrected · ' + d.partial + ' → ' + d.text);
        else if(d.type === 'llm') add('LLM ' + d.ms + 'ms (first ' + d.first_ms + 'ms) · ' + d.text);
        else if(d.type === 'tts') add('Maya ' + d.ms + 'ms (first ' + d.first_ms + 'ms) · ' + d.text);
        else if(d.type === 'lang') add('Language: ' + d.lang);
        else add('data: ' + JSON.stringify(d));
      } catch(e) {}
    });
    room.on(LK.RoomEvent.TrackSubscribed, (track,pub,participant) => {
      if(track.kind === 'audio'){ const a=document.createElement('audio'); a.autoplay=true; track.attach(a); document.body.appendChild(a); add('audio from '+participant.identity); }
    });
    await room.connect(wsUrl, token);
    sendLang();
    await room.localParticipant.setMicrophoneEnabled(true);
    add('mic live — ab bolo');
    add('Supported: Hindi, English, Telugu, Tamil, Marathi, Gujarati, Kannada');
  } catch (e) {
    add('JOIN FAILED: ' + (e && e.message ? e.message : String(e)));
    if(room){ try { await room.disconnect(); } catch(_) {} }
    room = null;
  }
};
document.getElementById('leave').onclick = async () => { if(room){ await room.disconnect(); room=null; add('left'); } };
</script></body></html>"""


async def index(request):
    return web.Response(text=HTML, content_type="text/html")


async def ensure_agent_dispatch():
    """Bind a fresh agent to the participant that just asked for a token.

    LiveKit keeps a dispatch marked RUNNING after session.close_on_disconnect
    ends a job, which otherwise leaves a rejoining browser with no agent.
    Deleting and recreating on each token request guarantees a live bind.
    """
    lk = api.LiveKitAPI("http://127.0.0.1:7880", API_KEY, API_SECRET)
    try:
        # Old dispatches can survive a room teardown. Clear them even when the
        # room is absent, otherwise joining fires two agents into one session.
        try:
            dispatches = await lk.agent_dispatch.list_dispatch(ROOM)
        except Exception:
            dispatches = []
        for dispatch in dispatches:
            try:
                await lk.agent_dispatch.delete_dispatch(dispatch.id, ROOM)
            except Exception:
                pass
        # A dispatch created for an already-existing room is not delivered when
        # the next participant joins. Remove the empty room so the join creates
        # it fresh and the new dispatch fires.
        try:
            await lk.room.delete_room(lk_room.DeleteRoomRequest(room=ROOM))
        except Exception:
            pass
        await lk.agent_dispatch.create_dispatch(
            agent_dispatch.CreateAgentDispatchRequest(room=ROOM, agent_name="")
        )
        print("agent dispatch recreated for", ROOM, flush=True)
    except Exception as exc:
        # Never block the browser token on a dispatch RPC hiccup.
        print("agent dispatch warning:", exc, flush=True)
    finally:
        await lk.aclose()


async def token(request):
    identity = request.query.get("identity", "user")
    await ensure_agent_dispatch()
    jwt = (
        api.AccessToken(API_KEY, API_SECRET)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(api.VideoGrants(room_join=True, room=ROOM))
        .with_ttl(timedelta(hours=2))
        .to_jwt()
    )
    return web.Response(text=jwt, content_type="text/plain")


async def signal(request):
    """Proxy /livekit/* WebSocket to the local LiveKit signaling port.

    The browser SDK connects to /livekit/rtc, while the LiveKit server listens on /rtc.
    Strip the public prefix before forwarding.
    """
    downstream = web.WebSocketResponse()
    await downstream.prepare(request)

    raw = request.rel_url.raw_path_qs
    tail = raw[len("/livekit"):] if raw.startswith("/livekit") else raw
    path, sep, query = tail.partition("?")
    if path in ("", "/"):
        path = "/rtc"
    elif path.startswith("/rtc/v1"):
        # Older/newer SDKs disagree on the versioned suffix; this server speaks /rtc.
        path = "/rtc"
    tail = path + (sep + query if sep else "")
    url = "ws://127.0.0.1:7880" + tail
    shown = tail
    if sep:
        shown = path + "?" + "&".join(
            "access_token=<redacted>" if part.startswith("access_token=") else part
            for part in query.split("&")
        )
    print("signal proxy ->", shown, flush=True)

    headers = {}
    auth = request.headers.get("Authorization")
    if auth:
        headers["Authorization"] = auth

    try:
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(url, headers=headers) as upstream:

                async def from_client():
                    async for msg in downstream:
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            await upstream.send_bytes(msg.data)
                        elif msg.type == aiohttp.WSMsgType.TEXT:
                            await upstream.send_str(msg.data)

                async def from_upstream():
                    async for msg in upstream:
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            await downstream.send_bytes(msg.data)
                        elif msg.type == aiohttp.WSMsgType.TEXT:
                            await downstream.send_str(msg.data)

                done, pending = await asyncio.wait(
                    [asyncio.create_task(from_client()), asyncio.create_task(from_upstream())],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
    except aiohttp.WSServerHandshakeError as exc:
        print("signal proxy upstream handshake failed:", exc.status, flush=True)
        await downstream.close(code=1011, message=b"upstream signal handshake failed")
    except Exception as exc:
        print("signal proxy upstream error:", type(exc).__name__, flush=True)
        await downstream.close(code=1011, message=b"upstream signal error")
    return downstream


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/token", token)
app.router.add_get("/livekit", signal)
app.router.add_get("/livekit/{tail:.*}", signal)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8000)

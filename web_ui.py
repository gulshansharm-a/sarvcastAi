
import asyncio
import base64
import os
import re
import threading
import time

import aiohttp
import numpy as np
import torch
from aiohttp import WSMsgType, web

from gemma_llm import LANG_CODES, LargeGemma, detect_language
from maya_tts import MayaTTSClient
import vaani_lid

ENGINE = os.environ.get("STT_MODEL", "torch")
DEEPGRAM_KEY = os.environ.get("DEEPGRAM_API_KEY")

# End-of-turn VAD: hand off to the LLM shortly after the user stops speaking.
END_SILENCE_MS = int(os.environ.get("END_SILENCE_MS", "900"))
LATE_SILENCE_MS = int(os.environ.get("LATE_SILENCE_MS", "500"))
COMPLETE_SILENCE_MS = int(os.environ.get("COMPLETE_SILENCE_MS", "250"))
MIN_VOICED_MS = int(os.environ.get("MIN_VOICED_MS", "250"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "60"))
HISTORY_TURNS = int(os.environ.get("HISTORY_TURNS", "12"))

if ENGINE == "deepgram":
    recognizer = None
    LOOKAHEAD_MS = 0
    ENGINE_LABEL = "Deepgram Nova · hi"
elif ENGINE == "torch":
    from sravaani_torch import SraVaaniTorchLive

    recognizer = SraVaaniTorchLive(device="cuda", lookahead_ms=0)
    LOOKAHEAD_MS = 0
    ENGINE_LABEL = "SraVaani 0.5 Live · Vaani-LID · Gemma 3 12B · Maya TTS"
else:
    from sravaani_stream import SraVaaniLive

    recognizer = SraVaaniLive()
    LOOKAHEAD_MS = 1040
    ENGINE_LABEL = "SraVaani ONNX"

large_llm = None
tts_client = MayaTTSClient()
READY = {"stt": False, "llm": False, "tts": False, "lid": False}

COMPLETE_RE = re.compile(
    r"(?i)(बस|इतना ही|यही|फिलहाल|બસ|આટલી જ|આટલું જ|"
    r"(that'?s|that is)\s+(pretty much\s+)?(all|everything|it)\b|basic requirement)"
)


def supported_text(text, allowed=None):
    """Keep only the session language's script; before lock, allow hi/en/gu."""
    keep = []
    for ch in str(text or ""):
        code = ord(ch)
        devanagari = 0x0900 <= code <= 0x097F
        gujarati = 0x0A80 <= code <= 0x0AFF
        if ch.isspace() or ch.isascii():
            keep.append(ch)
        elif allowed == "Hindi" and devanagari:
            keep.append(ch)
        elif allowed == "Gujarati" and gujarati:
            keep.append(ch)
        elif allowed in (None, "", "English") and (devanagari or gujarati):
            keep.append(ch)
    return "".join(keep)


CHANGE_RE = re.compile(
    r"(?i)(language\s*(change|switch)|(change|switch)\s*(the\s*)?language|"
    r"भाषा\s*(बदल(ो|व|वी|ने|ना|दो)?|चेंज|चेन्ज)|"
    r"ભાષા\s*(બદલ(ો|વી|વું|ાવ|શે)?|ચેન્જ|ચેન્જ))"
)
CHANGE_HINT_RE = re.compile(r"(?i)(lang|change|switch|भाषा|ભાષા|बदल|બદલ|चेंज|चेन्ज)")


TARGET_PATTERNS = (
    ("English", re.compile(r"(?i)(english|अंग्रेज़ी|अंग्रेजी|અંગ્રેજી)")),
    ("Hindi", re.compile(r"(?i)(hindi|हिंदी|हिन्दी|હિંદી)")),
    ("Gujarati", re.compile(r"(?i)(gujarati|गुजराती|ગુજરાતી)")),
)
CONFIRM = {
    "English": "Language changed to English.",
    "Hindi": "भाषा हिंदी हो गई।",
    "Gujarati": "ભાષા ગુજરાતી થઈ ગઈ.",
}


def parse_change(text):
    """Return (requested_language, transcript_without_instruction) or None."""
    match = CHANGE_RE.search(str(text or ""))
    if not match:
        return None
    target = ""
    for name, pattern in TARGET_PATTERNS:
        if pattern.search(str(text)):
            target = name
            break
    remainder = str(text)[:match.start()] + str(text)[match.end():]
    for _, pattern in TARGET_PATTERNS:
        remainder = pattern.sub("", remainder)
    remainder = re.sub(
        r"(?i)\b(to|me|in|kar|do|and|में|मे|कर|करो|दो|અને|કરો|દો)\b", " ", remainder
    )
    remainder = re.sub(r"[\u094d\u093e-\u094c\u0acd\u0abe-\u0ac4]+\s*$", "", remainder)
    return target, re.sub(r"\s+", " ", remainder).strip(" ,.!?।ઃ")


def get_large():
    global large_llm
    if large_llm is None:
        large_llm = LargeGemma()
        READY["llm"] = True
    return large_llm


def unload_large():
    global large_llm
    if large_llm is not None:
        try:
            large_llm.unload()
        except Exception:
            pass
        large_llm = None
        READY["llm"] = False


HTML = r"""<!doctype html>
<html lang="hi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live SraVaani Voice Agent</title>
<style>
*{box-sizing:border-box}
body{background:#0d1117;color:#e6edf3;font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0}
header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:14px 20px;background:#161b22;border-bottom:1px solid #30363d}
h1{font-size:17px;margin:0 auto 0 0}
#engine{color:#58a6ff;font-size:12px}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:9px 16px;font-size:14px;cursor:pointer}
button.stop{background:#da3633}
button.clear{background:#30363d}
#status{font-size:13px;color:#8b949e}
#stats,#first,#clock{font-size:12px;color:#8b949e}
main{max-width:960px;margin:24px auto;padding:0 20px}
#lines{min-height:50vh;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px;font-size:22px;line-height:1.7}
.line{padding:6px 0;border-bottom:1px solid #21262d}
.line.live{color:#58a6ff;border-bottom-color:#1f6feb55}
.time{color:#6e7681;font-size:12px;margin-right:10px}
.hint{color:#8b949e;font-size:13px;margin-top:12px}
#llmPanel{margin-top:14px;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px 16px}
#llmHead{display:flex;justify-content:space-between;gap:12px;font-size:12px;color:#8b949e}
#llmState{color:#d29922}#llmState.ready{color:#3fb950}#llmState.busy{color:#58a6ff}
#llmLang{color:#a371f7}#llmText{margin-top:8px;min-height:26px;font-size:18px;color:#e6edf3}
#timing{font-size:12px;color:#8b949e;margin-top:6px}
</style>
</head>
<body>
<header>
<h1>Live Voice Agent <span id="engine">__ENGINE_LABEL__</span></h1>
<span id="stats">—</span><span id="first">first —</span><span id="clock">00:00</span><span id="status">disconnected</span>
<button id="start">Start Mic</button><button id="stop" class="stop" disabled>Stop</button><button id="clear" class="clear">Clear</button>
</header>
<main>
<div id="lines"></div>
<div class="hint">Language mic start pe ek dafa detect hoti hai. Badalne ke liye bolo: “change language to English / हिंदी / ગુજરાતી”. Blue = live partial, white = final.</div>
<div id="llmPanel">
<div id="llmHead"><span id="llmState">Gemma 12B idle</span><span id="llmLang">—</span></div>
<div id="llmText">Final reply yahin aayega.</div>
<div id="timing">STT — · LLM — · Maya —</div>
</div>
</main>
<script>
const statsEl = document.getElementById('stats');
const firstEl = document.getElementById('first');
const clockEl = document.getElementById('clock');
const statusEl = document.getElementById('status');
const linesEl = document.getElementById('lines');
const startBtn = document.getElementById('start');
const stopBtn = document.getElementById('stop');
const clearBtn = document.getElementById('clear');
const llmStateEl = document.getElementById('llmState');
const llmLangEl = document.getElementById('llmLang');
const llmTextEl = document.getElementById('llmText');
const timingEl = document.getElementById('timing');
function showTiming(d){
  const maya = d.tts_first_ms ?? d.tts_first ?? d.tts_ms ?? '—';
  if(d.stt_ms == null && d.llm_ms == null && maya === '—') return;
  timingEl.textContent = `STT ${d.stt_ms ?? '—'}ms · LLM ${d.llm_ms ?? '—'}ms · Maya ${maya}ms` + (d.tokens ? ` · ${d.tokens} tokens` : '');
}
const CHUNK = 512;
const LOOKAHEAD = 1040;
let ws, ac, stream, node, workletUrl = null, current = null, timer = null, t0 = 0, tSpeech = null, firstMs = null, loudRun = 0;
let lats = [], rtf = [], chunks = 0;
let ttsAc = null, ttsSources = [], nextAudioTime = 0, ttsPlaying = false, ttsSilenceTimer = null, llmAppending = false;

function stopTts(){
  for(const s of ttsSources){ try{ s.stop(); }catch(e){} }
  ttsSources = []; nextAudioTime = 0; ttsPlaying = false; llmAppending = false;
  clearTimeout(ttsSilenceTimer);
}
function checkTtsIdle(){
  clearTimeout(ttsSilenceTimer);
  ttsSilenceTimer = setTimeout(() => {
    if(!ttsAc || nextAudioTime <= ttsAc.currentTime + 0.05){
      ttsPlaying = false; nextAudioTime = 0; llmAppending = false;
    } else checkTtsIdle();
  }, 100);
}
function playTtsChunk(b64, sr){
  sr = sr || 24000;
  if(!ttsAc) ttsAc = new AudioContext({sampleRate:sr, latencyHint:'interactive'});
  const raw = atob(b64), bytes = new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++) bytes[i] = raw.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.length/2));
  const f = new Float32Array(pcm.length);
  for(let i=0;i<pcm.length;i++) f[i] = pcm[i]/32768;
  const buf = ttsAc.createBuffer(1, f.length, sr);
  buf.copyToChannel(f, 0);
  const src = ttsAc.createBufferSource(); src.buffer = buf; src.connect(ttsAc.destination);
  const when = Math.max(ttsAc.currentTime + 0.02, nextAudioTime);
  src.start(when);
  nextAudioTime = when + buf.duration;
  ttsSources.push(src);
  src.onended = () => { const i = ttsSources.indexOf(src); if(i >= 0) ttsSources.splice(i,1); };
  ttsPlaying = true;
  checkTtsIdle();
}

function markFirst(){
  if(firstMs !== null) return;
  const micMs = t0 ? Math.round(Date.now() - t0) : 0;
  const speechMs = tSpeech ? Math.round(Date.now() - tSpeech) : null;
  firstMs = speechMs ?? micMs;
  firstEl.textContent = speechMs !== null ? `speech→text ${speechMs}ms · mic→text ${micMs}ms` : `mic→text ${micMs}ms · speech nahi mila`;
}
function showStats(ms, ratio){
  if(ms != null) lats.push(ms);
  if(ratio != null) rtf.push(ratio);
  chunks++;
  const avg = lats.length ? Math.round(lats.reduce((a,b)=>a+b,0)/lats.length) : 0;
  const ar = rtf.length ? (rtf.reduce((a,b)=>a+b,0)/rtf.length).toFixed(2) : '-';
  const e2e = LOOKAHEAD + (ms ?? 0) + Math.round(CHUNK/16);
  statsEl.textContent = `last ${ms ?? '-'}ms · avg ${avg}ms · RTF ${ratio ?? ar} · ${chunks} chunks · e2e ~${e2e}ms`;
}
function addLine(text){
  const d = document.createElement('div'); d.className = 'line';
  const t = document.createElement('span'); t.className='time'; t.textContent = new Date().toLocaleTimeString('hi-IN');
  d.appendChild(t); d.appendChild(document.createTextNode(text)); linesEl.appendChild(d); linesEl.scrollTop = linesEl.scrollHeight;
}
function setLive(text){
  if(!current){ current = document.createElement('div'); current.className='line live'; linesEl.appendChild(current); }
  current.textContent = text; linesEl.scrollTop = linesEl.scrollHeight;
}
function commit(text){ if(current){ current.remove(); current=null; } if(text) addLine(text); }
function connect(){
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  ws = new WebSocket(proto + location.host + '/ws');
  return new Promise(resolve => {
    ws.onopen = () => { statusEl.textContent = 'connected'; resolve(); };
    ws.onclose = () => statusEl.textContent = 'disconnected';
  ws.onmessage = e => {
    const d = JSON.parse(e.data);
    if(d.type === 'stats') showStats(d.ms, d.rtf);
    else if(d.type === 'partial'){ showStats(d.ms,d.rtf); if(d.text) markFirst(); setLive(d.text); }
    else if(d.type === 'final'){ showStats(d.ms,d.rtf); if(d.text) markFirst(); commit(d.text); }
    else if(d.type === 'tts'){ showTiming(d); if(d.audio) playTtsChunk(d.audio, d.sr); }
    else if(d.type === 'tts_chunk'){ showTiming(d); if(d.audio) playTtsChunk(d.audio, d.sr); }
    else if(d.type === 'turn_start'){
      llmAppending = false; llmTextEl.textContent = 'Sun raha hoon...';
      timingEl.textContent = 'STT — · LLM — · Maya —';
      if(d.lang) llmLangEl.textContent = d.lang;
    }
    else if(d.type === 'lang'){
      llmLangEl.textContent = d.lang || '—';
    }
    else if(d.type === 'timing'){ showTiming(d); }
    else if(d.type === 'llm'){
      showTiming(d);
      llmStateEl.textContent = (d.state || 'Gemma 12B') + (d.lang ? ' · ' + d.lang : '');
      llmStateEl.className = 'ready';
      llmLangEl.textContent = d.lang || '—';
      if(d.append){
        if(!llmAppending){ llmTextEl.textContent = ''; llmAppending = true; }
        if(d.text) llmTextEl.textContent += d.text;
      } else {
        llmAppending = false;
        if(d.text) llmTextEl.textContent = d.text;
      }
    }
  };
  });
}
startBtn.onclick = async () => {
  if(!ws || ws.readyState !== WebSocket.OPEN) await connect();
  ws.send('session');
  stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,sampleRate:16000,echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
  ac = new AudioContext({sampleRate:16000, latencyHint:'interactive'});
  const src = ac.createMediaStreamSource(stream);
  const workletSource = `
class PCMProcessor extends AudioWorkletProcessor {
  process(inputs){
    const input = inputs[0] && inputs[0][0];
    if(input && input.length) this.port.postMessage(Float32Array.from(input));
    return true;
  }
}
registerProcessor('pcm-processor', PCMProcessor);
`;
  workletUrl = URL.createObjectURL(new Blob([workletSource],{type:'application/javascript'}));
  await ac.audioWorklet.addModule(workletUrl);
  node = new AudioWorkletNode(ac,'pcm-processor');
  node.port.onmessage = e => {
    if(!ws || ws.readyState !== WebSocket.OPEN) return;
    const f = e.data;
    if(ttsPlaying){ ws.send(new Int16Array(f.length).buffer); return; }
    const pcm = new Int16Array(f.length);
    let power = 0;
    for(let i=0;i<f.length;i++){
      pcm[i] = Math.max(-32768, Math.min(32767, f[i]*32768));
      power += f[i]*f[i];
    }
    const voiced = Math.sqrt(power/f.length) > 0.02;
    loudRun = voiced ? loudRun + 1 : 0;
    if(tSpeech === null && loudRun >= 3) tSpeech = Date.now();
    ws.send(pcm.buffer);
  };
  src.connect(node); node.connect(ac.destination);
  statusEl.textContent = 'listening'; startBtn.disabled = true; stopBtn.disabled = false;
  t0 = Date.now(); tSpeech = null; loudRun = 0; firstMs = null; firstEl.textContent = 'first —';
  llmStateEl.textContent='Gemma 12B idle'; llmStateEl.className=''; llmLangEl.textContent='—'; llmTextEl.textContent='Final reply yahin aayega.'; timingEl.textContent='STT — · LLM — · Maya —'; stopTts(); llmAppending=false;
  clearInterval(timer);
  timer = setInterval(() => { const s=Math.floor((Date.now()-t0)/1000); clockEl.textContent=`${String(Math.floor(s/60)).padStart(2,'0')}:${String(s%60).padStart(2,'0')}`; },200);
};
stopBtn.onclick = () => {
  if(ws && ws.readyState === WebSocket.OPEN) ws.send('stop');
  stopTts(); llmAppending=false;
  if(node){ node.port.onmessage=null; node.disconnect(); node=null; }
  if(workletUrl){ URL.revokeObjectURL(workletUrl); workletUrl=null; }
  if(stream){ stream.getTracks().forEach(t=>t.stop()); stream=null; }
  if(ac){ ac.close(); ac=null; }
  clearInterval(timer); statusEl.textContent='stopped'; startBtn.disabled=false; stopBtn.disabled=true;
};
clearBtn.onclick = () => {
  if(ws && ws.readyState === WebSocket.OPEN) ws.send('clear');
  linesEl.innerHTML=''; current=null; lats=[]; rtf=[]; chunks=0; statsEl.textContent='-'; firstEl.textContent='first —'; firstMs=null;
  tSpeech=null; loudRun=0; clockEl.textContent='00:00';
  llmStateEl.textContent='Gemma 12B idle'; llmStateEl.className=''; llmLangEl.textContent='—'; llmTextEl.textContent='Final reply yahin aayega.'; timingEl.textContent='STT — · LLM — · Maya —'; stopTts(); llmAppending=false;
};
connect();
</script>
</body>
</html>"""


async def index(request):
    view = HTML.replace("const LOOKAHEAD = 1040;", f"const LOOKAHEAD = {LOOKAHEAD_MS};")
    view = view.replace("__ENGINE_LABEL__", ENGINE_LABEL)
    return web.Response(text=view, content_type="text/html")


async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, recognizer.reset)
    tts_tasks = set()
    partial = ""
    lang = ""
    turn_open = False
    voiced_ms = 0
    silence_ms = 0
    finalizing = False
    last_handoff_at = 0.0
    stats_tick = 0
    history = []
    locked_lang = ""
    lid_raw = ""
    turn_audio = []
    session_audio = []
    timings = {"stt": 0, "llm": 0, "tts": 0, "tts_first": 0, "tokens": 0}
    tts_sem = asyncio.Semaphore(1)

    async def speak_stream_text(text, lang_name):
        """Push Maya PCM chunks to the browser as soon as a sentence is ready."""
        if not text or not text.strip():
            return

        async def run():
            try:
                async with tts_sem:
                    code = LANG_CODES.get(lang_name, "en")
                    started = time.perf_counter()

                    async def on_chunk(pcm):
                        if ws.closed:
                            return
                        await ws.send_json({
                            "type": "tts_chunk",
                            "audio": base64.b64encode(pcm).decode("ascii"),
                            "sr": 24000,
                            "stt_ms": timings["stt"],
                            "llm_ms": timings["llm"],
                        })

                    first_ms, total_ms = await tts_client.speak_stream(text, code, on_chunk)
                    if not timings["tts_first"] or first_ms < timings["tts_first"]:
                        timings["tts_first"] = first_ms
                    timings["tts"] += total_ms
                    if not ws.closed:
                        await ws.send_json({"type": "timing", **timings})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print("tts error:", exc, flush=True)

        task = asyncio.create_task(run())
        tts_tasks.add(task)
        task.add_done_callback(tts_tasks.discard)

    async def finish_turn():
        nonlocal partial, lang, turn_open, voiced_ms, silence_ms, finalizing, last_handoff_at, locked_lang, lid_raw, turn_audio, session_audio
        if finalizing:
            return
        finalizing = True
        last_handoff_at = time.monotonic()
        # Interrupt old speech only; never kill the Maya server between turns.
        for task in list(tts_tasks):
            task.cancel()
        tts_tasks.clear()
        # Hand off the live transcript straight away — no STT finalize wait.
        full_text = partial.strip()
        if full_text:
            await loop.run_in_executor(None, recognizer.reset)
        else:
            # Nothing decoded yet: one last decode is the only useful fallback.
            finalize_started = time.perf_counter()
            finalized_text = await loop.run_in_executor(None, recognizer.finalize)
            timings["stt"] += int((time.perf_counter() - finalize_started) * 1000)
            full_text = supported_text(finalized_text or partial, locked_lang).strip()

        # Language is detected ONCE per session from the first <=10 s of audio.
        # Later turns never auto-switch: only an explicit user command does.
        change = parse_change(full_text)
        # A locked STT may only hear "langlis" — re-decode that turn unmasked
        # purely to catch an explicit language-change command.
        if (not change and recognizer is not None and turn_audio
                and CHANGE_HINT_RE.search(full_text)):
            raw_text = await loop.run_in_executor(
                None, recognizer.decode_unmasked, np.concatenate(turn_audio)
            )
            print("cmd re-decode:", repr(raw_text), flush=True)
            change = parse_change(raw_text)
        lid_conf, raw_label = 1.0, lid_raw
        if change:
            target, remainder = change
            if not target:
                target, lid_conf, raw_label = await loop.run_in_executor(
                    None, vaani_lid.detect,
                    np.concatenate(turn_audio) if turn_audio else np.empty(0, dtype=np.float32),
                )
            if target:
                locked_lang = target
                lid_raw = raw_label
                if recognizer is not None:
                    await loop.run_in_executor(None, recognizer.set_language, locked_lang)
                if not ws.closed:
                    await ws.send_json({
                        "type": "lang", "lang": locked_lang,
                        "raw": raw_label, "conf": round(lid_conf, 2),
                    })
            full_text = remainder
            if not full_text:
                confirmation = CONFIRM.get(locked_lang, "Language updated.")
                if not ws.closed:
                    await ws.send_json({"type": "final", "text": confirmation, "stage": "big-llm"})
                    await ws.send_json({
                        "type": "llm", "state": "Gemma 12B", "lang": locked_lang,
                        "text": confirmation,
                    })
                    await ws.send_json({"type": "timing", **timings})
                await speak_stream_text(confirmation, locked_lang)
                partial = ""
                turn_open = False
                voiced_ms = 0
                silence_ms = 0
                turn_audio = []
                finalizing = False
                return
        elif not locked_lang:
            lid_lang, lid_conf, raw_label = await loop.run_in_executor(
                None, vaani_lid.detect,
                np.concatenate(session_audio) if session_audio else np.empty(0, dtype=np.float32),
            )
            locked_lang = lid_lang or detect_language(full_text)
            lid_raw = raw_label
            if locked_lang and not ws.closed:
                await ws.send_json({
                    "type": "lang", "lang": locked_lang,
                    "raw": raw_label, "conf": round(lid_conf, 2),
                })
        lang = locked_lang
        if recognizer is not None:
            await loop.run_in_executor(None, recognizer.set_language, lang)
        turn_audio = []

        if full_text:
            buffer = ""
            answer_text = ""
            started = time.perf_counter()
            piece_count = 0
            try:
                large = await loop.run_in_executor(None, get_large)
                stream = large.generate_stream(full_text, lang, LLM_MAX_TOKENS, history)
                chunks = asyncio.Queue()

                def pump():
                    try:
                        for piece in stream:
                            loop.call_soon_threadsafe(chunks.put_nowait, piece)
                    except Exception as exc:
                        print("llm stream error:", exc, flush=True)
                    finally:
                        loop.call_soon_threadsafe(chunks.put_nowait, None)

                threading.Thread(target=pump, daemon=True).start()
                while True:
                    piece = await chunks.get()
                    if piece is None:
                        break
                    piece_count += 1
                    buffer += piece
                    answer_text += piece
                    timings["llm"] = int((time.perf_counter() - started) * 1000)
                    timings["tokens"] = piece_count
                    if not ws.closed:
                        await ws.send_json({
                            "type": "llm", "state": "Gemma 12B", "lang": lang,
                            "text": piece, "append": True,
                            "stt_ms": timings["stt"],
                            "llm_ms": int((time.perf_counter() - started) * 1000),
                        })
                    # First finished sentence goes to Maya immediately.
                    while True:
                        match = re.search(r"[।.!?]", buffer)
                        if not match:
                            break
                        sentence = buffer[:match.end()].strip()
                        buffer = buffer[match.end():].strip()
                        if sentence:
                            await speak_stream_text(sentence, lang)
                timings["llm"] = int((time.perf_counter() - started) * 1000)
                timings["tokens"] = large.last_tokens
                if answer_text.strip():
                    history.extend([
                        {"role": "user", "content": full_text},
                        {"role": "assistant", "content": answer_text.strip()},
                    ])
                    del history[:-HISTORY_TURNS * 2]
                if buffer.strip():
                    await speak_stream_text(buffer.strip(), lang)
            except Exception as exc:
                print("large gemma error:", exc, flush=True)
        elif not ws.closed:
            await ws.send_json({"type": "timing", **timings})
        if not ws.closed:
            await ws.send_json({
                "type": "final" if full_text else "stats",
                "text": full_text,
                "stage": "big-llm",
            })
        partial = ""
        lang = ""
        turn_open = False
        voiced_ms = 0
        silence_ms = 0
        finalizing = False

    while True:
        msg = await ws.receive()
        if msg.type == WSMsgType.BINARY:
            pcm = np.frombuffer(msg.data, dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
            chunk_ms = int(len(pcm) / 16)
            voiced = rms > 0.012
            if voiced:
                if not turn_open:
                    timings.update(stt=0, llm=0, tts=0, tts_first=0, tokens=0)
                    if not ws.closed:
                        await ws.send_json({"type": "turn_start", "lang": locked_lang})
                # User started talking again: interrupt any speech from the last reply.
                if tts_tasks:
                    for task in list(tts_tasks):
                        task.cancel()
                    tts_tasks.clear()
                turn_open = True
                voiced_ms += chunk_ms
                silence_ms = 0
                if len(turn_audio) < 160000:
                    turn_audio.append(pcm.astype(np.float32, copy=False))
                if not locked_lang and len(session_audio) < 160000:
                    session_audio.append(pcm.astype(np.float32, copy=False))
            elif turn_open:
                silence_ms += chunk_ms

            started = time.perf_counter()
            text, is_final = await loop.run_in_executor(None, recognizer.feed, pcm)
            text = supported_text(text, locked_lang)
            elapsed = time.perf_counter() - started
            ms, ratio = int(elapsed * 1000), round(elapsed / max(len(pcm) / 16000, 1e-6), 2)
            timings["stt"] += ms
            stats_tick += 1
            send_stats = stats_tick % 10 == 0
            if text:
                partial = text
                if not ws.closed:
                    await ws.send_json({"type": "final" if is_final else "partial", "text": text, "ms": ms, "rtf": ratio})
                if not locked_lang:
                    lang = detect_language(text)
            elif not ws.closed and send_stats:
                await ws.send_json({"type": "stats", "ms": ms, "rtf": ratio})

            # End-of-speech detection: fire the handoff as soon as the user goes quiet.
            stripped = partial.strip()
            complete = bool(stripped and COMPLETE_RE.search(stripped) and len(stripped) >= 8)
            if complete:
                end_ms = COMPLETE_SILENCE_MS
            else:
                end_ms = END_SILENCE_MS if voiced_ms < 2500 else LATE_SILENCE_MS
            ready = stripped or voiced_ms >= 1000
            if (turn_open and ready and not finalizing
                    and time.monotonic() - last_handoff_at > 1.0
                    and voiced_ms >= MIN_VOICED_MS
                    and silence_ms >= end_ms):
                await finish_turn()
        elif msg.type == WSMsgType.TEXT and msg.data in ("session", "clear"):
            history.clear()
            locked_lang = ""
            lid_raw = ""
            partial = ""
            lang = ""
            turn_open = False
            voiced_ms = 0
            silence_ms = 0
            finalizing = False
            last_handoff_at = 0.0
            turn_audio = []
            session_audio = []
            timings.update(stt=0, llm=0, tts=0, tts_first=0, tokens=0)
            for task in list(tts_tasks):
                task.cancel()
            tts_tasks.clear()
            await loop.run_in_executor(None, recognizer.reset)
            if recognizer is not None:
                await loop.run_in_executor(None, recognizer.set_language, "")
            if not ws.closed:
                await ws.send_json({"type": "lang", "lang": ""})
        elif msg.type == WSMsgType.TEXT and msg.data == "stop":
            await finish_turn()
            for task in list(tts_tasks):
                await asyncio.gather(task, return_exceptions=True)
            break
        elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
            break
    return ws


async def deepgram_ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    if not DEEPGRAM_KEY:
        await ws.send_json({"type": "final", "text": "DEEPGRAM_API_KEY missing"})
        await ws.close()
        return ws
    url = "wss://api.deepgram.com/v1/listen?model=nova-2&language=hi&smart_format=true&interim_results=true"
    headers = {"Authorization": "Token " + DEEPGRAM_KEY}
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(url, headers=headers) as upstream:
            async def relay():
                async for msg in upstream:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = msg.json()
                        alternatives = data.get("channel", {}).get("alternatives", [])
                        if alternatives:
                            text = alternatives[0].get("transcript", "").strip()
                            if text:
                                await ws.send_json({"type": "partial" if not data.get("is_final") else "final", "text": text})
            task = asyncio.create_task(relay())
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    await upstream.send_bytes(msg.data)
                elif msg.type == WSMsgType.TEXT and msg.data == "stop":
                    break
            task.cancel()
    await ws.close()
    return ws


async def health(request):
    return web.json_response({
        "status": "ok",
        "engine": ENGINE_LABEL,
        "models": dict(READY),
        "end_silence_ms": END_SILENCE_MS,
    })


async def warmup(app):
    """Load STT, TTS and LLM once and keep them resident until the process is killed."""
    loop = asyncio.get_running_loop()
    READY["stt"] = True

    async def _warm():
        for attempt in range(3):
            try:
                await loop.run_in_executor(None, tts_client.start)
                READY["tts"] = True
                print("maya TTS ready (kept loaded)", flush=True)
                break
            except Exception as exc:
                print(f"maya warmup attempt {attempt + 1} failed: {exc}", flush=True)
                await asyncio.sleep(3)
        for attempt in range(3):
            try:
                await loop.run_in_executor(None, vaani_lid.warm)
                READY["lid"] = True
                break
            except Exception as exc:
                print(f"lid warmup attempt {attempt + 1} failed: {exc}", flush=True)
                await asyncio.sleep(3)
        for attempt in range(3):
            try:
                await loop.run_in_executor(None, get_large)
                print("gemma LLM ready (kept loaded)", flush=True)
                break
            except Exception as exc:
                print(f"gemma warmup attempt {attempt + 1} failed: {exc}", flush=True)
                await asyncio.sleep(3)

    asyncio.create_task(_warm())


app = web.Application()
app.on_startup.append(warmup)
app.router.add_get("/", index)
app.router.add_get("/health", health)
app.router.add_get("/ws", ws_handler if ENGINE != "deepgram" else deepgram_ws_handler)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))

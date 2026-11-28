
import asyncio
import base64
import json
import subprocess
import threading
import time
import urllib.request

import aiohttp

BASE = "http://127.0.0.1:8080"
PYTHON = "/root/llmExp/maya-venv/bin/python"
CKPT = "/root/llmExp/models/maya2-native"
LOG = "/root/llmExp/maya.log"
VOICE = "Ahana"  # one fixed voice for every language


def _lang(lang):
    name = str(lang or "").lower()
    aliases = {
        "en": "en", "english": "en", "hi": "hi", "hindi": "hi",
        "gu": "gu", "gujarati": "gu", "te": "te", "telugu": "te",
        "ta": "ta", "tamil": "ta", "mr": "mr", "marathi": "mr",
        "kn": "kn", "kannada": "kn",
    }
    return aliases.get(name, "hi")


def _voice(lang):
    return VOICE

_SESSION = None
_SESSION_LOOP = None
_START_LOCK = threading.Lock()


async def _session():
    """Reuse the HTTP client only inside the event loop that created it."""
    global _SESSION, _SESSION_LOOP
    loop = asyncio.get_running_loop()
    if _SESSION is None or _SESSION.closed or _SESSION_LOOP is not loop:
        if _SESSION is not None and not _SESSION.closed:
            try:
                _SESSION.detach()
            except Exception:
                pass
        _SESSION = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180))
        _SESSION_LOOP = loop
    return _SESSION


class MayaTTSClient:
    def healthy(self):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as response:
                return response.status == 200
        except Exception:
            return False

    def start(self):
        """Start Maya once and keep it warm. Safe to call from many threads."""
        if self.healthy():
            return
        with _START_LOCK:
            if self.healthy():
                return
            subprocess.run(["pkill", "-f", "maya3.server"], check=False)
            command = (
                "cd /root/llmExp && setsid " + PYTHON + " -m maya3.server --ckpt " + CKPT +
                " --host 127.0.0.1 --port 8080 --max-seats 1 </dev/null >" + LOG + " 2>&1 &"
            )
            subprocess.run(command, shell=True, check=False)
            started = time.monotonic()
            for _ in range(180):
                time.sleep(0.25)
                if self.healthy():
                    print(f"maya ready in {time.monotonic() - started:.1f}s", flush=True)
                    return
            raise RuntimeError("Maya TTS health timeout")

    def stop(self):
        """Only for explicit shutdown. Never call this between conversation turns."""
        subprocess.run(["pkill", "-f", "maya3.server"], check=False)
        time.sleep(1)

    async def speak_stream(self, text, lang="hi", on_chunk=None):
        """Stream 24 kHz PCM as it is generated. Returns (first_audio_ms, total_ms)."""
        text = str(text or "").strip()
        if not text:
            return 0, 0
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.start)
        session = await _session()
        lang = _lang(lang)
        voice = _voice(lang)
        payload = {
            "input": text,
            "language": lang,
            "voice": voice,
            "response_format": "pcm",
        }
        started = time.perf_counter()
        first_ms = None
        async with session.post(BASE + "/v1/audio/speech", json=payload) as response:
            if response.status != 200:
                raise RuntimeError(f"maya tts HTTP {response.status}: {await response.text()}")
            async for chunk in response.content.iter_chunked(2400):
                if not chunk:
                    continue
                if first_ms is None:
                    first_ms = int((time.perf_counter() - started) * 1000)
                if on_chunk is not None:
                    await on_chunk(chunk)
        return first_ms or 0, int((time.perf_counter() - started) * 1000)

    def speak(self, text, lang="hi"):
        text = str(text or "").strip()
        if not text:
            return ""
        self.start()
        lang = _lang(lang)
        voice = _voice(lang)
        payload = json.dumps({
            "input": text,
            "language": lang,
            "voice": voice,
            "response_format": "wav",
        }).encode("utf-8")
        request = urllib.request.Request(
            BASE + "/v1/audio/speech",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            audio = response.read()
        return base64.b64encode(audio).decode("ascii")

    async def speak_async(self, text, lang="hi"):
        """Async TTS. Cancelling the task disconnects the client and cancels the Maya job."""
        text = str(text or "").strip()
        if not text:
            return ""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.start)
        session = await _session()
        lang = _lang(lang)
        voice = _voice(lang)
        payload = {
            "input": text,
            "language": lang,
            "voice": voice,
            "response_format": "wav",
        }
        started = time.perf_counter()
        async with session.post(BASE + "/v1/audio/speech", json=payload) as response:
            if response.status != 200:
                raise RuntimeError(f"maya tts HTTP {response.status}: {await response.text()}")
            audio = await response.read()
        print(f"maya tts {int((time.perf_counter()-started)*1000)}ms for {len(text)} chars", flush=True)
        return base64.b64encode(audio).decode("ascii")

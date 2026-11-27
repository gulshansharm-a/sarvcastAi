"""LiveKit agent: SraVaani STT + Gemma LLM + Maya TTS, with Silero VAD/turn detection."""

import asyncio
import json
import re
import threading
import time
import uuid
from difflib import SequenceMatcher

import numpy as np
import torch
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, AutoSubscribe, JobContext, RoomInputOptions, llm, stt, tts
from livekit.plugins import silero

from gemma_llm import LargeGemma, LANG_CODES, detect_language
from maya_tts import MayaTTSClient
from sravaani_torch import SraVaaniTorchLive
import vaani_lid

API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
LIVEKIT_URL = "ws://127.0.0.1:7880"

CHANGE_RE = re.compile(
    r"(?i)("
    r"language\s*(?:change|switch)|(?:change|switch)\s*(?:the\s*)?language|"
    r"चेंज\s*(?:लैंग\w*|लैग\w*|लै\w*|language|भाषा?|भा)|"
    r"चेन्ज\s*(?:लैंग\w*|लैग\w*|लै\w*|language|भाषा?|भा)|"
    r"लैंग\w*\s*(?:चेंज|चेन्ज|बदल)|लैग\w*\s*(?:चेंज|चेन्ज|बदल)|"
    r"ચેન્જ\s*(?:ભાષા?|લેંગ\w*|language)|"
    r"ભાષા?\s*(?:બદલ(?:ો|વી|વું|ાવ)?|ચેન્જ)|"
    r"ભા\s*(?:બદલ(?:ો|વી|વું|ાવ)?|ચેન્જ)|"
    r"भाषा?\s*(?:बदल(?:ो|व|वी|ने|ना|दो)?|चेंज|चेन्ज)|"
    r"भा\s*(?:बदल(?:ो|व|वी|ने|ना|दो)?|चेंज|चेन्ज)|"
    r"భా[షಷ]*\s*(?:బదలు|బదల|ಬದಲು)|"
    r"ಭಾ[ಷಶ]*\s*(?:ಬದಲು|ಬದಲ|బదలు)|"
    r"ভা\s*(?:বদল|চেঞ্জ)"
    r")"
)
# The exported STT often writes Gujarati commands in neighbouring scripts, so
# accept a command verb in any of them when deciding whether to re-decode.
CHANGE_VERB_RE = re.compile(
    r"(?i)(change|switch|बदल|બદલ|ಬದಲು|బదలు|चेंज|ચેન્જ|"
    r"लैंग|લેંગ|language|भाष|ભાષ|భా|ಭಾ)"
)
# Only commands pay for the full-buffer unmasked decode. Normal turns use the
# parallel streaming decoder and stay fast.
COMMAND_HINT_RE = re.compile(
    r"(?i)(change|switch|language|english|hindi|gujarati|"
    r"लै|લે|भाष|ભાષ|બદલ|ચેન્જ|गुज|ગુજ|ગજ|\bगु\b|\bता\b)"
)

TARGETS = (
    ("English", re.compile(
        r"(?i)(english|\b(?:E|En|Eng|Eg)\b|इंग्लिश|इंग्लीश|इंग|एंग्लिश|अंग्रेज़ी|अंग्रेजी|અંગ્રેજી|ઇંગ્લિશ|ઇંગ)"
    )),
    ("Hindi", re.compile(r"(?i)(hindi|हिंदी|हिन्दी|હિંદી)")),
    ("Gujarati", re.compile(r"(?i)(gujarati|गुजराती|ગુજરાતી)")),
)
TARGET_WORDS = {
    "English": ("english", "इंग्लिश", "ઇંગ્લિશ", "अंग्रेजी"),
    "Hindi": ("hindi", "हिंदी", "हिन्दी", "હિંદી"),
    "Gujarati": ("gujarati", "ગુજરાતી", "ગજરાતી", "ગુજરાટી", "गुजराती"),
}
CONFIRM = {
    "English": "Language changed to English.",
    "Hindi": "भाषा हिंदी हो गई।",
    "Gujarati": "ભાષા ગુજરાતી થઈ ગઈ.",
}

_MODEL_LOCK = threading.Lock()
_SHARED_STT = None
_SHARED_GEMMA = None


def prewarm_models():
    """Load every permanent GPU model inside the job process before audio arrives."""
    global _SHARED_STT, _SHARED_GEMMA
    with _MODEL_LOCK:
        if _SHARED_STT is None:
            print("prewarm: SraVaani 0.5 Live", flush=True)
            _SHARED_STT = SraVaaniTorchLive(device="cuda", lookahead_ms=0)
        if _SHARED_GEMMA is None:
            print("prewarm: Gemma 12B", flush=True)
            _SHARED_GEMMA = LargeGemma()
        print("prewarm: Vaani LID", flush=True)
        vaani_lid.warm()
        print("prewarm: complete", flush=True)


def normalize_lang(value):
    name = str(value or "").strip().lower()
    aliases = {
        "hi": "Hindi", "hindi": "Hindi", "हिंदी": "Hindi", "हिन्दी": "Hindi",
        "en": "English", "english": "English", "अंग्रेज़ी": "English", "अंग्रेजी": "English",
        "gu": "Gujarati", "gujarati": "Gujarati", "ગુજરાતી": "Gujarati",
    }
    return aliases.get(name, "")


def _script_language(text):
    """Strong script evidence from the *first* recognised utterance."""
    dev = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    guj = sum(1 for ch in text if 0x0A80 <= ord(ch) <= 0x0AFF)
    lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if guj >= 2 and guj >= dev:
        return "Gujarati"
    if dev >= 2:
        return "Hindi"
    if lat >= 2 and not dev and not guj:
        return "English"
    return ""


def _foreign_script(text, lang):
    """True when transcript contains a script the locked language cannot use."""
    for ch in text or "":
        code = ord(ch)
        if not (0x0900 <= code <= 0xAFFF):
            continue
        if lang == "Hindi" and not (0x0900 <= code <= 0x097F):
            return True
        if lang == "Gujarati" and not (0x0A80 <= code <= 0x0AFF):
            return True
        if lang == "English":
            return True
    return False


def _message_text(message):
    """LiveKit stores chat content as a list of strings, not a list of dicts."""
    raw = getattr(message, "raw_text_content", None)
    if raw:
        return raw
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    parts = []
    for item in content or []:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            parts.append(str(item.get("text") or item.get("content") or ""))
        else:
            parts.append(str(getattr(item, "text", "") or getattr(item, "content", "")))
    return "".join(parts)


def _target_from_text(text):
    """Find an allowed language even when STT misspells its Latin name."""
    for name, pattern in TARGETS:
        if pattern.search(text):
            return name
    best = None
    # Match Latin and Indic tokens; STT frequently misspells these names.
    for match in re.finditer(r"[A-Za-z\u0900-\u0AFF]{3,}", text, flags=re.IGNORECASE):
        token = match.group(0).lower()
        for name, aliases in TARGET_WORDS.items():
            for word in aliases:
                score = SequenceMatcher(None, token, word.lower()).ratio()
                if score >= 0.72 and (best is None or score > best[0]):
                    best = (score, name)
    return best[1] if best else ""


def _is_target_token(token):
    return bool(_target_from_text(token))


def is_command_like(text):
    text = str(text or "")
    if CHANGE_RE.search(text):
        return True
    # Fragmented/mistranscribed commands still keep a verb plus a hint.
    return bool(COMMAND_HINT_RE.search(text) and CHANGE_VERB_RE.search(text))


def _target_from_command_text(text):
    """Infer the requested language when STT mangles its name/script."""
    target = _target_from_text(text)
    if target:
        return target
    # SraVaani sometimes writes a Gujarati command in an adjoining script; a
    # single Gujarati character is still decisive for a change command.
    if any(0x0A80 <= ord(ch) <= 0x0AFF for ch in text or ""):
        return "Gujarati"
    if any(0x0900 <= ord(ch) <= 0x097F for ch in text or ""):
        return "Hindi"
    if re.search(r"(?i)\b(?:e|en|eng|eg)\b", text or ""):
        return "English"
    return ""


def parse_change(text):
    text = str(text or "")
    if not is_command_like(text):
        return None
    match = CHANGE_RE.search(text)
    # Even when the command verb is mistranscribed, keep text after the hint.
    start = match.end() if match else 0
    target = _target_from_command_text(text)
    # Everything before the command is previous conversation, not a new request.
    remainder = text[start:]
    for _, pattern in TARGETS:
        remainder = pattern.sub(" ", remainder)
    remainder = re.sub(
        r"(?i)\b[A-Za-z]{4,}\b",
        lambda token: " " if _is_target_token(token.group(0)) else token.group(0),
        remainder,
    )
    remainder = re.sub(
        r"(?i)\b(to|too|me|in|kar|do|and|में|मे|कर|करो|दो|અને|કરો|દો)\b", " ", remainder
    )
    # Leftover fragments of a mangled language name are not a user request.
    remainder = re.sub(r"[\u0900-\u0DFF]+", " ", remainder)
    remainder = re.sub(r"\s+", " ", remainder).strip(" ,.!?।ઃ")
    if len(re.sub(r"\W+", "", remainder, flags=re.UNICODE)) < 3:
        remainder = ""
    return normalize_lang(target), remainder


async def publish(room, payload):
    if room is None:
        return
    try:
        await room.local_participant.publish_data(
            json.dumps(payload).encode("utf-8"), topic="sra"
        )
    except Exception as exc:
        print("publish error:", exc, flush=True)


class LockedStream(stt.RecognizeStream):
    """Real-time SraVaani stream; script lock + explicit language change."""

    def __init__(self, *, engine, conn_options):
        super().__init__(stt=engine, conn_options=conn_options, sample_rate=16000)
        self.engine = engine
        self.segment_audio = []
        self.recent_audio = []
        self.full_text = ""
        self.last_text = ""
        self.request_id = str(uuid.uuid4())
        self.turn_started = None
        self.work_ms = 0
        self._lid_ready = False
        self._lid_candidate = ""
        self._lid_confidence = 0.0
        self.pending_command = 0
        self._lid_warm_task = asyncio.create_task(self._warm_lid())

    async def _warm_lid(self):
        await asyncio.to_thread(self.engine.lid.warm)
        self._lid_ready = True

    async def _lock_from_audio(self):
        """Collect a LID hint, but only commit it when no transcript is available."""
        if self.engine.lang or not self._lid_ready:
            return
        chunks = self.engine.lid_audio or self.segment_audio
        if not chunks:
            return
        audio = np.concatenate(chunks)
        # Silence/noise must never lock the session (Vaani LID calls it Hindi).
        if float(np.sqrt(np.mean(np.square(audio)))) < 0.01:
            return
        detected, confidence, raw = await asyncio.to_thread(self.engine.lid.detect, audio)
        detected = normalize_lang(detected)
        if detected:
            self._lid_candidate = detected
            self._lid_confidence = confidence
            self.engine.lid_audio = []
            self.engine.lid_samples = 0
        print(
            f"LID candidate: {detected or 'unsupported'} "
            f"({confidence:.2f}, raw {raw})",
            flush=True,
        )

    def _lock_from_text(self, text):
        """One-time language lock from the first real transcript."""
        if self.engine.lang:
            return
        detected = _script_language(text) or self._lid_candidate
        if detected:
            self.engine.set_language(detected)
            self.engine.lid_audio = []
            self.engine.lid_samples = 0

    def _event(self, kind, text):
        data = stt.SpeechData(
            language=LANG_CODES.get(self.engine.lang, "hi"),
            text=text,
            confidence=1.0,
        )
        return stt.SpeechEvent(
            type=kind,
            request_id=self.request_id,
            alternatives=[data],
        )

    async def _run(self):
        engine = self.engine
        await asyncio.to_thread(engine._ensure)
        loop = asyncio.get_running_loop()
        while True:
            item = await self._input_ch.recv()
            if item is None:
                break
            if isinstance(item, stt.RecognizeStream._FlushSentinel):
                flush_at = time.perf_counter()
                print(f"STT flush received, frames={len(self.segment_audio)}", flush=True)
                await self._lock_from_audio()
                final_started = time.perf_counter()
                final = await asyncio.to_thread(engine.finalize)
                self.work_ms += int((time.perf_counter() - final_started) * 1000)
                text = (final or self.full_text).strip()
                self._lock_from_text(text)
                if not engine.lang and self._lid_candidate:
                    engine.set_language(self._lid_candidate)
                change = parse_change(text)
                if change and not change[0]:
                    change = None
                # Raw stream runs in parallel with the masked one; this finalize
                # is essentially free and catches commands the mask suppresses.
                raw_text = await asyncio.to_thread(engine.finalize_raw)
                raw_change = parse_change(raw_text)
                print("raw final:", repr(raw_text), flush=True)
                if raw_change and raw_change[0]:
                    text = raw_text
                    change = raw_change
                    print("raw change command:", repr(raw_text), flush=True)
                command_like = (
                    is_command_like(text)
                    or is_command_like(raw_text)
                    or self.pending_command > 0
                )
                partial_command = False
                if not change and command_like:
                    # LID is ~100 ms; a full re-decode of the buffer was seconds.
                    audio = np.concatenate(
                        self.segment_audio[-200:] or self.recent_audio[-200:]
                    )
                    detected, confidence, raw = await asyncio.to_thread(
                        engine.lid.detect, audio
                    )
                    detected = normalize_lang(detected)
                    print(
                        f"command LID: {detected or 'unsupported'} "
                        f"({confidence:.2f}, raw {raw})",
                        flush=True,
                    )
                    if detected and confidence >= 0.55:
                        change = (detected, "")
                        text = text or raw_text
                    else:
                        # Mangled scripts still carry a decisive character.
                        fallback = _target_from_command_text(
                            text if is_command_like(text) else raw_text
                        )
                        if fallback:
                            change = (fallback, "")
                            text = text or raw_text
                        else:
                            partial_command = True
                if change and change[0]:
                    engine.set_language(change[0])
                    self.recent_audio = []
                    self.pending_command = 0
                    partial_command = False
                elif partial_command:
                    self.pending_command = 2
                elif self.pending_command > 0:
                    self.pending_command -= 1
                if text and not partial_command:
                    self._event_ch.send_nowait(
                        self._event(stt.SpeechEventType.FINAL_TRANSCRIPT, text)
                    )
                    # Report wall-clock time from end of speech to final text.
                    # Cumulative GPU work during speech is kept separately.
                    stt_ms = int((time.perf_counter() - flush_at) * 1000)
                    print(
                        "STT final:", repr(text), "ms", stt_ms,
                        "work_ms", self.work_ms, flush=True,
                    )
                    await publish(engine.room, {
                        "type": "stt", "text": text, "ms": stt_ms,
                        "work_ms": self.work_ms, "lang": engine.lang,
                    })
                elif partial_command:
                    print("suppressed partial language command:", repr(text), flush=True)
                self.segment_audio = []
                self.full_text = ""
                self.last_text = ""
                self.turn_started = None
                self.work_ms = 0
                self.request_id = str(uuid.uuid4())
                continue

            pcm = np.frombuffer(item.data, dtype="<i2").reshape(-1).astype(np.float32) / 32768.0
            if pcm.size == 0:
                continue
            if self.turn_started is None:
                self.turn_started = time.monotonic()
            self.segment_audio.append(pcm)
            if len(self.segment_audio) > 500:
                self.segment_audio = self.segment_audio[-500:]
            self.recent_audio.append(pcm)
            if len(self.recent_audio) > 400:
                self.recent_audio = self.recent_audio[-400:]
            if not engine.lang:
                engine.lid_audio.append(pcm)
                engine.lid_samples += pcm.size
                if engine.lid_samples >= 160000:
                    await self._lock_from_audio()
            feed_started = time.perf_counter()
            text, _ = await asyncio.to_thread(engine.feed, pcm)
            self.work_ms += int((time.perf_counter() - feed_started) * 1000)
            if text and text != self.last_text:
                self.full_text = text
                self.last_text = text
                if not engine.lang:
                    self._lock_from_text(text)
                self._event_ch.send_nowait(
                    self._event(stt.SpeechEventType.INTERIM_TRANSCRIPT, text)
                )


class LockedSTT(stt.STT):
    """SraVaani 0.5 live, language-locked from first <=10 s and on explicit change."""

    def __init__(self):
        super().__init__(capabilities=stt.STTCapabilities(
            streaming=True, interim_results=True, manual_flush=True
        ))
        self.lang = ""
        self.rec = None
        self.lid = vaani_lid
        self.lid_audio = []
        self.lid_samples = 0
        self.on_change = None
        self.room = None
        self._rec_lock = threading.Lock()

    def set_language(self, lang):
        lang = normalize_lang(lang)
        if not lang or lang == self.lang:
            return
        self.lang = lang
        if self.rec is not None:
            with self._rec_lock:
                self.rec.set_language(lang)
        if self.on_change is not None:
            self.on_change(lang)
        print(f"STT language: {lang}", flush=True)

    def feed(self, pcm):
        with self._rec_lock:
            return self.rec.feed(pcm)

    def finalize(self):
        with self._rec_lock:
            return self.rec.finalize()

    def finalize_raw(self):
        with self._rec_lock:
            return self.rec.finalize_raw()

    def decode_unmasked(self, pcm):
        with self._rec_lock:
            return self.rec.decode_unmasked(pcm)

    def _ensure(self):
        if self.rec is None:
            self.rec = _SHARED_STT
            if self.rec is None:
                self.rec = SraVaaniTorchLive(device="cuda", lookahead_ms=0)
        with self._rec_lock:
            self.rec.set_language(self.lang)

    def stream(self, *, language=None, conn_options=None, **kwargs):
        return LockedStream(engine=self, conn_options=conn_options)

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        # Kept for completeness; the streaming path is used by AgentSession.
        self._ensure()
        frames = buffer if isinstance(buffer, list) else [buffer]
        pcm = np.concatenate([
            np.frombuffer(f.data, dtype="<i2").reshape(-1) for f in frames
        ]).astype(np.float32) / 32768.0
        await self._lock_from_audio_stub(pcm)
        wav = torch.as_tensor(pcm, dtype=torch.float32).reshape(-1)
        text = str((await asyncio.to_thread(self.rec.model.transcribe, [wav]))[0]).strip()
        if not self.lang and text:
            self.set_language(normalize_lang(detect_language(text)) or "Hindi")
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=str(uuid.uuid4()),
            alternatives=[stt.SpeechData(
                language=LANG_CODES.get(self.lang, "hi"), text=text, confidence=1.0
            )],
        )

    async def _lock_from_audio_stub(self, pcm):
        if self.lang:
            return
        self.lid_audio.append(pcm)
        detected, _, raw = await asyncio.to_thread(self.lid.detect, np.concatenate(self.lid_audio))
        detected = normalize_lang(detected)
        if detected:
            self.set_language(detected)
        print(f"LID: {detected or 'unsupported'} (raw {raw})", flush=True)


class GemmaStream(llm.LLMStream):
    def __init__(self, *, engine, chat_ctx, tools, conn_options):
        super().__init__(engine, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)
        self.engine = engine

    async def _run(self):
        user_text = ""
        for message in reversed(self._chat_ctx.messages()):
            if message.role == "user":
                user_text = _message_text(message)
                break
        change = parse_change(user_text)
        if change:
            target, remainder = change
            if target:
                self.engine.stt.set_language(target)
                self.engine.lang = target
                user_text = remainder
        if not user_text.strip():
            user_text = CONFIRM.get(self.engine.lang, "Okay.")
        print("LLM input:", repr(user_text), "lang:", self.engine.lang, flush=True)
        started = time.perf_counter()
        model = await asyncio.to_thread(self.engine.get_model)
        # Shorter context = faster first token; still enough for follow-ups.
        history = self.engine.history[-6:]
        stream = model.generate_stream(user_text, self.engine.lang, 60, history)
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        first_ms = None

        def pump():
            try:
                for piece in stream:
                    loop.call_soon_threadsafe(queue.put_nowait, piece)
            except Exception as exc:
                print("gemma stream error:", exc, flush=True)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=pump, daemon=True).start()
        answer = ""
        while True:
            piece = await queue.get()
            if piece is None:
                break
            answer += piece
            if first_ms is None:
                first_ms = int((time.perf_counter() - started) * 1000)
            self._event_ch.send_nowait(llm.ChatChunk(
                id=str(uuid.uuid4()),
                delta=llm.ChoiceDelta(role="assistant", content=piece),
            ))
        if answer.strip():
            self.engine.history.extend([
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": answer.strip()},
            ])
            del self.engine.history[:-24]
        await publish(self.engine.room, {
            "type": "llm", "text": answer.strip(), "ms": int((time.perf_counter() - started) * 1000),
            "first_ms": first_ms or 0,
        })


class GemmaLLM(llm.LLM):
    def __init__(self, speech_stt):
        super().__init__()
        self.stt = speech_stt
        self.lang = "Hindi"
        self.history = []
        self._model = None
        self._load_lock = threading.Lock()
        self.room = None

    def get_model(self):
        if self._model is None:
            self._model = _SHARED_GEMMA
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    self._model = LargeGemma()
                    print("Gemma ready (kept loaded)", flush=True)
        return self._model

    def chat(self, *, chat_ctx, tools=None, conn_options=None, **kwargs):
        return GemmaStream(
            engine=self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class MayaChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter):
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
            stream=False,
        )
        engine = self._tts
        lang = engine.stt.lang or "Hindi"
        code = LANG_CODES.get(lang, "hi")

        async def on_chunk(pcm):
            output_emitter.push(pcm)

        first_ms, total_ms = await engine.client.speak_stream(self.input_text, code, on_chunk)
        output_emitter.flush()
        await publish(engine.room, {
            "type": "tts", "text": self.input_text, "ms": total_ms, "first_ms": first_ms,
            "lang": lang,
        })


class MayaTTS(tts.TTS):
    def __init__(self, speech_stt):
        # LiveKit wraps non-streaming TTS with StreamAdapter for sentence-level playback.
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self.stt = speech_stt
        self.room = None
        self.client = MayaTTSClient()
        self.client.start()

    def synthesize(self, text, *, conn_options=None):
        return MayaChunkedStream(tts=self, input_text=text, conn_options=conn_options)


def setup(_proc):
    prewarm_models()


server = AgentServer(
    host="0.0.0.0",
    port=8081,
    job_executor_type=agents.JobExecutorType.THREAD,
    setup_fnc=setup,
    initialize_process_timeout=180,
)


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    speech_stt = LockedSTT()
    engine = GemmaLLM(speech_stt)
    voice = MayaTTS(speech_stt)
    speech_stt.room = engine.room = voice.room = ctx.room

    def on_language(lang):
        engine.lang = lang
        asyncio.create_task(publish(ctx.room, {"type": "lang", "lang": lang}))

    speech_stt.on_change = on_language
    vad = silero.VAD.load(
        min_speech_duration=0.08,
        min_silence_duration=0.18,
        prefix_padding_duration=0.08,
        activation_threshold=0.5,
    )
    session = AgentSession(
        stt=speech_stt,
        llm=engine,
        tts=voice,
        vad=vad,
        turn_handling={
            "turn_detection": "vad",
            "endpointing": {"min_delay": 0.08, "max_delay": 0.25},
            "interruption": {"enabled": True, "mode": "vad"},
        },
    )
    await session.start(
        Agent(instructions="Reply in at most two short sentences in the active language. No translation."),
        room=ctx.room,
        room_input_options=RoomInputOptions(close_on_disconnect=False),
    )


if __name__ == "__main__":
    prewarm_models()
    agents.cli.run_app(server)

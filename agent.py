"""LiveKit agent: realtime IndicConformer STT + Gemma LLM + Maya TTS.

The LiveKit VAD endpoint commits the utterance to the local IndicConformer
realtime service. Its CTC final (or sherpa English CTC) goes straight to Gemma;
there is no slow batch correction pass in the live path.
"""

import asyncio
import json
import os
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
from indicconformer_stt import ServiceSTT, warm_english
from maya_tts import MayaTTSClient
import vaani_lid

API_KEY = "API3mKLMzKmEjFa"
API_SECRET = "CnxjlCQQugmsLDXnxer1SRJeG3tR3EAlfPcIWKrqenuB"
LIVEKIT_URL = "ws://127.0.0.1:7880"

# Default is the real-time path. Core is kept for offline/benchmark comparison
# and can be enabled as a non-blocking correction with STT_CORE_CORRECT=1.
STT_CORE_CORRECT = os.getenv("STT_CORE_CORRECT", "0") == "1"
TAIL_PAD_MS = int(os.getenv("STT_TAIL_PAD_MS", "250"))
VAD_SILENCE_S = float(os.getenv("STT_VAD_SILENCE_MS", "180")) / 1000.0
ENDPOINT_MIN_S = float(os.getenv("STT_ENDPOINT_MIN_MS", "20")) / 1000.0
ENDPOINT_MAX_S = float(os.getenv("STT_ENDPOINT_MAX_MS", "60")) / 1000.0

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
    r"(?i)(change|switch|language|english|hindi|gujarati|telugu|tamil|marathi|kannada|"
    r"लै|લે|भाष|ભાષ|બદલ|ચેન્જ|गुज|ગુજ|ગજ|\bगु\b|"
    r"తెలుగు|தமிழ்|मराठी|ಕನ್ನಡ|\bता\b)"
)

TARGETS = (
    ("English", re.compile(
        r"(?i)(english|\b(?:E|En|Eng|Eg)\b|इंग्लिश|इंग्लीश|इंग|एंग्लिश|अंग्रेज़ी|अंग्रेजी|અંગ્રેજી|ઇંગ્લિશ|ઇંગ)"
    )),
    ("Hindi", re.compile(r"(?i)(hindi|हिंदी|हिन्दी|હિંદી)")),
    ("Gujarati", re.compile(r"(?i)(gujarati|गुजराती|ગુજરાતી)")),
    ("Telugu", re.compile(r"(?i)(telugu|తెలుగు)")),
    ("Tamil", re.compile(r"(?i)(tamil|தமிழ்)")),
    ("Marathi", re.compile(r"(?i)(marathi|मराठी)")),
    ("Kannada", re.compile(r"(?i)(kannada|ಕನ್ನಡ)")),
)
TARGET_WORDS = {
    "English": ("english", "इंग्लिश", "ઇંગ્લિશ", "अंग्रेजी"),
    "Hindi": ("hindi", "हिंदी", "हिन्दी", "હિંદી"),
    "Gujarati": ("gujarati", "ગુજરાતી", "ગજરાતી", "ગુજરાટી", "गुजराती"),
    "Telugu": ("telugu", "తెలుగు"),
    "Tamil": ("tamil", "தமிழ்"),
    "Marathi": ("marathi", "मराठी"),
    "Kannada": ("kannada", "ಕನ್ನಡ"),
}
CONFIRM = {
    "English": "Language changed to English.",
    "Hindi": "भाषा हिंदी हो गई।",
    "Gujarati": "ભાષા ગુજરાતી થઈ ગઈ.",
    "Telugu": "భాష తెలుగు మారింది.",
    "Tamil": "மொழி தமிழ் மாறியது.",
    "Marathi": "भाषा मराठी झाली.",
    "Kannada": "ಭಾಷೆ ಕನ್ನಡ ಆಯಿತು.",
}
# Tiny backchannels get an instant canned reply instead of a 2 s LLM turn.
QUICK = {
    "English": "Yes, go ahead.",
    "Hindi": "हाँ, बोलिए?",
    "Gujarati": "હા, બોલો?",
    "Telugu": "అవును, చెప్పండి?",
    "Tamil": "ஆம், சொல்லுங்கள்?",
    "Marathi": "हो, बोला?",
    "Kannada": "ಹೌದು, ಹೇಳಿ?",
}

_MODEL_LOCK = threading.Lock()
_ACTIVE_ROOMS = set()
_ROOM_LOCK = threading.Lock()
_SHARED_STT = None
_SHARED_INDIC = None
_SHARED_GEMMA = None

CODE_TO_NAME = {
    "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil",
    "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada",
}


def prewarm_models():
    """Load every permanent GPU model inside the job process before audio arrives."""
    global _SHARED_GEMMA
    with _MODEL_LOCK:
        # Vaani LID is intentionally not warmed: its audio features do not survive
        # LiveKit's Opus/resample/AGC path reliably. The UI/voice command selects
        # the language explicitly before speech reaches the ASR service.
        print("prewarm: sherpa English CTC", flush=True)
        warm_english()
        if _SHARED_GEMMA is None:
            print("prewarm: Gemma 12B", flush=True)
            _SHARED_GEMMA = LargeGemma()
            # The first generate call pays CUDA kernel/allocator setup (~400 ms).
            # Burn it at boot so the first user turn is as fast as the rest.
            try:
                list(_SHARED_GEMMA.generate_stream("warmup", "English", 1, []))
            except Exception as exc:
                print("gemma warmup:", exc, flush=True)
        print("prewarm: complete", flush=True)


def normalize_lang(value):
    name = str(value or "").strip().lower()
    aliases = {
        "hi": "Hindi", "hindi": "Hindi", "हिंदी": "Hindi", "हिन्दी": "Hindi",
        "en": "English", "english": "English", "अंग्रेज़ी": "English", "अंग्रेजी": "English",
        "gu": "Gujarati", "gujarati": "Gujarati", "ગુજરાતી": "Gujarati",
        "te": "Telugu", "telugu": "Telugu", "తెలుగు": "Telugu",
        "ta": "Tamil", "tamil": "Tamil", "தமிழ்": "Tamil",
        "mr": "Marathi", "marathi": "Marathi", "मराठी": "Marathi",
        "kn": "Kannada", "kannada": "Kannada", "ಕನ್ನಡ": "Kannada",
    }
    return aliases.get(name, CODE_TO_NAME.get(name, ""))


def _script_language(text):
    """Unambiguous script evidence. Devanagari is left to LID (Hindi vs Marathi)."""
    counts = {
        "Gujarati": sum(1 for ch in text if 0x0A80 <= ord(ch) <= 0x0AFF),
        "Tamil": sum(1 for ch in text if 0x0B80 <= ord(ch) <= 0x0BFF),
        "Telugu": sum(1 for ch in text if 0x0C00 <= ord(ch) <= 0x0C7F),
        "Kannada": sum(1 for ch in text if 0x0C80 <= ord(ch) <= 0x0CFF),
    }
    best = max(counts, key=counts.get)
    if counts[best] >= 2:
        return best
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if latin >= 2 and not any(counts.values()):
        return "English"
    return ""


_SCRIPT_RANGES = {
    "Hindi": (0x0900, 0x097F),
    "Marathi": (0x0900, 0x097F),
    "Gujarati": (0x0A80, 0x0AFF),
    "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF),
}


def _foreign_script(text, lang):
    """True when transcript contains an Indic script the locked language cannot use."""
    if lang == "English":
        return any(0x0900 <= ord(ch) <= 0x0DFF for ch in text or "")
    span = _SCRIPT_RANGES.get(lang)
    if span is None:
        return False
    start, end = span
    for ch in text or "":
        code = ord(ch)
        if 0x0900 <= code <= 0x0DFF and not (start <= code <= end):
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
        self._lid_attempts = 0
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
        # A low-confidence label (short clip, leading silence, noise) must not
        # lock the session to the wrong script. The transcript's script is the
        # fallback; clear English is caught here with high confidence.
        self.engine.lid_samples = 0
        if detected and confidence < 0.55:
            detected = ""
        if detected:
            self._lid_candidate = detected
            self._lid_confidence = confidence
            self.engine.lid_audio = []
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
            language=LANG_CODES.get(self.engine.lang) or LANG_CODES.get(
                self._lid_candidate, "hi"
            ),
            text=text,
            confidence=1.0,
        )
        return stt.SpeechEvent(
            type=kind,
            request_id=self.request_id,
            alternatives=[data],
        )

    async def _core_check(self, audio, lang_code, stream_text, flush_at):
        """Optional background comparison; never feeds the live LLM path."""
        engine = self.engine
        try:
            core_text, detected_code, core_ms, core_conf = await asyncio.to_thread(
                engine.finalize_indic, audio, lang_code
            )
            print(
                f"Core correction (background): {core_text!r} code={detected_code or '-'} "
                f"lid_conf={core_conf:.2f} core_ms={core_ms} stream={stream_text!r}",
                flush=True,
            )
            await publish(engine.room, {
                "type": "stt_correction", "text": core_text, "ms": core_ms,
                "stream_text": stream_text, "lang": engine.lang,
                "engine": "indic-transcribe-core-8bit",
                "since_flush_ms": int((time.perf_counter() - flush_at) * 1000),
            })
        except Exception as exc:
            print("Core correction error:", exc, flush=True)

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
                # No LID wait here: it would add 50-200 ms to every turn. The
                # periodic in-speech lock and script evidence handle language.
                audio = np.concatenate(self.segment_audio or self.recent_audio)
                explicit_code = LANG_CODES.get(engine.lang) if engine.lang else None
                if not explicit_code and self._lid_candidate:
                    explicit_code = LANG_CODES.get(self._lid_candidate)
                if explicit_code not in ALLOWED_CODES:
                    explicit_code = None
                # The CTC stream has already decoded during speech. Flush its
                # lookahead with a tiny zero tail, then hand this straight to
                # the LLM. This is the only path that feeds Gemma.
                tail_started = time.perf_counter()
                tail_text = await asyncio.to_thread(engine.flush_tail)
                tail_ms = int((time.perf_counter() - tail_started) * 1000)
                draft_text = (tail_text or await asyncio.to_thread(engine.current_text)).strip()
                raw_text = (await asyncio.to_thread(engine.finalize_raw) or "").strip()
                await asyncio.to_thread(engine.finalize)  # reset masked stream
                text = (draft_text or raw_text or self.full_text).strip()
                print(
                    f"Stream final: {text!r} tail_ms={tail_ms} "
                    f"draft={draft_text!r} raw={raw_text!r}",
                    flush=True,
                )
                if not engine.lang:
                    detected_name = _script_language(text) or (
                        self._lid_candidate
                        if self._lid_confidence >= 0.55 else ""
                    )
                    if detected_name:
                        engine.set_language(detected_name)
                if STT_CORE_CORRECT and engine.indic is not None:
                    asyncio.create_task(
                        self._core_check(audio.copy(), explicit_code, text, flush_at)
                    )
                change = parse_change(text)
                if change and not change[0]:
                    change = None
                raw_change = parse_change(raw_text)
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
                    command_audio = audio[-160000:]
                    detected, confidence, raw = await asyncio.to_thread(
                        engine.lid.detect, command_audio
                    )
                    detected = normalize_lang(detected)
                    print(
                        f"command LID: {detected or 'unsupported'} "
                        f"({confidence:.2f}, raw {raw})",
                        flush=True,
                    )
                    if detected:
                        change = (detected, "")
                        text = text or raw_text
                    else:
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
                    stt_ms = int((time.perf_counter() - flush_at) * 1000)
                    print(
                        "STT final:", repr(text), "ms", stt_ms,
                        "tail_ms", tail_ms, "work_ms", self.work_ms, flush=True,
                    )
                    await publish(engine.room, {
                        "type": "stt", "text": text, "ms": stt_ms,
                        "tail_ms": tail_ms, "work_ms": self.work_ms,
                        "lang": engine.lang,
                        "engine": "sravaani-0.5-live-streaming",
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
                # LID runs during speech (2 s, then 5 s, then 10 s). Never at
                # the VAD endpoint: that would add latency to every turn.
                lid_thresholds = (32000, 80000, 160000)
                if (
                    self._lid_attempts < len(lid_thresholds)
                    and engine.lid_samples >= lid_thresholds[self._lid_attempts]
                ):
                    self._lid_attempts += 1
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
    """SraVaani CTC streaming transcript; Core is optional background only."""

    def __init__(self):
        super().__init__(capabilities=stt.STTCapabilities(
            streaming=True, interim_results=True, manual_flush=True
        ))
        self.lang = ""
        self.rec = None
        self.indic = None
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

    def current_text(self):
        with self._rec_lock:
            return self.rec.current_text()

    def flush_tail(self, ms=None):
        """Flush the CTC lookahead with a short zero tail at the VAD endpoint.

        SraVaani emits cumulative text during speech; without this pad the last
        word is often still inside the chunk window when the endpoint arrives.
        0.4 s costs ~100-250 ms and recovers the final word(s).
        """
        ms = TAIL_PAD_MS if ms is None else int(ms)
        pad = np.zeros(int(ms * 16), dtype=np.float32)  # 16 samples/ms at 16 kHz
        last = ""
        for start in range(0, pad.size, 320):
            text, _ = self.feed(pad[start:start + 320])
            if text:
                last = text
        return last

    def decode_unmasked(self, pcm):
        with self._rec_lock:
            return self.rec.decode_unmasked(pcm)

    def finalize_indic(self, pcm, lang_code=None):
        """Decode a completed utterance with Core, immediately after VAD endpoint."""
        global _SHARED_INDIC
        if self.indic is None:
            if _SHARED_INDIC is None:
                _SHARED_INDIC = IndicTranscribeEngine(device="cuda")
            self.indic = _SHARED_INDIC
        return self.indic.transcribe(pcm, lang_code)

    def _ensure(self):
        if self.rec is None:
            self.rec = _SHARED_STT
            if self.rec is None:
                self.rec = SraVaaniTorchLive(device="cuda", lookahead_ms=0)
        if self.indic is None:
            self.indic = _SHARED_INDIC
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
        if not change and len(user_text.strip()) <= 3:
            quick = QUICK.get(self.engine.lang, "Yes?")
            self._event_ch.send_nowait(llm.ChatChunk(
                id=str(uuid.uuid4()),
                delta=llm.ChoiceDelta(role="assistant", content=quick),
            ))
            await publish(self.engine.room, {
                "type": "llm", "text": quick, "ms": 0, "first_ms": 0, "quick": True,
            })
            return
        model = await asyncio.to_thread(self.engine.get_model)
        # Keep the recent conversation intact. Cutting this to two turns is what
        # made stories and follow-ups lose context. Bounded to 16 messages (8
        # turns) when appended below, so prefill stays predictable. Output is
        # deliberately short so the turn finishes before the next utterance.
        history = list(self.engine.history[-16:])
        stream = model.generate_stream(user_text, self.engine.lang, 24, history)
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        first_ms = None
        depth = 0

        def cleaned(piece):
            nonlocal depth
            out = []
            for ch in piece:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(0, depth - 1)
                elif depth == 0:
                    out.append(ch)
            text = "".join(out)
            # Drop English-only fragments such as a trailing "I" or a translated
            # gloss that slipped past the prompt. Indic scripts all live in this
            # Unicode band; English replies are left untouched.
            if self.engine.lang != "English" and not any(
                0x0900 <= ord(c) <= 0x0DFF for c in text
            ):
                return ""
            return text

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
            piece = cleaned(piece)
            if not piece:
                continue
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
            del self.engine.history[:-16]
        await publish(self.engine.room, {
            "type": "llm", "text": answer.strip(), "ms": int((time.perf_counter() - started) * 1000),
            "first_ms": first_ms or 0,
        })


class GemmaLLM(llm.LLM):
    def __init__(self, speech_stt):
        super().__init__()
        self.stt = speech_stt
        self.lang = "Gujarati"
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
        lang = engine.stt.lang or "Gujarati"
        code = LANG_CODES.get(lang, "hi")

        async def on_chunk(pcm):
            output_emitter.push(pcm)
            # First audio is out; now the deferred background ASR correction can
            # use the GPU without slowing down this turn's first word.
            engine.stt.signal_first_audio()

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
    # A stale LiveKit dispatch can deliver two jobs for the same room. Only one
    # agent may own the conversation, otherwise two STT locks fight each other.
    with _ROOM_LOCK:
        if ctx.room.name in _ACTIVE_ROOMS:
            print(f"duplicate dispatch ignored: {ctx.room.name}", flush=True)
            return
        _ACTIVE_ROOMS.add(ctx.room.name)
    try:
        speech_stt = ServiceSTT()
        engine = GemmaLLM(speech_stt)
        voice = MayaTTS(speech_stt)
        speech_stt.room = engine.room = voice.room = ctx.room
        connected = False

        def on_language(lang):
            # One switch drives all three stages: STT session language code,
            # Gemma reply language, and Maya voice (read at speak time).
            engine.lang = lang
            if connected:
                asyncio.create_task(publish(ctx.room, {"type": "lang", "lang": lang}))

        speech_stt.on_change = on_language

        def on_correction(final_text, partial_text):
            # The reply was already spoken from the partial transcript. Fix only
            # the stored user turn so the next reply has correct context; never
            # re-speak, which would double the audio.
            for i in range(len(engine.history) - 1, -1, -1):
                if (engine.history[i]["role"] == "user"
                        and engine.history[i]["content"] == partial_text):
                    engine.history[i]["content"] = final_text
                    break
            asyncio.create_task(publish(ctx.room, {
                "type": "stt_corrected", "partial": partial_text,
                "text": final_text, "lang": engine.lang,
            }))

        speech_stt.on_correction = on_correction
        speech_stt.set_language(os.getenv("STT_DEFAULT_LANG", "Gujarati"))

        def on_participant(participant):
            # A new joiner means a new conversation. The 12B weights stay loaded
            # in VRAM; only this session's transcript history is discarded so an
            # old topic cannot leak into the new conversation.
            if len(ctx.room.remote_participants) <= 1:
                engine.history.clear()
                print("new conversation: context reset", flush=True)

        def on_data(packet):
            try:
                message = json.loads(bytes(packet.data).decode("utf-8"))
            except Exception:
                return
            if message.get("type") == "set_lang":
                lang = normalize_lang(message.get("lang"))
                if lang:
                    speech_stt.set_language(lang)

        ctx.room.on("data_received", on_data)
        ctx.room.on("participant_connected", on_participant)
        await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
        connected = True
        vad = silero.VAD.load(
            min_speech_duration=0.06,
            # Full-duplex feel needs a short endpoint. The partial transcript is
            # emitted as soon as silence is detected, so keep this tight but not
            # so tight that a normal pause cuts a sentence in half.
            min_silence_duration=VAD_SILENCE_S,
            prefix_padding_duration=0.03,
            activation_threshold=0.5,
        )
        session = AgentSession(
            stt=speech_stt,
            llm=engine,
            tts=voice,
            vad=vad,
            turn_handling={
                "turn_detection": "vad",
                "endpointing": {"min_delay": ENDPOINT_MIN_S, "max_delay": ENDPOINT_MAX_S},
                "interruption": {"enabled": True, "mode": "vad"},
            },
        )
        await session.start(
            Agent(instructions="Be a warm, natural voice companion. Remember earlier turns, stay on the current topic, and give real answers instead of generic disclaimers. Reply only in the active language."),
            room=ctx.room,
            room_input_options=RoomInputOptions(close_on_disconnect=False),
        )
    finally:
        with _ROOM_LOCK:
            _ACTIVE_ROOMS.discard(ctx.room.name)


if __name__ == "__main__":
    prewarm_models()
    agents.cli.run_app(server)

"""LiveKit STT adapter for the local IndicConformer realtime ASR service.

Indic speech goes over the service's native WebSocket as exact 20 ms PCM16
frames.  The LiveKit VAD owns endpointing: when it fires we send ``input.commit``
and feed the returned CTC final straight to the LLM.  English has no supported
code in the IndicConformer checkpoint, so it uses the local sherpa INT8 CTC
model instead.  There is no 2-second correction pass anywhere in this path.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from typing import Any

import numpy as np
import websockets
from livekit.agents import stt

from gemma_llm import LANG_CODES

ASR_WS_URL = os.getenv("ASR_WS_URL", "ws://127.0.0.1:18100/v1/realtime/native")
ASR_MODE = os.getenv("ASR_MODE", "latency")
DEFAULT_LANG = os.getenv("STT_DEFAULT_LANG", "Gujarati")
FRAME_BYTES = 640  # 20 ms * 16 kHz * 2 bytes
SAMPLE_RATE = 16000
FINAL_TIMEOUT_S = float(os.getenv("ASR_FINAL_TIMEOUT_S", "2.0"))
EN_MODEL_DIR = os.getenv("SHERPA_EN_MODEL_DIR", "/root/sarvcastAi/models/sherpa-en")

CODE_TO_NAME = {
    "hi": "Hindi", "en": "English", "te": "Telugu", "ta": "Tamil",
    "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada",
}
NAME_ALIASES = {
    "english": "English", "en": "English",
    "hindi": "Hindi", "hi": "Hindi", "हिंदी": "Hindi", "हिन्दी": "Hindi",
    "gujarati": "Gujarati", "gu": "Gujarati", "ગુજરાતી": "Gujarati",
    "telugu": "Telugu", "te": "Telugu", "తెలుగు": "Telugu",
    "tamil": "Tamil", "ta": "Tamil", "தமிழ்": "Tamil",
    "marathi": "Marathi", "mr": "Marathi", "मराठी": "Marathi",
    "kannada": "Kannada", "kn": "Kannada", "ಕನ್ನಡ": "Kannada",
}
_SCRIPT_RANGES = {
    "Gujarati": (0x0A80, 0x0AFF),
    "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF),
}


def normalize_lang(value: Any) -> str:
    name = str(value or "").strip().lower()
    return NAME_ALIASES.get(name, CODE_TO_NAME.get(name, ""))


def code_for(value: Any) -> str:
    lang = normalize_lang(value) or normalize_lang(DEFAULT_LANG) or "Hindi"
    return LANG_CODES.get(lang, "hi")


def _script_language(text: str) -> str:
    counts = {
        name: sum(1 for ch in text or "" if start <= ord(ch) <= end)
        for name, (start, end) in _SCRIPT_RANGES.items()
    }
    best = max(counts, key=counts.get)
    if counts[best] >= 2:
        return best
    latin = sum(1 for ch in text or "" if ch.isascii() and ch.isalpha())
    if latin >= 3 and not any(counts.values()):
        return "English"
    return ""


def _foreign_script(text: str, code: str) -> bool:
    if code == "en":
        return any(0x0900 <= ord(ch) <= 0x0DFF for ch in text or "")
    span = {
        "hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F),
        "gu": (0x0A80, 0x0AFF), "ta": (0x0B80, 0x0BFF),
        "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF),
    }.get(code)
    if span is None:
        return False
    start, end = span
    return any(
        0x0900 <= ord(ch) <= 0x0DFF and not (start <= ord(ch) <= end)
        for ch in text or ""
    )


class EnglishRecognizer:
    """Local sherpa-onnx NeMo CTC for English (IndicConformer has no 'en')."""

    def __init__(self) -> None:
        self._recognizer = None
        self._lock = asyncio.Lock()

    def warm(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=os.path.join(EN_MODEL_DIR, "model.int8.onnx"),
            tokens=os.path.join(EN_MODEL_DIR, "tokens.txt"),
            num_threads=4,
            decoding_method="greedy_search",
        )
        # One dummy decode moves CUDA/ONNX kernels out of the first live turn.
        self._decode(np.zeros(1600, dtype=np.float32))
        print("prewarm: sherpa English CTC", flush=True)

    def _decode(self, pcm: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(pcm, dtype=np.float32))
        self._recognizer.decode_stream(stream)
        return str(stream.result.text).strip()

    async def transcribe(self, pcm: np.ndarray) -> str:
        if self._recognizer is None:
            await asyncio.to_thread(self.warm)
        async with self._lock:
            return await asyncio.to_thread(self._decode, pcm)


ENGLISH = EnglishRecognizer()


def warm_english() -> None:
    ENGLISH.warm()


class _ServiceSession:
    """One native WebSocket session against the realtime ASR service."""

    def __init__(self, code: str) -> None:
        self.code = code
        self.ws = None
        self.events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.reader: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self.ws = await websockets.connect(ASR_WS_URL, open_timeout=5, max_size=1 << 20)
        await self.ws.send(json.dumps({
            "type": "session.start",
            "language": self.code,
            "format": "pcm_s16le",
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "mode": ASR_MODE,
            "vad": False,
        }))
        deadline = time.monotonic() + 5
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("session.ready timeout")
            raw = await asyncio.wait_for(self.ws.recv(), timeout=remaining)
            event = json.loads(raw)
            if event.get("type") == "session.ready":
                break
            if event.get("type") == "error":
                raise RuntimeError(f"ASR session error: {event.get('message')}")
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                try:
                    self.events.put_nowait(json.loads(raw))
                except (ValueError, TypeError):
                    pass
        except Exception as exc:
            self.events.put_nowait({"type": "error", "message": str(exc)})

    async def send_pcm(self, frame: bytes) -> None:
        await self.ws.send(frame)

    async def commit(self) -> None:
        await self.ws.send(json.dumps({"type": "input.commit"}))

    async def next_event(self, timeout: float) -> dict[str, Any]:
        return await asyncio.wait_for(self.events.get(), timeout=timeout)

    async def close(self) -> None:
        if self.reader is not None:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
            self.reader = None
        if self.ws is not None:
            await self.ws.close()
            self.ws = None


class ServiceStream(stt.RecognizeStream):
    """LiveKit recognize stream backed by IndicConformer (or sherpa English)."""

    def __init__(self, *, engine: ServiceSTT, conn_options: Any) -> None:
        super().__init__(stt=engine, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self.engine = engine
        self.engine.streams.add(self)
        self.request_id = str(uuid.uuid4())
        self.session: _ServiceSession | None = None
        self.pump_task: asyncio.Task[None] | None = None
        self.final_event: asyncio.Future[dict[str, Any]] | None = None
        self.frames: list[bytes] = []
        self.pcm_tail = bytearray()
        self.float_audio: list[np.ndarray] = []
        self.last_partial = ""
        self.lid_candidate = ""
        self.lid_confidence = 0.0
        self.lid_attempts = 0
        self.session_code = code_for(engine.lang or DEFAULT_LANG)
        self.work_ms = 0

    async def refresh_language(self, code: str) -> None:
        """Reopen the live ASR socket when the UI changes the language."""
        if self.session_code == code:
            return
        print(f"STT session refresh: {code}", flush=True)
        self.session_code = code
        # Drop the half-utterance from the old language; the next phrase starts
        # cleanly on the new socket.
        self.last_partial = ""
        self.frames = []
        self.pcm_tail.clear()
        self.float_audio = []
        self.lid_candidate = ""
        self.lid_confidence = 0.0
        self.lid_attempts = 0
        self.engine.lid_audio = []
        self.work_ms = 0
        await self._open(code)

    async def _open(self, code: str) -> None:
        await self._close_session()
        self.session_code = code
        if code == "en":
            # IndicConformer has no English code; sherpa handles English locally.
            return
        self.session = _ServiceSession(code)
        await self.session.start()
        self.final_event = asyncio.get_running_loop().create_future()
        self.pump_task = asyncio.create_task(self._pump(self.session, self.final_event))

    async def _pump(self, session: _ServiceSession, final: asyncio.Future[dict[str, Any]]) -> None:
        while True:
            try:
                event = await session.next_event(FINAL_TIMEOUT_S + 10)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if not final.done():
                    final.set_exception(exc)
                return
            kind = event.get("type")
            if kind == "transcript.partial":
                text = str(event.get("text") or "").strip()
                if text and text != self.last_partial and not _foreign_script(text, session.code):
                    self.last_partial = text
                    self._event_ch.send_nowait(self._event(
                        stt.SpeechEventType.INTERIM_TRANSCRIPT, text
                    ))
            elif kind == "transcript.final":
                if not final.done():
                    final.set_result(event)
                return
            elif kind == "error":
                if not final.done():
                    final.set_exception(RuntimeError(event.get("message") or "ASR error"))
                return

    async def _close_session(self) -> None:
        if self.pump_task is not None:
            self.pump_task.cancel()
            await asyncio.gather(self.pump_task, return_exceptions=True)
            self.pump_task = None
        if self.session is not None:
            await self.session.close()
            self.session = None
        self.final_event = None

    def _event(self, kind: stt.SpeechEventType, text: str) -> stt.SpeechEvent:
        code = self.session_code
        return stt.SpeechEvent(
            type=kind,
            request_id=self.request_id,
            alternatives=[stt.SpeechData(
                language=code, text=text, confidence=1.0
            )],
        )

    async def _lid(self) -> None:
        # LiveKit's audio pipeline (Opus + resampling + AGC) changes the waveform
        # enough that Vaani LID misclassifies live speech even though CTC ASR
        # still decodes it. The client sets the language explicitly (UI selector
        # or voice command), which is both reliable and avoids extra GPU work.
        return

    async def _finalize(self, *, replay_code: str | None = None) -> tuple[str, int, int]:
        started = time.perf_counter()
        if replay_code == "en":
            pcm = (
                np.frombuffer(b"".join(self.frames), dtype="<i2").astype(np.float32) / 32768.0
            )
            text = await ENGLISH.transcribe(pcm)
            return text, int((time.perf_counter() - started) * 1000), 0
        if self.session is None:
            await self._open(self.session_code)
        if self.pcm_tail:
            frame = bytes(self.pcm_tail) + bytes(FRAME_BYTES - len(self.pcm_tail))
            self.frames.append(frame)
            await self.session.send_pcm(frame)
            self.pcm_tail.clear()
        if replay_code and replay_code != self.session_code:
            frames = list(self.frames)
            await self._close_session()
            self.session = _ServiceSession(replay_code)
            await self.session.start()
            for frame in frames:
                await self.session.send_pcm(frame)
            await self.session.commit()
            event = await self.session.next_event(FINAL_TIMEOUT_S)
        else:
            await self.session.commit()
            event = await asyncio.wait_for(self.final_event, timeout=FINAL_TIMEOUT_S)
        text = str(event.get("text") or "").strip()
        service_ms = int(float(event.get("endpoint_to_final_ms") or 0))
        return text, int((time.perf_counter() - started) * 1000), service_ms

    async def _background_correction(self, frames, tail, partial_text, code):
        """Replay the utterance in a separate session; never block first audio."""
        # ASR replay and Gemma share the GPU. Wait for the first Maya chunk (or
        # a short timeout) before spending GPU cycles on the exact final text.
        try:
            await asyncio.wait_for(self.engine.correction_gate.wait(), 2.0)
        except asyncio.TimeoutError:
            pass
        text = ""
        started = time.perf_counter()
        try:
            if code == "en":
                pcm = np.frombuffer(b"".join(frames), dtype="<i2").astype(np.float32) / 32768.0
                text = await ENGLISH.transcribe(pcm)
            else:
                session = _ServiceSession(code)
                try:
                    await session.start()
                    replay = list(frames)
                    if tail:
                        replay.append(bytes(tail) + bytes(FRAME_BYTES - len(tail)))
                    for frame in replay:
                        await session.send_pcm(frame)
                    await session.commit()
                    event = await session.next_event(FINAL_TIMEOUT_S)
                    text = str(event.get("text") or "").strip()
                finally:
                    await session.close()
            if text and _foreign_script(text, code):
                print(f"STT correction ignored (wrong script): {text!r}", flush=True)
                text = ""
            if text and text != partial_text:
                print(
                    f"STT corrected: {partial_text!r} -> {text!r} "
                    f"ms={int((time.perf_counter()-started)*1000)}",
                    flush=True,
                )
                self.engine.correct_partial(text, partial_text)
        except Exception as exc:
            print("STT correction error:", exc, flush=True)

    async def _run(self) -> None:
        try:
            await self._open(self.session_code)
            while True:
                item = await self._input_ch.recv()
                if item is None:
                    break
                if isinstance(item, stt.RecognizeStream._FlushSentinel):
                    flush_started = time.perf_counter()
                    if self.engine.lang:
                        final_code = code_for(self.engine.lang)
                    elif self.lid_candidate:
                        final_code = LANG_CODES.get(self.lid_candidate, "hi")
                    else:
                        inferred = _script_language(self.last_partial)
                        final_code = LANG_CODES.get(inferred, self.session_code)
                    partial_text = self.last_partial.strip()
                    if _foreign_script(partial_text, final_code):
                        partial_text = ""
                    # A one-word interim is usually just the start of the
                    # utterance. Use the commit path for it so a quick reply
                    # cannot interrupt a sentence that is still arriving.
                    if partial_text and len(partial_text.split()) < 2:
                        partial_text = ""
                    frames = list(self.frames)
                    tail = bytes(self.pcm_tail)
                    if partial_text:
                        # Emit the last interim as the final straight away. The
                        # real commit runs in an independent session in the
                        # background, so it never delays Gemma or TTS.
                        text = partial_text
                        total_ms = int((time.perf_counter() - flush_started) * 1000)
                        service_ms = 0
                        self.engine.correction_gate.clear()
                        asyncio.create_task(
                            self._background_correction(frames, tail, text, final_code)
                        )
                    else:
                        # No stable interim (or a one-word fragment / wrong
                        # script): commit once so the reply is still correct.
                        try:
                            text, total_ms, service_ms = await self._finalize(replay_code=final_code)
                        except Exception as exc:
                            print("STT final error:", exc, flush=True)
                            text, total_ms, service_ms = "", 0, 0
                    await self._close_session()
                    if text and not self.engine.lang:
                        inferred = _script_language(text) or self.lid_candidate
                        if inferred:
                            self.engine.set_language(inferred)
                            self.session_code = code_for(self.engine.lang)
                    if text:
                        self._event_ch.send_nowait(
                            self._event(stt.SpeechEventType.FINAL_TRANSCRIPT, text)
                        )
                        print(
                            f"STT final: {text!r} ms={total_ms} "
                            f"code={final_code} engine=indicconformer-realtime "
                            f"via={'partial' if service_ms == 0 else 'commit'}",
                            flush=True,
                        )
                        await self.engine.publish({
                            "type": "stt", "text": text, "ms": total_ms,
                            "work_ms": self.work_ms, "lang": self.engine.lang or final_code,
                            "engine": "indicconformer-realtime-ctc",
                        })
                    self.frames = []
                    self.pcm_tail.clear()
                    self.float_audio = []
                    self.engine.lid_audio = []
                    self.last_partial = ""
                    self.lid_candidate = ""
                    self.lid_confidence = 0.0
                    self.lid_attempts = 0
                    self.work_ms = 0
                    self.request_id = str(uuid.uuid4())
                    self.session_code = code_for(self.engine.lang or self.session_code)
                    await self._open(self.session_code)
                    continue
                data = bytes(item.data or b"")
                if not data:
                    continue
                t0 = time.perf_counter()
                self.pcm_tail.extend(data)
                while len(self.pcm_tail) >= FRAME_BYTES:
                    frame = bytes(self.pcm_tail[:FRAME_BYTES])
                    del self.pcm_tail[:FRAME_BYTES]
                    self.frames.append(frame)
                    if self.session is not None:
                        await self.session.send_pcm(frame)
                pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                if pcm.size:
                    self.float_audio.append(pcm)
                    await self._lid()
                self.work_ms += int((time.perf_counter() - t0) * 1000)
        finally:
            self.engine.streams.discard(self)
            await self._close_session()


class ServiceSTT(stt.STT):
    """LiveKit STT facade for the realtime IndicConformer service."""

    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(
            streaming=True, interim_results=True, manual_flush=True
        ))
        self.lang = ""
        self.room: Any = None
        self.on_change = None
        self.on_correction = None
        self.streams: set["ServiceStream"] = set()
        # The background ASR replay uses the same GPU as Gemma. Keep it parked
        # until Maya has pushed the first audio chunk, so it cannot add latency
        # to the first spoken word.
        self.correction_gate = asyncio.Event()
        self.correction_gate.set()
        # Raw microphone audio (before AgentSession audio processing) is used
        # only for language ID. The processed STT frames are still used for ASR.
        self.lid_audio: list[np.ndarray] = []

    async def publish(self, payload: dict[str, Any]) -> None:
        if self.room is None:
            return
        try:
            await self.room.local_participant.publish_data(
                json.dumps(payload).encode("utf-8"), topic="sra"
            )
        except Exception as exc:
            print("publish error:", exc, flush=True)

    def signal_first_audio(self) -> None:
        """Release the deferred ASR correction after the first spoken chunk."""
        self.correction_gate.set()

    def feed_lid(self, pcm: np.ndarray) -> None:
        if pcm.size:
            self.lid_audio.append(pcm)
            if len(self.lid_audio) > 200:
                del self.lid_audio[:-200]

    def set_language(self, lang: Any) -> None:
        lang = normalize_lang(lang)
        if not lang or lang == self.lang:
            return
        self.lang = lang
        print(f"STT language: {lang}", flush=True)
        # An already-open stream keeps the socket language it was created with.
        # Refresh it immediately so the next partial is decoded in the newly
        # selected script (the old socket used to leak Gujarati into Hindi).
        code = code_for(lang)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            for stream in tuple(self.streams):
                loop.create_task(stream.refresh_language(code))
        if self.on_change is not None:
            self.on_change(lang)

    def correct_partial(self, final_text: str, partial_text: str) -> None:
        """Background ASR correction; never re-speaks, only fixes stored context."""
        if self.on_correction is not None:
            self.on_correction(final_text, partial_text)

    def stream(self, *, language=None, conn_options=None, **kwargs) -> stt.RecognizeStream:
        return ServiceStream(engine=self, conn_options=conn_options)

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        frames = buffer if isinstance(buffer, list) else [buffer]
        pcm = np.concatenate([
            np.frombuffer(f.data, dtype="<i2").reshape(-1).astype(np.float32) / 32768.0
            for f in frames
        ])
        code = code_for(language or self.lang or DEFAULT_LANG)
        text = await ENGLISH.transcribe(pcm) if code == "en" else await self._batch(pcm, code)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=str(uuid.uuid4()),
            alternatives=[stt.SpeechData(language=code, text=text, confidence=1.0)],
        )

    async def _batch(self, pcm: np.ndarray, code: str) -> str:
        session = _ServiceSession(code)
        await session.start()
        try:
            for start in range(0, pcm.size, 320):
                chunk = pcm[start:start + 320]
                if chunk.size < 320:
                    chunk = np.pad(chunk, (0, 320 - chunk.size))
                raw = (chunk * 32768.0).astype("<i2").tobytes()
                await session.send_pcm(raw)
            await session.commit()
            event = await session.next_event(FINAL_TIMEOUT_S)
            return str(event.get("text") or "").strip()
        finally:
            await session.close()

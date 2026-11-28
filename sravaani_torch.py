import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel


class _MaskedDecoder(nn.Module):
    """CTC decoder wrapped so disallowed scripts cannot win the argmax."""

    def __init__(self, base, mask):
        super().__init__()
        self.base = base
        self.mask = mask

    def forward(self, x):
        out = self.base(x)
        return out + self.mask.view(1, 1, -1).to(out.dtype)


def _piece_ok(piece, lang):
    codes = [ord(ch) for ch in piece]
    dev = any(0x0900 <= c <= 0x097F for c in codes)
    guj = any(0x0A80 <= c <= 0x0AFF for c in codes)
    other = any(0x0900 <= c <= 0x0DFF and not dev and not guj for c in codes)
    if lang == "hindi":
        return dev or not (guj or other)
    if lang == "gujarati":
        return guj or not (dev or other)
    if lang == "english":
        return not (dev or guj or other)
    return True


MODEL_DIR = "models/sravaani-0.5-live"
KEEP_FRAMES = 16
FRAME_BUFFER = 64


def _patch_fp16_masks(model):
    """The exported graph hardcodes fp32 for its conv masks; keep it fp16.

    Without this the loader silently falls back to fp32. dtype 5 is torch.float16
    in the TorchScript constant encoding.
    """
    conv = model.encoder.pre_encode.conv
    graph = conv._c._get_method("forward").graph
    patched = 0
    for node in list(graph.nodes()):
        if node.kind() == "aten::to" and "mask" in node.output().debugName().lower():
            const = graph.create("prim::Constant").i_("value", 5).insertBefore(node)
            const.output().setType(torch._C.IntType.get())
            node.replaceInput(1, const.output())
            patched += 1
    print(f"SraVaani fp16 mask patch: {patched} nodes", flush=True)


class _LiveStream:
    """One independent decoder stream over the shared SraVaani model."""

    def __init__(self, owner):
        self.owner = owner
        self.reset()

    def reset(self):
        o = self.owner
        self.stream = o.model.new_stream()
        self.audio = torch.empty(0, device=o.device, dtype=torch.float32)
        self.audio_start = 0
        self.total_samples = 0
        self.feat_count = 0
        self.feat_idx = 0
        self.feat_base = 0
        self.frames = []
        self.fsum = None
        self.fsumsq = None
        self.mean = None
        self.std = None

    def _append_features(self, pcm):
        o = self.owner
        block = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return
        new = torch.as_tensor(block, dtype=torch.float32, device=o.device)
        self.audio = new if self.audio.numel() == 0 else torch.cat((self.audio, new))
        self.total_samples += block.size
        seq_len = self.total_samples // o.hop
        start = max(0, (seq_len - KEEP_FRAMES) * o.hop)
        if start > self.audio_start:
            self.audio = self.audio[start - self.audio_start:]
            self.audio_start = start
        wav = self.audio.unsqueeze(0)
        emphasised = torch.cat((wav[:, :1], wav[:, 1:] - o.preemph * wav[:, :-1]), dim=1)
        spec = torch.stft(
            emphasised,
            n_fft=o.n_fft,
            hop_length=o.hop,
            win_length=o.win_length,
            window=o.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        real = torch.view_as_real(spec)
        magnitude = torch.sqrt(real.pow(2).sum(-1)).pow(o.mag_power)
        mel = torch.log(torch.matmul(o.fb, magnitude) + o.guard)
        local0 = self.audio_start // o.hop
        pending = []
        while self.feat_count < seq_len:
            index = self.feat_count - local0
            if index < 0 or index >= mel.shape[-1]:
                break
            frame = mel[:, :, index:index + 1]
            pending.append(frame)
            if self.fsum is None:
                self.fsum = frame.sum(2)
                self.fsumsq = frame.pow(2).sum(2)
            else:
                self.fsum += frame.sum(2)
                self.fsumsq += frame.pow(2).sum(2)
            self.feat_count += 1
        if not pending:
            return
        count = self.feat_count
        self.mean = self.fsum / count
        variance = (self.fsumsq - self.fsum.pow(2) / count) / max(count - 1, 1)
        self.std = torch.sqrt(variance.clamp(min=1e-12)) + o.constant
        for frame in pending:
            self.frames.append(frame.squeeze())

    def _trim_frames(self):
        keep_from = max(0, self.feat_idx - self.owner.model.config.pre_encode_cache_size - 2)
        if keep_from - self.feat_base > FRAME_BUFFER // 2:
            self.frames = self.frames[keep_from - self.feat_base:]
            self.feat_base = keep_from

    def _feature_tensor(self):
        raw = torch.stack(self.frames, dim=0).transpose(0, 1).unsqueeze(0)
        mean = self.mean.unsqueeze(2)
        std = self.std.unsqueeze(2)
        return (raw - mean) / std

    def _run_chunk(self):
        if not self.frames:
            return ""
        o = self.owner
        feats = self._feature_tensor()
        index = self.feat_idx - self.feat_base
        if (
            index < 0
            or index >= feats.shape[-1]
            or feats.shape[-1] - index < o.model.config.chunk_size
        ):
            self.feat_idx = min(self.feat_idx + o.model.config.shift_size, self.feat_count)
            self._trim_frames()
            return ""
        chunk, _ = o.model._chunk_with_cache(feats, index)
        o.model.stream_features(
            self.stream,
            chunk,
            torch.tensor([chunk.shape[-1]], device=o.device, dtype=torch.int64),
        )
        self.feat_idx += o.model.config.shift_size
        self._trim_frames()
        return str(o.model._text(self.stream, 0)).strip()

    def feed(self, pcm):
        with torch.inference_mode():
            self._append_features(pcm)
            text = ""
            while self.feat_count - self.feat_idx >= self.owner.model.config.chunk_size:
                text = self._run_chunk()
        return text

    def finalize(self):
        with torch.inference_mode():
            text = ""
            while self.feat_idx < self.feat_count:
                if self.feat_count - self.feat_idx < self.owner.model.config.min_sampling_frames:
                    break
                text = self._run_chunk()
        self.reset()
        return text


class SraVaaniTorchLive:
    def __init__(self, device=None, lookahead_ms=0):
        torch.set_grad_enabled(False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(
            MODEL_DIR,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
        ).to(self.device).eval()
        if self.device != "cpu":
            # Newer transformers strips torch_dtype before the custom
            # from_pretrained sees it, so request fp16 explicitly here.
            self.model._req_dtype = torch.float16
            self.model = self.model.half()
        self.model.set_lookahead_ms(lookahead_ms)
        self.lookahead_ms = lookahead_ms
        # The export's fp16 probe fails on a hardcoded fp32 mask. Skip that
        # probe and patch the mask dtype immediately after the graph loads.
        if self.device != "cpu":
            self.model._fp16_encoder_ok = lambda dev: True
        self.model._ensure_loaded()
        if self.device != "cpu":
            _patch_fp16_masks(self.model)
        p = self.model._p
        self.hop = int(p["hop_length"])
        self.preemph = float(p["preemph"])
        self.mag_power = float(p["mag_power"])
        self.guard = float(p["log_zero_guard_value"])
        self.constant = float(p["CONSTANT"])
        self.win_length = int(p["win_length"])
        window = self.model._window.float()
        self.n_fft = int(p["n_fft"])
        self.window = window.to(self.device)
        self.fb = self.model._fb.float().to(self.device)
        self._warmup()
        self._lang = ""
        self._orig_decoder = self.model.ctc_decoder
        self._masks = {}
        # Masked stream drives STT; raw stream runs in parallel with the
        # original decoder so command detection costs no extra full decode.
        self.stream = _LiveStream(self)
        self.raw_stream = _LiveStream(self)
        self.raw_text = ""

    def _warmup(self):
        cfg = self.model.config
        width = cfg.chunk_size + cfg.pre_encode_cache_size
        feats = torch.zeros(1, cfg.feat_in, width, device=self.device, dtype=self.model._io_dtype)
        length = torch.tensor([width], device=self.device, dtype=torch.int64)
        stream = self.model.new_stream()
        for _ in range(8):
            self.model.stream_features(stream, feats, length)
        self.model._text(stream, 0)

    def set_language(self, lang):
        """Constrain CTC tokens to one script (call on lock and on explicit change)."""
        lang = str(lang or "").lower()
        if lang == self._lang:
            return
        self._lang = lang
        if not lang:
            self.model.ctc_decoder = self._orig_decoder
            return
        if lang not in self._masks:
            vocab = self.model.config.vocab_size
            sp = self.model._get_tokenizer()
            mask = torch.zeros(vocab + 1, device=self.device)
            for i in range(vocab):
                if not _piece_ok(sp.id_to_piece(i), lang):
                    mask[i] = -1e4
            self._masks[lang] = mask
        self.model.ctc_decoder = _MaskedDecoder(self._orig_decoder, self._masks[lang])

    def feed(self, pcm):
        with torch.inference_mode():
            text = self.stream.feed(pcm)
            current = self.model.ctc_decoder
            try:
                self.model.ctc_decoder = self._orig_decoder
                piece = self.raw_stream.feed(pcm)
            finally:
                self.model.ctc_decoder = current
            if piece:
                self.raw_text = piece
        return text, False

    def finalize(self):
        return self.stream.finalize()

    def current_text(self):
        """Cumulative masked transcript currently held by the CTC stream."""
        return str(self.model._text(self.stream, 0)).strip()

    def finalize_raw(self):
        """Cheap unmasked transcript of the current segment."""
        current = self.model.ctc_decoder
        self.model.ctc_decoder = self._orig_decoder
        try:
            tail = self.raw_stream.finalize()
        finally:
            self.model.ctc_decoder = current
        text = (tail or self.raw_text).strip()
        self.raw_text = ""
        return text

    def decode_unmasked(self, pcm):
        """Legacy full-buffer decode; kept for compatibility."""
        if pcm is None or len(pcm) == 0:
            return ""
        current = self.model.ctc_decoder
        self.model.ctc_decoder = self._orig_decoder
        try:
            wav = torch.as_tensor(np.asarray(pcm, dtype=np.float32), dtype=torch.float32).reshape(-1)
            return str(self.model.transcribe([wav])[0]).strip()
        finally:
            self.model.ctc_decoder = current

    def reset(self):
        self.stream.reset()
        self.raw_stream.reset()

    def unload(self):
        del self.stream
        del self.raw_stream
        del self.model
        torch.cuda.empty_cache()

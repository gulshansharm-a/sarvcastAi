
import threading
import time

import torch
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, TextIteratorStreamer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

LARGE_LOCAL = "/root/llmExp/models/gemma-3-12b-it-bnb-4bit"

RANGES = [
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Bengali", 0x0980, 0x09FF),
    ("Punjabi", 0x0A00, 0x0A7F),
    ("Hindi", 0x0900, 0x097F),
]
RANGE_MAP = {name: (start, end) for name, start, end in RANGES}
LANG_CODES = {
    "English": "en", "Hindi": "hi", "Telugu": "te", "Tamil": "ta",
    "Marathi": "mr", "Gujarati": "gu", "Kannada": "kn",
}
SUPPORTED = tuple(LANG_CODES)

VOICE_STYLE = (
    "One short sentence, max 20 words. Only in the requested language/script. "
    "No translation, no brackets, no English gloss, no questions back, "
    "no promises to search or send files. Stay on the current topic."
)


def detect_language(text):
    """Script fallback only; the agent normally passes an explicit language."""
    counts = {
        "Gujarati": sum(1 for ch in text if 0x0A80 <= ord(ch) <= 0x0AFF),
        "Tamil": sum(1 for ch in text if 0x0B80 <= ord(ch) <= 0x0BFF),
        "Telugu": sum(1 for ch in text if 0x0C00 <= ord(ch) <= 0x0C7F),
        "Kannada": sum(1 for ch in text if 0x0C80 <= ord(ch) <= 0x0CFF),
    }
    best = max(counts, key=counts.get)
    if counts[best] >= 2:
        return best
    devanagari = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    if devanagari >= 2:
        return "Hindi"
    return "English"


class LargeGemma:
    def __init__(self):
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(LARGE_LOCAL)
        try:
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                LARGE_LOCAL,
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            ).eval()
        except Exception:
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                LARGE_LOCAL,
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).eval()
        self.last_tokens = 0
        self.load_seconds = time.perf_counter() - started
        print(f"12B load: {self.load_seconds:.2f}s", flush=True)

    def _device(self):
        try:
            return self.model.device
        except Exception:
            return next(self.model.parameters()).device

    def generate(self, transcript, language=None, max_new_tokens=120, history=None):
        lang = language or detect_language(transcript)
        code = LANG_CODES.get(lang, "en")
        prompt = (
            f"User said in {lang} ({code}): {transcript}\n"
            f"Reply in {lang} in one short sentence (max 20 words)."
        )
        messages = [
            {"role": "system", "content": f"You are a friendly {lang} voice companion. {VOICE_STYLE}"},
        ]
        if history:
            messages.extend(history[-30:])
        messages.append({"role": "user", "content": prompt})
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self._device())
        input_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=1,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
        self.last_tokens = output.shape[1] - input_length
        text = self.tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
        return text.strip().splitlines()[0].strip()

    def generate_stream(self, transcript, language=None, max_new_tokens=120, history=None):
        """Yield answer pieces as the model produces them (no waiting for full text)."""
        lang = language or detect_language(transcript)
        code = LANG_CODES.get(lang, "en")
        prompt = (
            f"User said in {lang} ({code}): {transcript}\n"
            f"Reply in {lang} in one short sentence (max 20 words)."
        )
        messages = [
            {"role": "system", "content": f"You are a friendly {lang} voice companion. {VOICE_STYLE}"},
        ]
        if history:
            messages.extend(history[-30:])
        messages.append({"role": "user", "content": prompt})
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self._device())
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        error = []

        def run():
            try:
                with torch.inference_mode():
                    self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=1,
                        do_sample=False,
                        num_beams=1,
                        use_cache=True,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        streamer=streamer,
                    )
            except Exception as exc:
                error.append(exc)
                streamer.end()

        threading.Thread(target=run, daemon=True).start()
        pieces = []
        for piece in streamer:
            pieces.append(piece)
            yield piece
        if error:
            raise error[0]
        self.last_tokens = len(self.tokenizer("".join(pieces), add_special_tokens=False)["input_ids"])

    def unload(self):
        del self.model
        torch.cuda.empty_cache()

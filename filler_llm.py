import re
import torch
import transformers.modeling_utils as modeling_utils

modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_DIR = "models/qwen2.5-7b-instruct"
MODES = ("listen", "acknowledge", "clarify", "handoff")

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

EXAMPLES = """Behavior examples, follow the pattern but do not copy the wording:
Hindi:
USER: सर, मुझे 2BHK फ्लैट चाहिए। -> ACK
USER: जिसमें दो बेडरूम और अच्छा हॉल हो। -> NO REPLY
USER: बजट लगभग 80 लाख है। -> ACK
USER: और लोकेशन ऑफिस के पास हो। -> NO REPLY
USER: और मुझे उसमें... [pause] -> ASK_TO_REPEAT
USER: बस ये सारी requirements हैं। -> HANDOFF
English:
USER: Hi, I'm looking for a two-bedroom apartment. -> ACK
USER: It should have a spacious living room. -> NO REPLY
USER: My budget is around 100,000 dollars. -> ACK
USER: That's pretty much everything I'm looking for. -> HANDOFF
Gujarati:
USER: સર, મારે 2BHK ફ્લેટ જોઈએ છે. -> ACK
USER: જેમાં બે બેડરૂમ અને મોટો હોલ હોવો જોઈએ. -> NO REPLY
USER: મારું બજેટ લગભગ 80 લાખ છે. -> ACK
USER: બસ સર, આટલી જ મારી જરૂરિયાત છે. -> HANDOFF"""

ACK_STYLE = """ACK style examples, use the same tone but vary naturally:
Hindi: जी सर / ओके सर / जी सर, समझ गया / अच्छा जी / बिल्कुल सर
English: Sure / Okay, got it / Right / Sure, sir
Gujarati: જી સર / ઓકે સર / સમજાઈ ગયું / બરાબર સર
ASK style examples: जी सर, बताइए / Please go on / કૃપા કરીને ફરીથી કહો"""


def script_counts(text):
    counts = {name: 0 for name, _, _ in RANGES}
    for ch in text:
        code = ord(ch)
        for name, start, end in RANGES:
            if start <= code <= end:
                counts[name] += 1
                break
    latin = sum(1 for ch in text if "A" <= ch <= "Z" or "a" <= ch <= "z")
    return counts, latin


def detect_language(text):
    counts, latin = script_counts(text)
    best = max(counts, key=counts.get)
    total = sum(counts.values()) + latin
    if total and counts[best] >= 2 and counts[best] / total >= 0.3:
        return best
    return "English"


class FillerLLM:
    def __init__(self, device="cuda"):
        import os

        path = LOCAL_DIR
        try:
            source = path if os.path.isdir(path) and any(os.scandir(path)) else MODEL_ID
        except Exception:
            source = MODEL_ID
        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            device_map={"": 0} if device == "cuda" else {"": "cpu"},
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        ).eval()
        self.partials = []
        self.last = ""
        self.last_language = ""

    def clear_context(self):
        self.partials = []
        self.last = ""
        self.last_language = ""

    def update_partial(self, text, language=None):
        text = str(text or "").strip()
        if not text:
            return language or self.last_language or "English"
        detected = language or detect_language(text)
        if self.last_language:
            detected = self.last_language
        elif detected != "English":
            self.last_language = detected
        if not self.partials or self.partials[-1] != text:
            self.partials.append(text)
            self.partials = self.partials[-5:]
        return detected

    def _generate_once(self, prompt, max_new_tokens=20):
        messages = [
            {
                "role": "system",
                "content": "You handle live-call listening behavior. Output only one short phrase in the user's language and script. No quotes, no explanation, no translation.",
            },
            {"role": "user", "content": prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        generated = generated.strip().splitlines()[0].strip(" \"'।.!?，,")
        generated = re.sub(r"<[^>]+>", "", generated).strip()
        return " ".join(generated.split()[:8]).strip()

    def _valid(self, generated, lang, context):
        if not generated or len(generated.split()) > 8:
            return False
        if lang != "English":
            start, end = RANGE_MAP[lang]
            if sum(1 for ch in generated if start <= ord(ch) <= end) < 2:
                return False
        content_words = {w.lower() for w in re.findall(r"\w+", context, re.UNICODE) if len(w) >= 4}
        output_words = [w.lower() for w in re.findall(r"\w+", generated, re.UNICODE) if len(w) >= 4]
        if any(word in content_words for word in output_words):
            return False
        return True

    def generate(self, mode, text, language=None):
        text = str(text or "").strip()
        lang = language or self.update_partial(text)
        if mode == "listen":
            return "", lang
        if mode == "handoff":
            self.clear_context()
            return "", lang
        context = "\n".join(self.partials[-4:]) if self.partials else text
        if mode == "acknowledge":
            instruction = (
                "Generate ONE very short natural listening acknowledgement in the SAME language and script as the user. "
                "Do not answer the content, do not translate, do not summarize, do not repeat any word from the transcript, and do not use a fixed phrase."
            )
        elif mode == "clarify":
            instruction = (
                "You are unsure what the user said. Generate ONE very short natural request to repeat in the SAME language and script as the user. "
                "Do not answer anything, do not guess, do not repeat content, and do not use a fixed phrase."
            )
        else:
            return "", lang
        prompt = (
            f"Live call mode: {mode}. User language: {lang}. {instruction} "
            f"NO REPLY and HANDOFF are handled by the system; never output those words. "
            f"{EXAMPLES}\n{ACK_STYLE}\nRecent partial transcript:\n{context}"
        )
        try:
            generated = self._generate_once(prompt)
            if not self._valid(generated, lang, context):
                strict = (
                    f"Respond only in {lang} script. Maximum 6 words. No word copied from the transcript. "
                    f"Mode: {mode}. Transcript:\n{context}"
                )
                generated = self._generate_once(strict)
            if not self._valid(generated, lang, context):
                generated = ""
        except Exception:
            generated = ""
        if not generated or generated.lower() == self.last.lower():
            return "", lang
        self.last = generated
        return generated, lang

    def acknowledge(self, text, language=None):
        return self.generate("acknowledge", text, language)

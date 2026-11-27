import numpy as np
import sherpa_onnx as sherpa

SR = 16000
TAIL_SECONDS = 1.3


class SraVaaniLive:
    def __init__(self, model_dir="models/sravaani-onnx", num_threads=4):
        self.rec = sherpa.OnlineRecognizer.from_nemo_ctc(
            tokens=f"{model_dir}/tokens.txt",
            model=f"{model_dir}/model-la13.onnx",
            feature_dim=128,
            num_threads=num_threads,
            provider="cpu",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=0.8,
            rule2_min_trailing_silence=0.4,
            rule3_min_utterance_length=20.0,
        )
        self.stream = self.rec.create_stream()

    def reset(self):
        self.stream = self.rec.create_stream()

    def unload(self):
        del self.rec
        self.rec = None

    def feed(self, pcm):
        self.stream.accept_waveform(SR, np.asarray(pcm, dtype=np.float32).reshape(-1))
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = str(self.rec.get_result(self.stream)).strip()
        if self.rec.is_endpoint(self.stream):
            self.stream = self.rec.create_stream()
            return text, True
        return text, False

    def finalize(self):
        self.stream.accept_waveform(SR, np.zeros(int(TAIL_SECONDS * SR), dtype=np.float32))
        self.stream.input_finished()
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = str(self.rec.get_result(self.stream)).strip()
        self.stream = self.rec.create_stream()
        return text

from __future__ import annotations

import ctypes as C
import re
import threading
import time
from pathlib import Path

import numpy as np

from .assets import NEMO_REV, QWEN_REV, SMART_REV, model_paths
from .profiles import normalize
from .types import ComponentStatus


class SherpaModels:
    speaker_revision = "wespeaker-zh-cnceleb-resnet34-onnx"
    asr_revision = "zipformer-ctc-zh-hans-int8-20231213"

    def __init__(self, root: Path):
        import sherpa_onnx as sherpa
        paths = model_paths(root)
        self.sherpa = sherpa
        self.speaker = sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(paths["speaker"]), num_threads=2, provider="cpu"))
        asr = paths["asr"]
        onnx = sorted(asr.glob("*.onnx"))
        model = next((p for p in onnx if "int8" in p.name), onnx[0] if onnx else None)
        if model is None:
            raise FileNotFoundError("中文流式 ASR 模型缺失")
        self.recognizer = sherpa.OnlineRecognizer.from_zipformer2_ctc(
            model=str(model), tokens=str(asr / "tokens.txt"), num_threads=2,
            sample_rate=16000, feature_dim=80, provider="cpu", enable_endpoint_detection=False)
        self.vad_path = paths["vad"]
        self._embedding_lock = threading.RLock()

    def embedding(self, audio: np.ndarray) -> np.ndarray:
        with self._embedding_lock:
            stream = self.speaker.create_stream()
            stream.accept_waveform(16000, np.asarray(audio, dtype=np.float32))
            stream.input_finished()
            if not self.speaker.is_ready(stream):
                raise ValueError("声音太短，无法提取有效声纹")
            return normalize(np.asarray(self.speaker.compute(stream), dtype=np.float32))

    def new_vad(self, silence_ms: int):
        config = self.sherpa.VadModelConfig()
        config.silero_vad.model = str(self.vad_path)
        config.silero_vad.threshold = 0.5
        config.silero_vad.min_silence_duration = silence_ms / 1000
        config.silero_vad.min_speech_duration = 0.15
        config.sample_rate = 16000
        config.num_threads = 1
        return self.sherpa.VoiceActivityDetector(config, buffer_size_in_seconds=60)

    def transcribe(self, audio: np.ndarray) -> str:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, np.concatenate([audio, np.zeros(8000, dtype=np.float32)]))
        stream.input_finished()
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)
        return self.recognizer.get_result(stream).strip()


class SmartTurn:
    revision = SMART_REV

    def __init__(self, path: Path):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor
        self.extractor = WhisperFeatureExtractor(chunk_length=8)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=["CPUExecutionProvider"])

    def probability(self, audio: np.ndarray) -> float:
        audio = np.asarray(audio[-128000:], dtype=np.float32)
        audio = np.pad(audio, (max(0, 128000 - len(audio)), 0))
        features = self.extractor(audio, sampling_rate=16000, return_tensors="np", padding="max_length",
                                  max_length=128000, truncation=True, do_normalize=True).input_features
        output = self.session.run(None, {self.session.get_inputs()[0].name: features.astype(np.float32)})
        return float(np.asarray(output[0]).reshape(-1)[0])


class MLXJudge:
    revision = QWEN_REV + ":observer-v4-vocative"

    def __init__(self, path: Path):
        from mlx_lm import load
        self.model, self.tokenizer = load(str(path))
        self._lock = threading.RLock()

    def generate(self, system: str, text: str, max_tokens: int = 48) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        prompt = self.tokenizer.apply_chat_template([
            {"role": "system", "content": system}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        with self._lock:
            return generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens,
                            sampler=make_sampler(temp=0), verbose=False).strip()

    def decide(self, transcript: str, agent_name: str, history: list[dict], speaker_id: str | None,
               people_names: list[str] | None = None):
        if not transcript.strip():
            return "uncertain", "没有可用转写"
        system = ("Output exactly one label: human, agent, unknown. You observe a room containing humans "
                  "and an AI device named " + agent_name + " (Assistant). "
                  "Classify the addressee of the quoted Chinese utterance. A request is not necessarily "
                  "addressed to the device. 爸爸 means dad and is a human. With no addressee and no history "
                  "use unknown. An explicit call to " + agent_name + " means agent.")
        # Only same-speaker, already-addressed conversation can establish a follow-up.
        same_speaker = [h for h in history[-6:] if speaker_id is not None and h.get("speaker_id") == speaker_id]
        relevant = same_speaker[-2:] if same_speaker and same_speaker[-1].get("addressed_to_agent") == "yes" else []
        if relevant:
            import json
            system += " Recent conversation with the device by this same speaker: " + json.dumps(relevant[-2:], ensure_ascii=False)
        # Streaming CTC does not restore punctuation. A bounded preprocessing step
        # restores a vocative pause for known names; every utterance still goes
        # through the same model, and this step never directly chooses a label.
        normalized = normalize_vocative(transcript, [agent_name, *(people_names or []), "爸爸", "妈妈", "爸", "妈"])
        raw = self.generate(system, "The quoted utterance is: " + normalized[:1000], max_tokens=8)
        answer = raw.strip().lower().strip(".。\n ")
        labels = {"human": "no", "agent": "yes", "unknown": "uncertain"}
        if answer not in labels:
            return "uncertain", "判断模型输出无效，未放行个人上下文"
        return labels[answer], "结合当前发言与最近会话判断对话对象"


def normalize_vocative(text: str, names: list[str]) -> str:
    for name in sorted(set(names), key=len, reverse=True):
        if not name or not text.startswith(name):
            continue
        rest = text[len(name):]
        if re.match(r"(?:请(?!来|的|到|过)|你|帮|告诉|能不能|把|给)", rest):
            return name + "，" + rest
    return text


class DiarConfig(C.Structure):
    _fields_ = [("size", C.c_size_t), ("model_path", C.c_char_p), ("gpu", C.c_int32),
                ("preset", C.c_char_p), ("chunk_frames", C.c_int32), ("right_context_frames", C.c_int32),
                ("left_context_frames", C.c_int32), ("fifo_frames", C.c_int32),
                ("spkcache_frames", C.c_int32), ("update_period_frames", C.c_int32)]


class NemotronDiarizer:
    """Binding to the upstream stable C ABI; keeps native model alive until streams close."""
    revision = NEMO_REV

    def __init__(self, library: Path, model: Path):
        self.lib = C.CDLL(str(library.resolve()))
        signatures = {
            "nemo_speech_diar_create": ([C.POINTER(DiarConfig), C.POINTER(C.c_void_p)], C.c_int),
            "nemo_speech_diar_destroy": ([C.c_void_p], None),
            "nemo_speech_diar_num_speakers": ([C.c_void_p], C.c_int32),
            "nemo_speech_diar_seconds_per_frame": ([C.c_void_p], C.c_double),
            "nemo_speech_diar_stream_open": ([C.c_void_p, C.POINTER(C.c_void_p)], C.c_int),
            "nemo_speech_diar_stream_push_f32": ([C.c_void_p, C.POINTER(C.c_float), C.c_size_t, C.c_int32], C.c_int),
            "nemo_speech_diar_stream_finish": ([C.c_void_p], C.c_int),
            "nemo_speech_diar_stream_close": ([C.c_void_p], None),
            "nemo_speech_diar_frame_count": ([C.c_void_p], C.c_int64),
            "nemo_speech_diar_frame_probs_start": ([C.c_void_p], C.c_int64),
            "nemo_speech_diar_frame_probs": ([C.c_void_p, C.POINTER(C.c_float), C.c_size_t], C.c_int),
            "nemo_speech_asr_last_error": ([], C.c_char_p)}
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result
        cfg = DiarConfig(size=C.sizeof(DiarConfig), model_path=str(model.resolve()).encode(), gpu=-1,
                         preset=b"v3-streaming", chunk_frames=3, right_context_frames=1,
                         left_context_frames=-1, fifo_frames=264, spkcache_frames=264, update_period_frames=222)
        self.handle = C.c_void_p()
        self.check(self.lib.nemo_speech_diar_create(C.byref(cfg), C.byref(self.handle)))
        self.n_speakers = self.lib.nemo_speech_diar_num_speakers(self.handle)
        self.frame_s = self.lib.nemo_speech_diar_seconds_per_frame(self.handle)

    def check(self, code: int):
        if code:
            err = self.lib.nemo_speech_asr_last_error()
            raise RuntimeError(err.decode(errors="replace") if err else f"Nemotron 错误 {code}")

    def new_stream(self):
        return DiarStream(self)

    def close(self):
        if self.handle:
            self.lib.nemo_speech_diar_destroy(self.handle)
            self.handle = None


class DiarStream:
    def __init__(self, model: NemotronDiarizer):
        self.model = model
        self.handle = C.c_void_p()
        model.check(model.lib.nemo_speech_diar_stream_open(model.handle, C.byref(self.handle)))

    def push(self, audio: np.ndarray):
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        self.model.check(self.model.lib.nemo_speech_diar_stream_push_f32(
            self.handle, audio.ctypes.data_as(C.POINTER(C.c_float)), len(audio), 16000))

    def regions(self, start_s: float, end_s: float) -> list[tuple[float, float, int | None, bool]]:
        lib = self.model.lib
        count = int(lib.nemo_speech_diar_frame_count(self.handle))
        first = int(lib.nemo_speech_diar_frame_probs_start(self.handle))
        if count <= first:
            return [(start_s, end_s, None, False)]
        probs = np.empty((count - first, self.model.n_speakers), dtype=np.float32)
        self.model.check(lib.nemo_speech_diar_frame_probs(
            self.handle, probs.ctypes.data_as(C.POINTER(C.c_float)), probs.size))
        frame_s = self.model.frame_s
        lo = max(first, int(start_s / frame_s))
        hi = min(count, int(np.ceil(end_s / frame_s)))
        if lo >= hi:
            return [(start_s, end_s, None, False)]
        active = probs[lo - first:hi - first] >= 0.5
        labels = np.where(active.sum(1) == 1, active.argmax(1) + 1,
                          np.where(active.sum(1) >= 2, -1, 0))
        # Absorb short silent gaps within a turn; never collapse overlapped frames into a named speaker.
        for i in range(1, len(labels)):
            if labels[i] == 0:
                labels[i] = labels[i - 1]
        result = []
        pos = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[pos]:
                label = int(labels[pos])
                begin, end = max(start_s, (lo + pos) * frame_s), min(end_s, (lo + i) * frame_s)
                if end - begin >= 0.12:
                    result.append((begin, end, label if label > 0 else None, label == -1))
                pos = i
        if not result:
            return [(start_s, end_s, None, False)]
        # An unlabeled tail is explicitly unknown instead of inheriting a possibly stale identity.
        if end_s - result[-1][1] > 0.12:
            result.append((result[-1][1], end_s, None, False))
        return result

    def finish(self):
        self.model.check(self.model.lib.nemo_speech_diar_stream_finish(self.handle))

    def close(self):
        if self.handle:
            self.model.lib.nemo_speech_diar_stream_close(self.handle)
            self.handle = None


class LocalBackends:
    def __init__(self, root: Path):
        self.root = root
        self.sherpa = None
        self.turn = None
        self.judge = None
        self.diarizer = None
        self.status: dict[str, ComponentStatus] = {}
        self._warmed = False

    def load(self):
        if self.ready:
            return
        paths = model_paths(self.root)
        groups = [("speech", ["speaker", "asr", "vad"], lambda: SherpaModels(self.root)),
                  ("turn", ["turn"], lambda: SmartTurn(paths["turn"])),
                  ("judge", ["judge"], lambda: MLXJudge(paths["judge"])),
                  ("diarization", ["runtime", "diarization"],
                   lambda: NemotronDiarizer(paths["runtime"], paths["diarization"]))]
        attrs = {"speech": "sherpa", "turn": "turn", "judge": "judge", "diarization": "diarizer"}
        for name, files, factory in groups:
            missing = [str(paths[f]) for f in files if not paths[f].exists()]
            if missing:
                self.status[name] = ComponentStatus(name=name, state="missing", detail="缺少：" + ", ".join(missing))
                continue
            self.status[name] = ComponentStatus(name=name, state="loading")
            try:
                obj = factory()
                setattr(self, attrs[name], obj)
                self.status[name] = ComponentStatus(name=name, state="ready", revision=getattr(obj, "revision", getattr(obj, "speaker_revision", "")))
            except Exception as e:
                self.status[name] = ComponentStatus(name=name, state="error", detail=str(e))
        if all(getattr(self, name) is not None for name in ["sherpa", "turn", "judge", "diarizer"]):
            operations = {
                "speech": lambda: self.sherpa.transcribe(np.zeros(16000, dtype=np.float32)),
                "turn": lambda: self.turn.probability(np.zeros(16000, dtype=np.float32)),
                "judge": lambda: self.judge.decide("助手，告诉我天气。", "助手", [], None),
                "diarization": self._warm_diarization,
            }
            ok = True
            for name, operation in operations.items():
                try:
                    started = time.perf_counter()
                    operation()
                    self.status[name].warmup_ms = (time.perf_counter() - started) * 1000
                except Exception as e:
                    self.status[name].state = "error"
                    self.status[name].detail = "预热失败：" + str(e)
                    ok = False
            self._warmed = ok

    def _warm_diarization(self):
        stream = self.diarizer.new_stream()
        try:
            stream.push(np.zeros(16000, dtype=np.float32))
            stream.finish()
        finally:
            stream.close()

    @property
    def ready(self) -> bool:
        return self._warmed and all(getattr(self, name) is not None for name in ["sherpa", "turn", "judge", "diarizer"])

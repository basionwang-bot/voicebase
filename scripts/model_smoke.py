"""Run real local model inference, without claiming human acceptance or enrollment accuracy."""
import json
import resource
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voicebase.backends import LocalBackends

root = Path("models")
backend = LocalBackends(root)
started = time.perf_counter()
backend.load()
report = {"model_load_s": time.perf_counter() - started,
          "components": [s.model_dump() for s in backend.status.values()],
          "human_acceptance_verified": False, "physical_microphone_verified": False}
if not backend.ready:
    raise RuntimeError(json.dumps(report, ensure_ascii=False))
paths = sorted(root.rglob("test_wavs/*.wav"))
if not paths:
    raise FileNotFoundError("上游模型包中没有测试音频")
audio, rate = sf.read(paths[0], dtype="float32")
assert rate == 16000 and audio.ndim == 1
report["audio_source"] = str(paths[0])
report["audio_duration_s"] = len(audio) / rate
results = {}
for name, operation in {
    "speaker_embedding": lambda: backend.sherpa.embedding(audio),
    "asr": lambda: backend.sherpa.transcribe(audio),
    "turn": lambda: backend.turn.probability(audio),
}.items():
    t = time.perf_counter()
    result = operation()
    results[name] = {"compute_ms": (time.perf_counter() - t) * 1000,
                     "result": result.tolist()[:5] if isinstance(result, np.ndarray) else result}
stream = backend.diarizer.new_stream()
t = time.perf_counter()
for pos in range(0, len(audio), 1600):
    stream.push(audio[pos:pos + 1600])
stream.finish()
results["diarization"] = {"compute_ms": (time.perf_counter() - t) * 1000,
                         "regions": stream.regions(0, len(audio) / 16000)}
stream.close()
results["address"] = []
for text in ["助手，帮我解释一下今天的安排。", "爸爸，你把杯子递给我。", "明天呢？"]:
    t = time.perf_counter()
    result = backend.judge.decide(text, "助手", [], None)
    results["address"].append({"text": text, "result": result, "compute_ms": (time.perf_counter() - t) * 1000})
report["results"] = results
report["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
report["note"] = "上游测试录音只用于组件推理检查；文本分类样例不是盲测准确率。"
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/model-smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
backend.diarizer.close()

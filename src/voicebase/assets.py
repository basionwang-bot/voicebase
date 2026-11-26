"""Explicit, pinned model acquisition. Inference never downloads files implicitly."""
from __future__ import annotations

import hashlib
import json
import platform
import tarfile
import urllib.request
from pathlib import Path

ASR_NAME = "sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-int8-2023-12-13"
SPEAKER_NAME = "wespeaker_zh_cnceleb_resnet34.onnx"
SMART_REV = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
QWEN_REV = "73e3e38d981303bc594367cd910ea6eb48349da8"
NEMO_REV = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
REPLY_REV = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, expected_sha: str | None = None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"下载 {path.name}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "voicebase-local/0.1"})
        temp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(req, timeout=90) as source, temp.open("wb") as dest:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                dest.write(block)
        temp.replace(path)
    digest = sha256(path)
    if expected_sha and digest != expected_sha:
        raise ValueError(f"校验失败：{path.name}")
    return {"path": str(path), "url": url, "sha256": digest, "bytes": path.stat().st_size}


def safe_extract(archive: Path, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            target = (root / member.name).resolve()
            if not target.is_relative_to(root) or member.isdev():
                raise ValueError("压缩包包含不安全路径")
            if member.issym() or member.islnk():
                link = (target.parent / member.linkname).resolve()
                if not link.is_relative_to(root):
                    raise ValueError("压缩包包含不安全链接")
        tar.extractall(root, filter="data")


def pinned_snapshot(repo: str, revision: str, destination: Path) -> dict:
    """Small public model snapshot via HTTPS, without account tokens or implicit code execution."""
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                                 headers={"User-Agent": "voicebase-local/0.1"})
    metadata = json.load(urllib.request.urlopen(req, timeout=45))
    if metadata.get("sha") != revision:
        raise ValueError("模型 revision 不匹配")
    files = {}
    allowed = {".json", ".txt", ".safetensors"}
    for item in metadata["siblings"]:
        name = item["rfilename"]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("模型快照路径不安全")
        if relative.suffix not in allowed or "/" in name:
            continue
        files[name] = fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", destination / name)["sha256"]
    return {"path": str(destination), "revision": revision, "files": files}


def download_models(root: Path, components: list[str]):
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / "receipts.json"
    receipts = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    base = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
    for component in components:
        if component == "speaker":
            receipts[component] = fetch(f"{base}/speaker-recongition-models/{SPEAKER_NAME}", root / SPEAKER_NAME)
        elif component == "vad":
            receipts[component] = fetch(f"{base}/asr-models/silero_vad_v5.onnx", root / "silero_vad_v5.onnx")
        elif component == "asr":
            archive = root / f"{ASR_NAME}.tar.bz2"
            receipts[component] = fetch(f"{base}/asr-models/{archive.name}", archive)
            if not (root / ASR_NAME / "tokens.txt").exists():
                safe_extract(archive, root)
        elif component == "turn":
            url = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{SMART_REV}/smart-turn-v3.2-cpu.onnx"
            receipts[component] = fetch(url, root / "smart-turn-v3.2-cpu.onnx")
            receipts[component]["revision"] = SMART_REV
        elif component == "judge":
            receipts[component] = pinned_snapshot("mlx-community/Qwen3-0.6B-4bit", QWEN_REV,
                                                  root / "qwen3-0.6b")
        elif component == "reply":
            receipts[component] = pinned_snapshot("mlx-community/Qwen2.5-0.5B-Instruct-4bit", REPLY_REV,
                                                  root / "reply-qwen2.5")
        elif component == "diarization":
            url = f"https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/{NEMO_REV}/Nemotron-3-Diarization.q8_0.gguf"
            receipts[component] = fetch(url, root / "Nemotron-3-Diarization.q8_0.gguf")
            receipts[component]["revision"] = NEMO_REV
        elif component == "runtime":
            if platform.system() != "Darwin" or platform.machine() != "arm64":
                raise ValueError("自动安装的原生运行时仅覆盖 macOS arm64；其他设备请使用上游安装说明")
            name = "nemo-speech-0.2.0-macos-aarch64-metal.tar.gz"
            url = f"https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.2.0/{name}"
            checksum = urllib.request.urlopen(url + ".sha256", timeout=30).read().decode().split()[0]
            archive = root / name
            receipts[component] = fetch(url, archive, checksum)
            safe_extract(archive, root / "nemo-runtime")
        else:
            raise ValueError(f"未知模型组件：{component}")
        receipt_path.write_text(json.dumps(receipts, ensure_ascii=False, indent=2))
    print("模型获取完成，版本及 SHA256 已写入 models/receipts.json", flush=True)


def model_paths(root: Path) -> dict[str, Path]:
    libraries = list((root / "nemo-runtime").rglob("*nemo*asr*.dylib"))
    if not libraries:
        libraries = list((root / "nemo-runtime").rglob("*nemo*diar*.dylib"))
    return {"speaker": root / SPEAKER_NAME, "vad": root / "silero_vad_v5.onnx",
            "asr": root / ASR_NAME, "turn": root / "smart-turn-v3.2-cpu.onnx",
            "judge": root / "qwen3-0.6b", "diarization": root / "Nemotron-3-Diarization.q8_0.gguf",
            "runtime": libraries[0] if libraries else root / "nemo-runtime/lib/libnemo_speech_asr.dylib"}

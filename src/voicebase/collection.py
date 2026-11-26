"""Opt-in local acquisition and file inference for the future human pilot."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import soundfile as sf

from .assets import sha256
from .evaluation import EvaluationRow, evaluate, write_report
from .sdk import VoiceSDK
from .server import load_wav
from .types import SessionConfig


def collect(args):
    if not args.consent:
        raise ValueError("采集和留存需要参与者明确同意；取得同意后传入 --consent")
    if args.registered and not args.speaker_truth:
        raise ValueError("登记用户需要提供当前应用的 --speaker-truth")
    if args.microphone:
        import sounddevice as sd
        print(f"参与者 {args.participant} 已选择留存录音，将录制 {args.seconds} 秒。", flush=True)
        audio = sd.rec(int(args.seconds * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()
        audio = audio[:, 0]
    else:
        audio = load_wav(Path(args.input).read_bytes())
    if not np.isfinite(audio).all() or args.voiced_seconds > len(audio) / 16000 + 0.1:
        raise ValueError("录音或有效语音标签不合法")
    root = Path(args.dataset)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(root, 0o700)
    sample_id = uuid.uuid4().hex
    target = root / f"{sample_id}.wav"
    sf.write(target, audio, 16000, subtype="PCM_16")
    os.chmod(target, 0o600)
    record = {"sample_id": sample_id, "participant_id": args.participant,
              "application_id": args.application_id, "session_date": args.session_date or
              datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
              "registration_date": args.registration_date, "split": args.split, "source": args.source,
              "consent": True, "consent_scope": {"evaluation_retention": True, "training": False, "cloning": False},
              "registered": args.registered, "expected_speaker_id": args.speaker_truth,
              "address_truth": args.address_truth, "voiced_seconds": args.voiced_seconds,
              "scenario": args.scenario, "overlap": args.overlap, "audio": target.name,
              "audio_sha256": sha256(target)}
    manifest = root / "dataset.jsonl"
    with manifest.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.chmod(manifest, 0o600)
    print(json.dumps({"sample_id": sample_id, "manifest": str(manifest),
                      "training_consent": False, "cloning_consent": False}, ensure_ascii=False))


def run_dataset(args):
    manifest = Path(args.manifest)
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    sdk = VoiceSDK(args.models, args.profiles)
    sdk.load_models()
    if not sdk.backends.ready:
        sdk.close()
        raise RuntimeError("评测需要全部本地模型就绪")
    rows = []
    try:
        for record in records:
            if record["split"] == "enrollment":
                continue  # enrollment is explicit, not silently performed by a benchmark run
            if not record["consent"] or not record.get("consent_scope", {}).get("evaluation_retention"):
                raise ValueError("缺少评测留存许可")
            relative = Path(record["audio"])
            root = manifest.parent.resolve()
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or sha256(path) != record["audio_sha256"]:
                raise ValueError("评测音频路径或摘要不匹配")
            waveform = load_wav(path.read_bytes())
            config = SessionConfig(application_id=record.get("application_id", "local-demo"))
            session_id = sdk.start_session(config)
            events = []
            unsubscribe = sdk.subscribe(lambda event: events.append(event) if event.session_id == session_id else None)
            try:
                for i in range(0, len(waveform), 1600):
                    sdk.push_audio(session_id, waveform[i:i + 1600])
                sdk.push_audio(session_id, np.zeros(48000, dtype=np.float32))
                sdk.finish_session(session_id)
            finally:
                unsubscribe()
                sdk.finish_session(session_id)
            finals = [e for e in events if e.turn_state == "complete"]
            best = max(finals, key=lambda e: e.end_s - e.start_s) if finals else None
            confirmed = {e.speaker_id for e in finals if e.identity_state == "confirmed"}
            conflict = len(confirmed) > 1 or any(e.overlap for e in finals)
            row = EvaluationRow(sample_id=record["sample_id"], participant_id=record["participant_id"],
                                session_date=record["session_date"], registration_date=record.get("registration_date"),
                                split=record["split"], source=record["source"], consent=True,
                                registered=record["registered"], voiced_seconds=record["voiced_seconds"],
                                expected_speaker_id=record.get("expected_speaker_id"),
                                predicted_speaker_id=best.speaker_id if best and not conflict else None,
                                identity_state=best.identity_state if best and not conflict else "unknown",
                                address_truth=record["address_truth"],
                                address_prediction=best.addressed_to_agent if best and not conflict else "uncertain",
                                scenario=record["scenario"], audio_sha256=record["audio_sha256"],
                                model_revisions=best.model_revisions if best else {"pipeline": "0.1-no-speech"},
                                timing_mode="file", overlap=record.get("overlap", False))
            rows.append(row)
    finally:
        sdk.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions = output.with_name(output.stem + "-predictions.jsonl")
    predictions.write_text("\n".join(r.model_dump_json() for r in rows))
    write_report(evaluate(rows), output)
    print(f"已写入 {output}。文件推理不计入实时麦克风 P95 验收。")

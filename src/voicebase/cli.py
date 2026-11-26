from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="VoiceBase 本地声音底座")
    parser.add_argument("--models", default="models")
    sub = parser.add_subparsers(dest="command", required=True)
    models = sub.add_parser("models")
    models.add_argument("action", choices=["download", "list"])
    models.add_argument("--components", default="speaker,vad,asr,turn,runtime,diarization,judge")
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--load", action="store_true", help="真实加载模型，并执行轻量推理检查")
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--profiles", default="private/profiles.sqlite3")
    serve.add_argument("--chatgpt-plugin", action="store_true", help="启用只读本地 ChatGPT MCP 插件")
    reply = sub.add_parser("reply-server")
    reply.add_argument("--port", type=int, default=8766)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("manifest")
    evaluation.add_argument("--output", default="artifacts/acceptance.json")
    acquisition = sub.add_parser("collect")
    source = acquisition.add_mutually_exclusive_group(required=True)
    source.add_argument("--input")
    source.add_argument("--microphone", action="store_true")
    acquisition.add_argument("--seconds", type=float, default=10)
    acquisition.add_argument("--participant", required=True, help="参与者的匿名编号")
    acquisition.add_argument("--source", choices=["real", "synthetic", "fixture"], required=True)
    acquisition.add_argument("--split", choices=["enrollment", "development", "blind"], required=True)
    acquisition.add_argument("--scenario", required=True)
    acquisition.add_argument("--overlap", action="store_true", help="真实标签中是否存在多人重叠")
    acquisition.add_argument("--voiced-seconds", type=float, required=True, help="独立标注的有效语音秒数")
    acquisition.add_argument("--address-truth", choices=["yes", "no", "uncertain"], required=True)
    acquisition.add_argument("--registered", action="store_true")
    acquisition.add_argument("--speaker-truth")
    acquisition.add_argument("--registration-date")
    acquisition.add_argument("--session-date")
    acquisition.add_argument("--application-id", default="local-demo")
    acquisition.add_argument("--consent", action="store_true")
    acquisition.add_argument("--dataset", default="private/evaluation")
    dataset = sub.add_parser("evaluate-run")
    dataset.add_argument("manifest")
    dataset.add_argument("--profiles", default="private/profiles.sqlite3")
    dataset.add_argument("--output", default="artifacts/dataset-report.json")
    args = parser.parse_args()
    if args.command == "models":
        from .assets import download_models, model_paths
        if args.action == "download":
            download_models(Path(args.models), args.components.split(","))
        else:
            print(json.dumps({k: {"path": str(v), "present": v.exists()} for k, v in model_paths(Path(args.models)).items()},
                             ensure_ascii=False, indent=2))
    elif args.command == "doctor":
        from .assets import model_paths
        from .backends import LocalBackends
        if args.load:
            backend = LocalBackends(Path(args.models))
            backend.load()
            print(json.dumps({"ready": backend.ready, "components": [s.model_dump() for s in backend.status.values()]},
                             ensure_ascii=False, indent=2))
            if backend.diarizer:
                backend.diarizer.close()
            return 0 if backend.ready else 1
        paths = model_paths(Path(args.models))
        print(json.dumps({k: {"path": str(v), "present": v.exists()} for k, v in paths.items()}, ensure_ascii=False, indent=2))
        return 0 if all(p.exists() for p in paths.values()) else 1
    elif args.command == "serve":
        import uvicorn

        from .server import create_app
        uvicorn.run(create_app(args.models, args.profiles, chatgpt_plugin=args.chatgpt_plugin),
                    host="127.0.0.1", port=args.port)
    elif args.command == "reply-server":
        import uvicorn

        from .reply_server import create_reply_app
        uvicorn.run(create_reply_app(Path(args.models) / "reply-qwen2.5"), host="127.0.0.1", port=args.port)
    elif args.command == "evaluate":
        from .evaluation import evaluate, load_rows, write_report
        report = evaluate(load_rows(Path(args.manifest)))
        write_report(report, Path(args.output))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "passed" else 2
    elif args.command == "collect":
        from .collection import collect
        if not 1 <= args.seconds <= 90 or args.voiced_seconds < 0:
            raise ValueError("录制时间应为 1～90 秒，有效语音时间应非负")
        collect(args)
    elif args.command == "evaluate-run":
        from .collection import run_dataset
        run_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

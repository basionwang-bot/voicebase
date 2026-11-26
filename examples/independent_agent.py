"""Independent Agent consumes VoiceBase; swapping reply models does not change inference.

Usage: python examples/independent_agent.py audio.wav
Defaults to the local Qwen reply adapter. Supply --url and --model to use a
different already-running local OpenAI-compatible model.
"""
import argparse
import json

import numpy as np
import soundfile as sf

from voicebase import SessionConfig, VoiceSDK
from voicebase.agents import AgentConsumer, LocalHTTPReply, LocalMLXReply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--url")
    parser.add_argument("--model", default="qwen3-local")
    args = parser.parse_args()
    sdk = VoiceSDK()
    sdk.load_models()
    model = LocalHTTPReply(args.url, args.model) if args.url else LocalMLXReply(sdk.backends.judge)
    agent = AgentConsumer(sdk.profiles, model, sdk=sdk)
    def consume(event):
        print(json.dumps({"event": event.model_dump()}, ensure_ascii=False))
        response = agent.consume(event)
        if response:
            print(json.dumps({"reply": response}, ensure_ascii=False))
    unsubscribe = sdk.subscribe(consume)
    session_id = sdk.start_session(SessionConfig())
    try:
        audio, rate = sf.read(args.audio, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("示例要求 16 kHz 单声道录音")
        for offset in range(0, len(audio), 1600):
            sdk.push_audio(session_id, audio[offset:offset + 1600])
        sdk.push_audio(session_id, np.zeros(48000, dtype=np.float32))
    finally:
        sdk.finish_session(session_id)
        unsubscribe()
        sdk.close()


if __name__ == "__main__":
    main()

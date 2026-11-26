"""Actual models + independent Agent + real Pipecat pipeline, using clearly synthetic speech."""
import asyncio
import json
import resource
import tempfile
from pathlib import Path

import numpy as np
from pipecat.frames.frames import EndFrame, InputAudioRawFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from voicebase import Consent, SessionConfig, VoiceSDK
from voicebase.agents import AgentConsumer, LocalHTTPReply, LocalMLXReply
from voicebase.integrations.pipecat import VoiceBaseFrame, VoiceBaseProcessor
from voicebase.server import load_wav


async def main():
    audio = load_wav(Path("artifacts/synthetic-friendly.aiff").read_bytes())
    report = {"source": "synthetic-system-tts", "human_participants": 0,
              "physical_microphone_verified": False, "human_acceptance_verified": False}
    with tempfile.TemporaryDirectory() as temporary:
        sdk = VoiceSDK(profile_db=Path(temporary) / "profiles.sqlite3")
        sdk.load_models()
        assert sdk.backends.ready
        technical = load_wav(Path("artifacts/synthetic-fixture.aiff").read_bytes())
        technical_text = sdk.backends.sherpa.transcribe(technical)
        technical_address, _ = sdk.backends.judge.decide(technical_text, "助手", [], None)
        report["unpunctuated_technical_probe"] = {
            "transcript": technical_text, "expected_address": "yes", "actual_address": technical_address,
            "passed": technical_address == "yes",
            "note": "保留 ASR 漏字／对话对象判断失败，不能用顺利的样例替代准确率验收。"}
        profile = sdk.enroll("integration-fixture", "合成回归声音", audio,
                             Consent(registration=True, personal_context=True), "回答先给结论，并简短解释。")
        config = SessionConfig(application_id="integration-fixture")
        events = []
        unsubscribe = sdk.subscribe(events.append)
        session = sdk.start_session(config)
        for offset in range(0, len(audio), 1600):
            sdk.push_audio(session, audio[offset:offset + 1600])
        sdk.push_audio(session, np.zeros(48000, dtype=np.float32))
        sdk.finish_session(session)
        unsubscribe()
        finals = [e for e in events if e.turn_state == "complete" and e.addressed_to_agent == "yes"]
        assert finals, [(e.transcript, e.addressed_to_agent, e.reasons) for e in events]
        event = max(finals, key=lambda e: e.end_s - e.start_s)
        assert event.speaker_id == profile.speaker_id
        assert sdk.resolve_context(event) == profile.preferences
        report["event"] = event.model_dump()
        report["reply_models"] = []
        for model in [LocalMLXReply(sdk.backends.judge),
                      LocalHTTPReply("http://127.0.0.1:8766/v1", "qwen2.5-local")]:
            answer = AgentConsumer(sdk.profiles, model, sdk=sdk).consume(event)
            assert answer and answer["personal_context_used"] and answer["text"]
            report["reply_models"].append(answer)

        class Collector(FrameProcessor):
            def __init__(self):
                super().__init__()
                self.events, self.text = [], []

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, VoiceBaseFrame):
                    self.events.append(frame.event.model_dump())
                if isinstance(frame, TranscriptionFrame):
                    self.text.append(frame.text)
                await self.push_frame(frame, direction)

        collector = Collector()
        processor = VoiceBaseProcessor(sdk, config)
        task = PipelineWorker(Pipeline([processor, collector]), params=PipelineParams(
            audio_in_sample_rate=16000, audio_out_sample_rate=16000))
        runner = WorkerRunner(handle_sigint=False)
        combined = np.concatenate([audio, np.zeros(48000, dtype=np.float32)])
        frames = [InputAudioRawFrame(audio=(np.clip(combined[i:i + 1600], -1, 1) * 32767).astype("<i2").tobytes(),
                                     sample_rate=16000, num_channels=1)
                  for i in range(0, len(combined), 1600)]
        await task.queue_frames(frames + [EndFrame()])
        await asyncio.wait_for(runner.run(task), timeout=90)
        assert collector.text, "Pipecat did not receive a gated final transcription"
        report["pipecat"] = {"observations": len(collector.events), "transcriptions": collector.text}
        stale = event.model_copy(deep=True)
        sdk.delete_speaker("integration-fixture", profile.speaker_id)
        assert sdk.resolve_context(stale) == ""
        report["delete_invalidates_context"] = True
        sdk.close()
    report["client_peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
    report["note"] = "同一合成声音登记及回放只验证管线和接口，不代表跨日真人声纹准确率。"
    Path("artifacts/integration-smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

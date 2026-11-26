from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from pipecat.frames.frames import (
    CancelFrame,
    DataFrame,
    EndFrame,
    InputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voicebase.agents import ContextGate
from voicebase.sdk import VoiceSDK
from voicebase.types import SessionConfig, SpeechEvent


@dataclass
class VoiceBaseFrame(DataFrame):
    event: SpeechEvent


class VoiceBaseProcessor(FrameProcessor):
    """Insert directly after audio transport; this processor includes STT.

    All observations emit VoiceBaseFrame. Only addressed, completed, non-overlapped
    speech produces a TranscriptionFrame for the downstream Agent.
    Use sdk.resolve_context(frame.event) for current, authorized personal preferences.
    """

    def __init__(self, sdk: VoiceSDK, config: SessionConfig | None = None, **kwargs):
        super().__init__(**kwargs)
        self.sdk = sdk
        self.config = config or SessionConfig()
        self.session_id = None
        self._queue = asyncio.Queue(maxsize=100)
        self._drainer = None
        self._unsubscribe = None

    async def _drain(self):
        gate = ContextGate(self.sdk.profiles)
        while True:
            event = await self._queue.get()
            try:
                if event is None:
                    return
                await self.push_frame(VoiceBaseFrame(event=event))
                if gate.can_reply(event) and self.sdk.event(event.session_id, event.turn_id) == event:
                    await self.push_frame(TranscriptionFrame(
                        text=event.transcript, user_id=event.speaker_id or f"guest-{event.anonymous_speaker}",
                        timestamp=datetime.now(UTC).isoformat(), finalized=True,
                        result={"voicebase": event.model_dump()}))
            finally:
                self._queue.task_done()

    async def process_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.session_id = self.sdk.start_session(self.config)
            loop = asyncio.get_running_loop()
            def receive(event):
                if event.session_id == self.session_id:
                    try:
                        caller_loop = asyncio.get_running_loop()
                    except RuntimeError:
                        caller_loop = None
                    if caller_loop is loop:
                        self._queue.put_nowait(event)
                    else:
                        # Backpressure rather than silently dropping identity corrections.
                        asyncio.run_coroutine_threadsafe(self._queue.put(event), loop).result(timeout=10)
            self._unsubscribe = self.sdk.subscribe(receive)
            self._drainer = asyncio.create_task(self._drain())
        elif isinstance(frame, InputAudioRawFrame):
            if frame.sample_rate != 16000 or frame.num_channels != 1:
                raise ValueError("VoiceBaseProcessor 要求 16 kHz 单声道 PCM16；请在 transport 配置采样率")
            if self.session_id is None:
                raise RuntimeError("尚未收到 StartFrame")
            audio = np.frombuffer(frame.audio, dtype="<i2").astype(np.float32) / 32768
            await asyncio.to_thread(self.sdk.push_audio, self.session_id, audio)
            return
        elif isinstance(frame, (EndFrame, CancelFrame)):
            if self.session_id:
                await asyncio.to_thread(self.sdk.finish_session, self.session_id)
            if self._unsubscribe:
                self._unsubscribe()
            if self._drainer:
                await self._queue.put(None)
                await self._drainer
            self.session_id = None
        await self.push_frame(frame, direction)

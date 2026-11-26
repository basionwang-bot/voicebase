from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .backends import LocalBackends
from .profiles import ProfileStore, normalize
from .types import Consent, ContextRef, Profile, SessionConfig, SpeechEvent


class VoiceSDK:
    """Synchronous streaming SDK; callers may drive each session from their own worker.

    push_audio consumes 16 kHz mono float32 PCM. Models are explicit local dependencies.
    No live speech is automatically enrolled, persisted, or used for training.
    """

    def __init__(self, model_dir: str | Path = "models", profile_db: str | Path = "private/profiles.sqlite3",
                 *, backends=None):
        self.backends = backends or LocalBackends(Path(model_dir))
        self.profiles = ProfileStore(profile_db)
        self.sessions: dict[str, VoiceSession] = {}
        self._callbacks: list[Callable[[SpeechEvent], None]] = []
        self._events: dict[tuple[str, str], SpeechEvent] = {}
        self._lock = threading.RLock()

    def load_models(self):
        self.backends.load()

    def subscribe(self, callback: Callable[[SpeechEvent], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(callback)
        def unsubscribe():
            with self._lock:
                if callback in self._callbacks:
                    self._callbacks.remove(callback)
        return unsubscribe

    def emit(self, event: SpeechEvent):
        with self._lock:
            self._events[(event.session_id, event.turn_id)] = event.model_copy(deep=True)
            if len(self._events) > 500:
                self._events.pop(next(iter(self._events)))
            callbacks = list(self._callbacks)
        for callback in callbacks:
            callback(event.model_copy(deep=True))

    def event(self, session_id: str, turn_id: str) -> SpeechEvent | None:
        with self._lock:
            event = self._events.get((session_id, turn_id))
            return event.model_copy(deep=True) if event else None

    def resolve_context(self, event: SpeechEvent) -> str:
        from .agents import ContextGate
        current = self.event(event.session_id, event.turn_id)
        if current is None or current.revision != event.revision or current != event:
            return ""
        return ContextGate(self.profiles).context(current)

    def enroll(self, application_id: str, label: str, audio: np.ndarray, consent: Consent,
               preferences: str = "", speaker_id: str | None = None) -> Profile:
        if not consent.registration:
            raise ValueError("请先取得本人声音登记同意")
        if self.backends.sherpa is None:
            raise RuntimeError("声纹模型尚未加载")
        audio = validate_audio(audio)
        if len(audio) < 16000 * 3 or len(audio) > 16000 * 90:
            raise ValueError("请提供 3～90 秒仅含本人声音的登记录音；建议分三段共 45 秒")
        vad = self.backends.sherpa.new_vad(300)
        for i in range(0, len(audio), 512):
            vad.accept_waveform(audio[i:i + 512])
        vad.flush()
        segments = []
        while not vad.empty():
            segments.append(np.asarray(vad.front.samples, dtype=np.float32))
            vad.pop()
        voiced = np.concatenate(segments) if segments else np.empty(0, dtype=np.float32)
        if len(voiced) < 48000:
            raise ValueError("有效说话不足 3 秒，请重新录制")
        # Check the enrollment for overlapping or multiple voices when diarization is ready.
        if self.backends.diarizer is not None:
            stream = self.backends.diarizer.new_stream()
            try:
                stream.push(audio)
                stream.finish()
                regions = stream.regions(0, len(audio) / 16000)
                labels = {r[2] for r in regions if r[2] is not None and r[1] - r[0] >= 0.3}
                if any(r[3] for r in regions) or len(labels) > 1:
                    raise ValueError("登记录音检测到多人或重叠声音，请单独录制本人声音")
            finally:
                stream.close()
        vectors = []
        for i in range(0, len(voiced), 16000 * 15):
            part = voiced[i:i + 16000 * 15]
            if len(part) >= 48000:
                vectors.append(self.backends.sherpa.embedding(part))
        if not vectors:
            raise ValueError("没有可登记的声音片段")
        return self.profiles.enroll(application_id, label, normalize(np.mean(vectors, axis=0)),
                                    self.backends.sherpa.speaker_revision, consent, preferences, speaker_id)

    def start_session(self, config: SessionConfig | None = None) -> str:
        config = config or SessionConfig()
        if config.retain_evaluation:
            raise ValueError("评测录音使用独立 consent manifest 采集工具；实时会话默认不留存音频")
        if not self.backends.ready:
            raise RuntimeError("真实声音链路尚未就绪，请先执行 voicebase models download 和 voicebase doctor")
        with self._lock:
            if len(self.sessions) >= 4:
                raise RuntimeError("首版最多同时四个本地会话")
            session_id = uuid.uuid4().hex
            self.sessions[session_id] = VoiceSession(self, session_id, config)
        return session_id

    def push_audio(self, session_id: str, audio: np.ndarray):
        self.sessions[session_id].push(validate_audio(audio))

    def finish_session(self, session_id: str):
        session = self.sessions.get(session_id)
        if session:
            try:
                session.finish()
            finally:
                self.sessions.pop(session_id, None)

    def correct(self, session_id: str, turn_id: str, speaker_id: str | None) -> SpeechEvent:
        event = self.event(session_id, turn_id)
        if event is None:
            raise KeyError("发言已不存在")
        if event.overlap:
            raise ValueError("重叠发言不能直接归到一个人，请重新单独讲话")
        profile = self.profiles.get(event.application_id, speaker_id) if speaker_id else None
        if speaker_id and not profile:
            raise KeyError("用户不属于当前应用或已删除")
        revised = event.model_copy(deep=True)
        revised.revision += 1
        revised.speaker_id = profile.speaker_id if profile else None
        revised.speaker_label = profile.label if profile else "未确认"
        revised.identity_state = "confirmed" if profile else "unknown"
        revised.identity_score = None
        revised.identity_margin = None
        revised.context_ref = None
        if profile and profile.consent.personal_context and revised.addressed_to_agent == "yes" and revised.turn_state == "complete":
            revised.context_ref = ContextRef(application_id=profile.application_id, speaker_id=profile.speaker_id,
                                             profile_version=profile.version)
        revised.reasons.append("人工纠正身份；未自动修改声音档案")
        self.emit(revised)
        return revised

    def delete_speaker(self, application_id: str, speaker_id: str) -> bool:
        deleted = self.profiles.delete(application_id, speaker_id)
        with self._lock:
            events = list(self._events.values())
        for event in events:
            if event.application_id == application_id and event.speaker_id == speaker_id:
                updated = event.model_copy(deep=True)
                updated.revision += 1
                updated.speaker_id = None
                updated.speaker_label = "用户已删除"
                updated.identity_state = "unknown"
                updated.context_ref = None
                updated.reasons.append("声音档案已删除；旧的个人上下文引用失效")
                self.emit(updated)
        return deleted

    def close(self):
        for session_id in list(self.sessions):
            self.finish_session(session_id)
        if self.backends.diarizer is not None:
            self.backends.diarizer.close()
        self.profiles.close()


def validate_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("输入必须是有限数值的单声道 float32 PCM")
    if len(audio) > 16000 * 90:
        raise ValueError("单次输入超过 90 秒，请分块输入")
    if np.any(np.abs(audio) > 1.01):
        raise ValueError("输入 PCM 必须归一化到 -1～1")
    return np.ascontiguousarray(audio)


class VoiceSession:
    def __init__(self, sdk: VoiceSDK, session_id: str, config: SessionConfig):
        self.sdk, self.id, self.config = sdk, session_id, config
        self.backend = sdk.backends
        self.vad = self.backend.sherpa.new_vad(config.silence_ms)
        self.diar = self.backend.diarizer.new_stream()
        self._lock = threading.RLock()
        self.position = 0
        self.pending = np.empty(0, dtype=np.float32)
        self.preroll = deque(maxlen=3)
        self.chunks: list[np.ndarray] = []
        self.start_sample = 0
        self.voiced_samples = 0
        self.last_voice = 0
        self.last_candidate = 0
        self.turn_id = ""
        self.revision = 0
        self.identity_ready_wall = None
        self.history: list[dict] = []
        self.closed = False
        self.revisions = {"speaker": self.backend.sherpa.speaker_revision,
                          "asr": self.backend.sherpa.asr_revision,
                          "turn": self.backend.turn.revision, "judge": self.backend.judge.revision,
                          "diarization": self.backend.diarizer.revision}

    def push(self, audio: np.ndarray):
        with self._lock:
            if self.closed:
                raise RuntimeError("会话已经结束")
            self.pending = np.concatenate([self.pending, audio])
            while len(self.pending) >= 1600:
                chunk, self.pending = self.pending[:1600], self.pending[1600:]
                self._chunk(chunk)

    def _chunk(self, chunk: np.ndarray):
        arrived = time.perf_counter()
        self.diar.push(chunk)
        self.vad.accept_waveform(chunk)
        # VAD owns its own completed segment buffer; we only need its activity signal.
        while not self.vad.empty():
            self.vad.pop()
        active = self.vad.is_speech_detected()
        if active and not self.chunks:
            lead = list(self.preroll)
            self.start_sample = self.position - sum(len(p) for p in lead)
            self.chunks = lead
            self.turn_id = uuid.uuid4().hex
            self.revision = 0
            self.voiced_samples = 0
            self.identity_ready_wall = None
        self.position += len(chunk)
        if self.chunks or active:
            self.chunks.append(chunk.copy())
            if active:
                self.voiced_samples += len(chunk)
                self.last_voice = self.position
            if self.voiced_samples >= 24000 and self.identity_ready_wall is None:
                self.identity_ready_wall = arrived
            if self.voiced_samples >= 24000 and self.position - self.last_candidate >= 8000:
                self._candidate()
                self.last_candidate = self.position
            silence = (self.position - self.last_voice) / 16000
            duration = (self.position - self.start_sample) / 16000
            if not active and silence >= self.config.silence_ms / 1000:
                audio = np.concatenate(self.chunks)
                p = self.backend.turn.probability(audio)
                if p >= 0.5 or silence >= 2.0:
                    self._finalize(forced=p < 0.5)
            elif duration >= self.config.max_turn_s:
                self._finalize(forced=True)
        self.preroll.append(chunk.copy())

    def _identity(self, audio: np.ndarray, duration_s: float, overlap: bool, stable_diar: bool):
        reasons = []
        if overlap or not stable_diar:
            return None, None, None, "unknown", ["重叠发言或说话人尚不稳定"]
        if duration_s < self.config.min_identity_speech_s:
            return None, None, None, "unknown", ["有效声音不足 1.5 秒"]
        vector = self.backend.sherpa.embedding(audio)
        profile, score, margin = self.sdk.profiles.search(self.config.application_id, vector,
                                                        self.backend.sherpa.speaker_revision)
        state = "unknown"
        if profile and score >= self.config.identity_threshold:
            state = "confirmed" if margin >= self.config.identity_margin else "candidate"
            if state == "candidate":
                reasons.append("与其他登记用户过于接近")
        else:
            reasons.append("未匹配登记用户，按访客处理")
            profile = None
        return profile, score, margin, state, reasons

    def _candidate(self):
        audio = np.concatenate(self.chunks)[-48000:]
        end = self.position / 16000
        regions = self.diar.regions(max(self.start_sample / 16000, end - len(audio) / 16000), end)
        labels = {r[2] for r in regions if r[2] is not None}
        overlap = any(r[3] for r in regions)
        t = time.perf_counter()
        profile, score, margin, state, reasons = self._identity(audio, len(audio) / 16000,
                                                             overlap, len(labels) == 1)
        self.revision += 1
        event = SpeechEvent(session_id=self.id, application_id=self.config.application_id,
                            turn_id=self.turn_id, revision=self.revision,
                            start_s=self.start_sample / 16000, end_s=end,
                            speaker_id=profile.speaker_id if profile else None,
                            speaker_label=profile.label if profile else "未确认",
                            anonymous_speaker=next(iter(labels)) if len(labels) == 1 else None,
                            identity_state=state, identity_score=score,
                            identity_margin=margin, overlap=overlap, reasons=reasons + ["发言进行中；不读取个人上下文"],
                            timings_ms={"identity_compute": (time.perf_counter() - t) * 1000,
                                        "identity_ready_to_result": (time.perf_counter() - self.identity_ready_wall) * 1000},
                            model_revisions=self.revisions)
        self.sdk.emit(event)

    def _finalize(self, forced: bool = False):
        if not self.chunks:
            return
        audio = np.concatenate(self.chunks)
        begin, end = self.start_sample / 16000, self.position / 16000
        regions = self.diar.regions(begin, end)
        # Merge consecutive regions for the same speaker, but retain overlapping regions as unknown.
        merged = []
        for region in regions:
            if merged and merged[-1][2:] == region[2:] and region[0] - merged[-1][1] < 0.25:
                merged[-1] = (merged[-1][0], region[1], region[2], region[3])
            else:
                merged.append(region)
        emitted = 0
        for start, stop, label, overlap in merged:
            part = audio[max(0, int((start - begin) * 16000)):int((stop - begin) * 16000)]
            if len(part) < 1600:
                continue
            times = {}
            t = time.perf_counter()
            profile, score, margin, state, reasons = self._identity(part, min(len(part), self.voiced_samples) / 16000,
                                                                 overlap, label is not None)
            times["identity_compute"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            transcript = self.backend.sherpa.transcribe(part)
            times["asr_compute"] = (time.perf_counter() - t) * 1000
            # Drop nonspeech boundary padding, not unrecognized substantial speech.
            # Benchmark truth rows remain in the denominator independently of emitted events.
            if not transcript and not overlap and (label is None or len(part) < 6400):
                continue
            t = time.perf_counter()
            address, reason = self.backend.judge.decide(transcript, self.config.agent_name, self.history,
                                                        profile.speaker_id if profile else None,
                                                        [p.label for p in self.sdk.profiles.list(self.config.application_id)])
            times["dialogue_compute"] = (time.perf_counter() - t) * 1000
            times["audio_duration"] = len(part) / 16
            reasons.append(reason)
            if forced:
                address = "uncertain"
                reasons.append("未取得可靠话轮结束，禁止自动回应")
            if overlap:
                address = "uncertain"
            context = None
            if (profile and profile.consent.personal_context and state == "confirmed"
                    and address == "yes" and not overlap and not forced):
                context = ContextRef(application_id=profile.application_id, speaker_id=profile.speaker_id,
                                     profile_version=profile.version)
            turn_id = self.turn_id if emitted == 0 else f"{self.turn_id}-{emitted}"
            self.revision += 1
            event = SpeechEvent(session_id=self.id, application_id=self.config.application_id,
                                turn_id=turn_id, revision=self.revision, start_s=start, end_s=stop,
                                speaker_id=profile.speaker_id if profile else None,
                                speaker_label=profile.label if profile else "访客／未确认",
                                anonymous_speaker=label, transcript=transcript, identity_state=state,
                                identity_score=score, identity_margin=margin, addressed_to_agent=address,
                                turn_state="complete", overlap=overlap, context_ref=context, reasons=reasons,
                                timings_ms=times, model_revisions=self.revisions)
            self.sdk.emit(event)
            emitted += 1
            if transcript:
                self.history.append({"speaker_id": event.speaker_id, "text": transcript,
                                     "addressed_to_agent": address})
                self.history = self.history[-6:]
        if not emitted:
            previous = self.sdk.event(self.id, self.turn_id)
            if previous:
                withdrawn = previous.model_copy(deep=True)
                withdrawn.revision += 1
                withdrawn.turn_state = "retracted"
                withdrawn.context_ref = None
                withdrawn.reasons.append("边界片段未形成可用发言")
                self.sdk.emit(withdrawn)
        self.chunks = []
        self.voiced_samples = 0

    def finish(self):
        with self._lock:
            if self.closed:
                return
            try:
                if len(self.pending):
                    chunk = np.pad(self.pending, (0, 1600 - len(self.pending)))
                    self._chunk(chunk)
                    self.pending = np.empty(0, dtype=np.float32)
                self.diar.finish()
                self._finalize(forced=True)
            finally:
                self.closed = True
                self.chunks.clear()
                self.history.clear()
                self.diar.close()

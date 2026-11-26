from __future__ import annotations

import asyncio
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.signal import resample_poly
from starlette.formparsers import MultiPartParser

from .agents import AgentConsumer, LocalHTTPReply, LocalMLXReply
from .sdk import VoiceSDK
from .types import Consent, SessionConfig


class Correction(BaseModel):
    session_id: str
    turn_id: str
    speaker_id: str | None = None


def local_origin(origin: str | None) -> bool:
    if not origin:
        return True  # native SDK / command-line clients do not send browser Origin headers
    parsed = urlparse(origin)
    return parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}


def load_wav(data: bytes) -> np.ndarray:
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("录音文件超过 8 MB")
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if audio.shape[1] != 1:
        audio = audio.mean(axis=1, keepdims=True)
    audio = audio[:, 0]
    if not 8000 <= rate <= 96000 or len(audio) / rate > 90:
        raise ValueError("仅支持 8～96 kHz、90 秒以内录音")
    if rate != 16000:
        import math
        gcd = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // gcd, rate // gcd)
    return audio.astype(np.float32)


def create_app(model_dir="models", profile_db="private/profiles.sqlite3", *, sdk=None, load_models=True,
               chatgpt_plugin=False):
    sdk = sdk or VoiceSDK(model_dir, profile_db)
    loading = {"active": load_models, "error": None}
    bridge = mcp = None
    if chatgpt_plugin:
        from .integrations.chatgpt import ChatGPTBridge, create_mcp
        bridge = ChatGPTBridge(sdk)
        mcp = create_mcp(bridge)
        mcp_app = mcp.streamable_http_app()

    async def load():
        try:
            await asyncio.to_thread(sdk.load_models)
        except Exception as e:
            loading["error"] = str(e)
        finally:
            loading["active"] = False

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(load()) if load_models else None
        try:
            if mcp:
                async with mcp.session_manager.run():
                    yield
            else:
                yield
        finally:
            if bridge:
                bridge.close()
            if task:
                await task
            await asyncio.to_thread(sdk.close)

    app = FastAPI(title="VoiceBase local", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.sdk = sdk
    app.state.chatgpt_bridge = bridge
    # All request bodies below are capped at 9 MB. Keep multipart audio in memory,
    # rather than spilling Starlette's default >1 MB upload to a temporary file.
    MultiPartParser.spool_max_size = 10 * 1024 * 1024

    @app.middleware("http")
    async def loopback_boundary(request: Request, call_next):
        host = urlparse("http://" + request.headers.get("host", "")).hostname
        if host not in {"localhost", "127.0.0.1", "::1", "testserver"}:
            return JSONResponse({"detail": "首版仅提供本机访问"}, status_code=403)
        if not local_origin(request.headers.get("origin")):
            return JSONResponse({"detail": "拒绝跨站请求"}, status_code=403)
        length = request.headers.get("content-length")
        if length and (not length.isdigit() or int(length) > 9 * 1024 * 1024):
            return JSONResponse({"detail": "请求过大"}, status_code=413)
        if request.method in {"POST", "PUT", "PATCH"}:
            parts = []
            size = 0
            async for part in request.stream():
                size += len(part)
                if size > 9 * 1024 * 1024:
                    return JSONResponse({"detail": "请求过大"}, status_code=413)
                parts.append(part)
            request._body = b"".join(parts)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        return response

    @app.get("/api/status")
    def status():
        return {"ready": sdk.backends.ready, "loading": loading["active"], "load_error": loading["error"],
                "components": [s.model_dump() for s in sdk.backends.status.values()],
                "raw_audio_retained": False, "validation": "真实多人验收待采集",
                "local_only": True, "sdk_version": "0.1.0", "chatgpt_plugin": bool(bridge)}

    @app.get("/api/plugin/status")
    def plugin_status():
        return bridge.status() if bridge else {"enabled": False, "shared_sessions": []}

    @app.get("/api/profiles")
    def profiles(application_id: str = "local-demo"):
        return [p.model_dump(exclude={"preferences", "embedding_model"})
                for p in sdk.profiles.list(application_id)]

    @app.get("/api/events/{session_id}/{turn_id}")
    def current_event(session_id: str, turn_id: str):
        event = sdk.event(session_id, turn_id)
        if event is None:
            raise HTTPException(404, "会话事件已失效")
        return event.model_dump()

    @app.post("/api/profiles")
    async def enroll(audio: UploadFile = File(...), label: str = Form(...),
                     preferences: str = Form(""), registration_consent: bool = Form(False),
                     personal_context_consent: bool = Form(False), application_id: str = Form("local-demo"),
                     speaker_id: str | None = Form(None)):
        SessionConfig(application_id=application_id)
        try:
            data = await audio.read(8 * 1024 * 1024 + 1)
            waveform = load_wav(data)
            profile = await asyncio.to_thread(sdk.enroll, application_id, label, waveform,
                                               Consent(registration=registration_consent,
                                                       personal_context=personal_context_consent),
                                               preferences, speaker_id)
            return profile.model_dump()
        except (ValueError, RuntimeError) as e:
            raise HTTPException(422, str(e)) from e

    @app.delete("/api/profiles/{speaker_id}")
    def delete(speaker_id: str, application_id: str = "local-demo"):
        return {"deleted": sdk.delete_speaker(application_id, speaker_id)}

    @app.post("/api/corrections")
    def correct(body: Correction):
        try:
            return sdk.correct(body.session_id, body.turn_id, body.speaker_id).model_dump()
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/api/analyze")
    async def analyze(audio: UploadFile = File(...), application_id: str = Form("local-demo"),
                      participant_consent: bool = Form(False)):
        if not participant_consent:
            raise HTTPException(422, "分析录音需要确认参与者同意")
        if not sdk.backends.ready:
            raise HTTPException(503, "真实模型尚未就绪")
        events = []
        try:
            waveform = load_wav(await audio.read(8 * 1024 * 1024 + 1))
        except (ValueError, RuntimeError) as e:
            raise HTTPException(422, str(e)) from e
        session_id = sdk.start_session(SessionConfig(application_id=application_id))
        unsubscribe = sdk.subscribe(lambda event: events.append(event.model_dump()) if event.session_id == session_id else None)
        def run_file():
            for i in range(0, len(waveform), 1600):
                sdk.push_audio(session_id, waveform[i:i + 1600])
            sdk.push_audio(session_id, np.zeros(48000, dtype=np.float32))
            sdk.finish_session(session_id)
        try:
            await asyncio.to_thread(run_file)
        finally:
            unsubscribe()
            sdk.finish_session(session_id)
        return {"events": events, "evidence": "real_audio_file", "live_microphone_verified": False}

    @app.websocket("/api/stream")
    async def stream(ws: WebSocket):
        host = urlparse("http://" + ws.headers.get("host", "")).hostname
        if host not in {"localhost", "127.0.0.1", "::1", "testserver"} or not local_origin(ws.headers.get("origin")):
            await ws.close(code=1008)
            return
        await ws.accept()
        session_id = None
        unsubscribe = None
        sender = None
        queue = asyncio.Queue(maxsize=100)
        loop = asyncio.get_running_loop()
        consumer = None
        response_tasks: set[asyncio.Task] = set()

        async def respond(event):
            try:
                started = time.perf_counter()
                response = await asyncio.to_thread(consumer.consume, event)
                if response and sdk.event(event.session_id, event.turn_id) == event:
                    response["reply_compute_ms"] = (time.perf_counter() - started) * 1000
                    await queue.put({"type": "reply", **response})
            except Exception as e:
                await queue.put({"type": "reply_error", "detail": str(e)})

        def enqueue(event):
            if event.session_id != session_id:
                return
            def put():
                if queue.full():
                    while not queue.empty():
                        queue.get_nowait()
                    queue.put_nowait({"type": "error", "detail": "事件消费者过慢，请停止后重新开始"})
                    return
                queue.put_nowait({"type": "speech", "event": event.model_dump()})
                if consumer and event.turn_state == "complete":
                    task = asyncio.create_task(respond(event))
                    response_tasks.add(task)
                    task.add_done_callback(response_tasks.discard)
            loop.call_soon_threadsafe(put)

        async def send():
            while True:
                await ws.send_json(await queue.get())

        try:
            init = await asyncio.wait_for(ws.receive_json(), timeout=15)
            if not init.get("participant_consent"):
                await ws.send_json({"type": "error", "detail": "请先确认参与者知道并同意本次实时分析"})
                return
            config = SessionConfig.model_validate(init.get("config", {}))
            session_id = await asyncio.to_thread(sdk.start_session, config)
            if init.get("share_with_chatgpt"):
                if not bridge:
                    raise ValueError("启动服务时需要 --chatgpt-plugin")
                bridge.share(session_id)
            if init.get("auto_reply"):
                backend = init.get("reply_backend", "qwen3-local")
                model = (LocalMLXReply(sdk.backends.judge) if backend == "qwen3-local"
                         else LocalHTTPReply(init.get("reply_url", "http://127.0.0.1:11434/v1"), backend))
                consumer = AgentConsumer(sdk.profiles, model, sdk=sdk)
            unsubscribe = sdk.subscribe(enqueue)
            await ws.send_json({"type": "started", "session_id": session_id,
                                "shared_with_chatgpt": bool(init.get("share_with_chatgpt"))})
            sender = asyncio.create_task(send())
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    data = message["bytes"]
                    if len(data) % 4 or len(data) > 32000:
                        raise ValueError("每包最多 0.5 秒单声道 float32 PCM")
                    await asyncio.to_thread(sdk.push_audio, session_id, np.frombuffer(data, dtype="<f4"))
                elif message.get("text") == "stop":
                    if bridge:
                        bridge.revoke(session_id)
                    await asyncio.to_thread(sdk.finish_session, session_id)
                    # Deliver queued events before the explicit stop acknowledgement.
                    await queue.put({"type": "stopped"})
                    await asyncio.sleep(0)
                    break
        except (TimeoutError, WebSocketDisconnect):
            pass
        except Exception as e:
            try:
                await ws.send_json({"type": "error", "detail": str(e)})
            except Exception:
                pass
        finally:
            if session_id:
                if bridge:
                    bridge.revoke(session_id)
                await asyncio.to_thread(sdk.finish_session, session_id)
            if unsubscribe:
                unsubscribe()
            for task in response_tasks:
                task.cancel()
            if sender:
                sender.cancel()
            try:
                await ws.close()
            except Exception:
                pass

    web = Path(__file__).parent / "web"
    if mcp:
        app.mount("/mcp", mcp_app)
    app.mount("/static", StaticFiles(directory=web), name="static")

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")

    @app.get("/docs", include_in_schema=False)
    def api_docs():
        return FileResponse(web / "api-docs.html")

    return app

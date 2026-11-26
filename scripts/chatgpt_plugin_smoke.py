"""Actual inference -> live WS -> MCP SDK, using synthetic audio and a disposable gallery."""
import asyncio
import json
import socket
import tempfile
from pathlib import Path

import httpx
import numpy as np
import uvicorn
import websockets
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from voicebase import Consent, VoiceSDK
from voicebase.server import create_app, load_wav


async def main():
    report = {"source": "synthetic-system-tts", "human_participants": 0,
              "physical_microphone_verified": False, "native_chatgpt_voice_verified": False,
              "note": "同一合成声音登记与回放只证明接口管线，不证明跨日真人识别、实时延迟或官方语音同步。"}
    audio = load_wav(Path("artifacts/synthetic-friendly.aiff").read_bytes())
    with tempfile.TemporaryDirectory() as directory:
        sdk = VoiceSDK(profile_db=Path(directory) / "profiles.db")
        await asyncio.to_thread(sdk.load_models)
        profile = await asyncio.to_thread(sdk.enroll, "local-demo", "合成管线测试声音", audio,
                                         Consent(registration=True, personal_context=True), "不应由插件导出")
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        app = create_app(sdk=sdk, load_models=False, chatgpt_plugin=True)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                    await asyncio.sleep(.05)
            base = f"http://127.0.0.1:{port}"
            async with streamable_http_client(base + "/mcp/") as (read, write, _):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    tools = await client.list_tools()
                    report["tools"] = [t.name for t in tools.tools]
                    assert all(t.annotations.readOnlyHint for t in tools.tools)
                    result = await client.call_tool("get_current_speaker", {})
                    assert result.structuredContent["status"] == "no_shared_session"
                    async with websockets.connect(f"ws://127.0.0.1:{port}/api/stream") as ws:
                        await ws.send(json.dumps({"participant_consent": True,
                                                  "share_with_chatgpt": True, "auto_reply": False}))
                        started = json.loads(await ws.recv())
                        assert started["type"] == "started" and started["shared_with_chatgpt"]
                        combined = np.concatenate([audio, np.zeros(48000, dtype=np.float32)])
                        for offset in range(0, len(combined), 1600):
                            await ws.send(combined[offset:offset + 1600].astype("<f4").tobytes())
                        async with asyncio.timeout(30):
                            while True:
                                message = json.loads(await ws.recv())
                                assert message["type"] != "error", message
                                if message["type"] == "speech" and message["event"]["turn_state"] == "complete":
                                    break
                        # A stopped session must not be shared, so read while the WS is active.
                        result = await client.call_tool("get_current_speaker", {})
                        observed = result.structuredContent
                        report["recognized_turn"] = observed
                        assert observed["status"] == "fresh", observed
                        assert observed["utterance"]["speaker_id"] == profile.speaker_id, observed
                        assert observed["utterance"]["transcript"], observed
                        assert "不应由插件导出" not in str(observed)
                        async with httpx.AsyncClient() as http:
                            correction = await http.post(base + "/api/corrections", json={
                                "session_id": started["session_id"],
                                "turn_id": observed["utterance"]["turn_id"], "speaker_id": None})
                            correction.raise_for_status()
                        reread = await client.call_tool("get_voice_turn", {
                            "session_id": started["session_id"], "turn_id": observed["utterance"]["turn_id"]})
                        report["correction"] = reread.structuredContent
                        assert reread.structuredContent["utterance"]["speaker_id"] is None
                        assert reread.structuredContent["utterance"]["revision"] > observed["utterance"]["revision"]
                        await ws.send("stop")
                        async with asyncio.timeout(10):
                            while json.loads(await ws.recv())["type"] != "stopped":
                                pass
                    after = await client.call_tool("get_current_speaker", {})
                    report["after_stop"] = after.structuredContent
                    assert after.structuredContent["status"] == "no_shared_session"
            report["pipeline_passed"] = True
        finally:
            server.should_exit = True
            await task
    Path("artifacts/chatgpt-plugin-smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

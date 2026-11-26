from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voicebase import Consent, SpeechEvent, VoiceSDK
from voicebase.integrations.chatgpt import ChatGPTBridge
from voicebase.server import create_app
from voicebase.types import SessionConfig


@pytest.fixture
def setup(tmp_path):
    sdk = VoiceSDK(profile_db=tmp_path / "profiles.db",
                   backends=SimpleNamespace(ready=True, diarizer=None, status={}))
    now = [10.0]
    bridge = ChatGPTBridge(sdk, clock=lambda: now[0])
    profile = sdk.profiles.enroll("local-demo", "测试甲", np.array([1., 0.]), "fixture",
                                  Consent(registration=True, personal_context=True), "不允许插件导出的偏好")
    sdk.sessions["session"] = SimpleNamespace(config=SessionConfig())
    yield sdk, bridge, profile, now
    bridge.close()
    sdk.sessions.clear()
    sdk.close()


def observation(profile, **changes):
    data = dict(session_id="session", application_id="local-demo", turn_id="turn",
                start_s=1, end_s=4, speaker_id=profile.speaker_id, speaker_label=profile.label,
                identity_state="confirmed", addressed_to_agent="yes", turn_state="complete",
                transcript="助手，刚才是谁在说话？", evidence="protocol_fixture")
    data.update(changes)
    return SpeechEvent(**data)


def test_unshared_and_other_application_never_export_identity(setup):
    sdk, bridge, profile, _ = setup
    sdk.emit(observation(profile))
    assert bridge.get_turn()["status"] == "no_shared_session"
    sdk.sessions["other"] = SimpleNamespace(config=SessionConfig(application_id="other-app"))
    with pytest.raises(ValueError):
        bridge.share("other")
    assert bridge.get_turn("other")["utterance"] is None


def test_fresh_identity_export_is_minimal_and_revocable(setup):
    sdk, bridge, profile, _ = setup
    bridge.share("session")
    sdk.emit(observation(profile))
    result = bridge.get_turn()
    assert result["status"] == "fresh"
    assert result["utterance"]["speaker_label"] == "测试甲"
    assert result["utterance"]["evidence"] == "protocol_fixture"
    assert "偏好" not in str(result)
    assert "context_ref" not in result["utterance"]
    bridge.revoke("session")
    assert bridge.get_turn("session", "turn")["status"] == "not_shared"


@pytest.mark.parametrize("changes", [
    {"identity_state": "candidate"}, {"identity_state": "unknown"},
    {"overlap": True}, {"turn_state": "open"}, {"turn_state": "retracted"},
])
def test_uncertain_overlap_or_incomplete_result_never_names_speaker(setup, changes):
    sdk, bridge, profile, _ = setup
    bridge.share("session")
    sdk.emit(observation(profile, **changes))
    event = bridge.get_turn()["utterance"]
    assert event["identity_usable"] is False
    assert event["speaker_id"] is None
    assert event["speaker_label"] is None


def test_correction_delete_and_expiry_revalidate_the_same_turn(setup):
    sdk, bridge, profile, now = setup
    bridge.share("session")
    sdk.emit(observation(profile))
    other = sdk.profiles.enroll("local-demo", "测试乙", np.array([0., 1.]), "fixture",
                                Consent(registration=True))
    now[0] += 2
    sdk.correct("session", "turn", other.speaker_id)
    event = bridge.get_turn()["utterance"]
    assert event["speaker_label"] == "测试乙"
    assert event["revision"] == 2
    assert event["age_seconds"] == 2
    now[0] += 20
    sdk.correct("session", "turn", profile.speaker_id)
    assert bridge.get_turn()["status"] == "stale"
    assert bridge.get_turn()["utterance"]["speaker_label"] is None
    sdk.delete_speaker("local-demo", profile.speaker_id)
    event = bridge.get_turn(max_age_seconds=60)["utterance"]
    assert event["identity_state"] == "unknown"
    assert event["identity_usable"] is False


def test_multiple_sessions_and_latest_open_turn_cannot_reuse_old_identity(setup):
    sdk, bridge, profile, _ = setup
    bridge.share("session")
    sdk.emit(observation(profile))
    sdk.emit(observation(profile, turn_id="new-turn", turn_state="open"))
    assert bridge.get_turn()["status"] == "pending"
    assert bridge.get_turn()["utterance"]["speaker_label"] is None
    sdk.sessions["second"] = SimpleNamespace(config=SessionConfig())
    bridge.share("second")
    assert bridge.get_turn()["status"] == "multiple_sessions"
    assert bridge.get_turn("session", "turn")["utterance"]["speaker_label"] == "测试甲"
    sdk.sessions.pop("session")
    assert bridge.get_turn("session", "turn")["status"] == "not_shared"


def test_short_new_utterance_without_an_event_does_not_reuse_previous_speaker(setup):
    sdk, bridge, profile, _ = setup
    bridge.share("session")
    sdk.emit(observation(profile))
    sdk.sessions["session"].turn_id = "new-short-turn"
    sdk.sessions["session"].chunks = [np.zeros(1600)]
    result = bridge.get_turn()
    assert result["status"] == "pending"
    assert result["utterance"] is None


def test_mcp_protocol_tools_are_read_only_and_local(tmp_path):
    sdk = VoiceSDK(profile_db=tmp_path / "profiles.db")
    app = create_app(sdk=sdk, load_models=False, chatgpt_plugin=True)
    headers = {"accept": "application/json, text/event-stream"}
    with TestClient(app) as client:
        def rpc(method, params, identifier=1, extra_headers=None):
            return client.post("/mcp/", json={"jsonrpc": "2.0", "id": identifier,
                                               "method": method, "params": params},
                               headers=headers | (extra_headers or {}))
        init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                   "clientInfo": {"name": "voicebase-test", "version": "1"}})
        assert init.status_code == 200
        assert init.json()["result"]["serverInfo"]["name"] == "VoiceBase"
        tools = rpc("tools/list", {}).json()["result"]["tools"]
        assert {t["name"] for t in tools} == {"voicebase_status", "get_current_speaker", "get_voice_turn"}
        assert all(t["annotations"]["readOnlyHint"] for t in tools)
        result = rpc("tools/call", {"name": "get_current_speaker", "arguments": {}}).json()["result"]
        assert result["structuredContent"]["status"] == "no_shared_session"
        assert rpc("tools/list", {}, extra_headers={"origin": "https://evil.example"}).status_code == 403
        assert rpc("tools/list", {}, extra_headers={"host": "evil.example"}).status_code == 403
        invalid = rpc("tools/call", {"name": "get_voice_turn", "arguments": {
            "session_id": "s", "turn_id": "t", "max_age_seconds": 999,
        }}).json()["result"]
        assert invalid["isError"]

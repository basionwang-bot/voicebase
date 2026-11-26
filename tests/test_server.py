import numpy as np
from fastapi.testclient import TestClient

from voicebase import Consent, VoiceSDK
from voicebase.server import create_app


def client(tmp_path):
    sdk = VoiceSDK(profile_db=tmp_path / "profiles.db")
    return sdk, TestClient(create_app(sdk=sdk, load_models=False))


def test_demo_and_openapi_work_without_models(tmp_path):
    sdk, app = client(tmp_path)
    with app:
        assert app.get("/").status_code == 200
        assert app.get("/openapi.json").status_code == 200
        status = app.get("/api/status").json()
        assert not status["ready"]
        assert status["raw_audio_retained"] is False


def test_untrusted_origin_and_host_cannot_mutate_profiles(tmp_path):
    sdk, app = client(tmp_path)
    p = sdk.profiles.enroll("local-demo", "甲", np.array([1, 0]), "fake", Consent(registration=True))
    with app:
        assert app.delete("/api/profiles/" + p.speaker_id, headers={"origin": "https://evil.example"}).status_code == 403
        assert app.delete("/api/profiles/" + p.speaker_id, headers={"host": "evil.example"}).status_code == 403
        assert len(app.get("/api/profiles").json()) == 1


def test_profile_gallery_never_returns_personal_preferences(tmp_path):
    sdk, app = client(tmp_path)
    sdk.profiles.enroll("local-demo", "甲", np.array([1, 0]), "fake",
                        Consent(registration=True, personal_context=True), "只允许确认后的对话读取")
    with app:
        listed = app.get("/api/profiles").json()[0]
        assert "preferences" not in listed
        assert "embedding_model" not in listed
        assert listed["label"] == "甲"


def test_stream_requires_participant_consent(tmp_path):
    sdk, app = client(tmp_path)
    with app:
        with app.websocket_connect("/api/stream") as ws:
            ws.send_json({"participant_consent": False})
            message = ws.receive_json()
            assert message["type"] == "error"
            assert "同意" in message["detail"]
        assert not sdk.sessions


def test_stream_does_not_fake_results_without_models(tmp_path):
    sdk, app = client(tmp_path)
    with app:
        with app.websocket_connect("/api/stream") as ws:
            ws.send_json({"participant_consent": True})
            message = ws.receive_json()
            assert message["type"] == "error"
            assert "尚未就绪" in message["detail"]
        assert not sdk.sessions

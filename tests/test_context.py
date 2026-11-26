import numpy as np
import pytest

from voicebase import Consent, SpeechEvent, VoiceSDK
from voicebase.agents import AgentConsumer, ContextGate
from voicebase.profiles import ProfileStore
from voicebase.types import ContextRef


@pytest.fixture
def store(tmp_path):
    value = ProfileStore(tmp_path / "profiles.sqlite3")
    yield value
    value.close()


def enroll(store, scope="home", label="甲", vector=None, consent=True):
    return store.enroll(scope, label, np.asarray(vector if vector is not None else [1., 0., 0.]),
                        "model-A", Consent(registration=True, personal_context=consent), "只使用甲的偏好")


def event(profile, **changes):
    defaults = dict(session_id="session", application_id=profile.application_id, turn_id="turn",
                    start_s=0, end_s=3, speaker_id=profile.speaker_id, identity_state="confirmed",
                    addressed_to_agent="yes", turn_state="complete", transcript="助手，解释一下。",
                    context_ref=ContextRef(application_id=profile.application_id,
                                           speaker_id=profile.speaker_id, profile_version=profile.version))
    defaults.update(changes)
    return SpeechEvent(**defaults)


def test_scope_and_model_are_isolated(store):
    p = enroll(store)
    assert store.search("other-app", np.array([1, 0, 0]), "model-A")[0] is None
    assert store.search("home", np.array([1, 0, 0]), "model-B")[0] is None
    assert store.search("home", np.array([1, 0, 0]), "model-A")[0].speaker_id == p.speaker_id


@pytest.mark.parametrize("changes", [
    {"identity_state": "candidate"}, {"identity_state": "unknown"}, {"turn_state": "open"},
    {"turn_state": "retracted"}, {"addressed_to_agent": "no"}, {"addressed_to_agent": "uncertain"},
    {"overlap": True}, {"application_id": "another-app"}, {"speaker_id": None}, {"context_ref": None},
])
def test_uncertain_or_mismatched_event_cannot_read_context(store, changes):
    p = enroll(store)
    assert ContextGate(store).context(event(p, **changes)) == ""


def test_delete_and_reregister_invalidate_old_reference(store):
    p = enroll(store)
    e = event(p)
    assert ContextGate(store).context(e) == p.preferences
    updated = store.enroll("home", "甲", np.array([1, 0, 0]), "model-A",
                           Consent(registration=True, personal_context=True), "新偏好", p.speaker_id)
    assert updated.version == 2
    assert ContextGate(store).context(e) == ""
    store.delete("home", p.speaker_id)
    assert ContextGate(store).context(event(updated)) == ""


def test_registration_and_personal_context_have_separate_consent(store):
    with pytest.raises(ValueError, match="明确同意"):
        store.enroll("home", "甲", np.array([1, 0, 0]), "model-A", Consent())
    p = enroll(store, consent=False)
    assert ContextGate(store).context(event(p)) == ""


def test_invalid_vectors_are_rejected(store):
    for vector in [[], [0, 0], [float("nan"), 1], [float("inf"), 1]]:
        with pytest.raises(ValueError):
            enroll(store, vector=vector)


def test_reply_backend_switch_uses_same_context_contract(store):
    p = enroll(store)
    class Model:
        def __init__(self, name): self.name = name
        def reply(self, transcript, personal_context): return self.name + ":" + personal_context
    e = event(p)
    replies = [AgentConsumer(store, Model(name)).consume(e) for name in ["backend-1", "backend-2"]]
    assert all(r["personal_context_used"] for r in replies)
    assert replies[0]["text"].endswith(p.preferences)
    assert replies[1]["text"].endswith(p.preferences)
    # This is an interface test with stub models, not evidence of two real model backends.


def test_sdk_correction_blocks_delayed_old_event(tmp_path):
    sdk = VoiceSDK(profile_db=tmp_path / "profile.db")
    a = enroll(sdk.profiles)
    b = enroll(sdk.profiles, label="乙", vector=[0, 1, 0])
    original = event(a)
    sdk.emit(original)
    assert sdk.resolve_context(original) == a.preferences
    correction = sdk.correct(original.session_id, original.turn_id, b.speaker_id)
    assert sdk.resolve_context(original) == ""
    assert correction.speaker_id == b.speaker_id
    assert sdk.resolve_context(correction) == b.preferences
    sdk.delete_speaker("home", b.speaker_id)
    assert sdk.resolve_context(correction) == ""
    sdk.close()


def test_old_revision_cannot_trigger_second_reply(store):
    p = enroll(store)
    class Model:
        name = "stub"
        def reply(self, transcript, context): return "test"
    consumer = AgentConsumer(store, Model())
    current = event(p, revision=2)
    assert consumer.consume(current)
    assert consumer.consume(event(p, revision=1)) is None
    assert consumer.consume(current) is None

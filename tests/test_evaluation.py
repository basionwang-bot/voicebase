import pytest

from voicebase.evaluation import EvaluationRow, evaluate


def row(**updates):
    defaults = dict(sample_id="sample-1", participant_id="person-1", session_date="2026-10-07",
                    registration_date="2026-10-06", split="blind", source="real", consent=True,
                    registered=True, voiced_seconds=3, expected_speaker_id="a", predicted_speaker_id="a",
                    identity_state="confirmed", address_truth="yes", address_prediction="yes", scenario="轮流讲话",
                    audio_sha256="unique-audio-hash", model_revisions={"speaker": "version"})
    defaults.update(updates)
    return EvaluationRow(**defaults)


def test_synthetic_and_fixture_rows_never_pass_human_acceptance():
    samples = [row(sample_id=str(i), audio_sha256=str(i), source="synthetic") for i in range(600)]
    report = evaluate(samples)
    assert report["status"] == "not_accepted"
    assert report["real_blind_samples"] == 0
    assert report["metrics"]["identity_precision"] is None


def test_unknown_for_everyone_does_not_game_precision():
    report = evaluate([row(predicted_speaker_id=None, identity_state="unknown")])
    assert report["metrics"]["identity_precision"] is None
    assert report["metrics"]["identity_coverage"] == 0
    assert not report["checks"]["identity_coverage"]


def test_missing_latency_is_unmeasured_not_zero():
    report = evaluate([row()])
    assert report["metrics"]["identity_latency_p95_ms"] is None
    assert not report["checks"]["identity_latency_p95_ms"]


@pytest.mark.parametrize("updates", [{"consent": False}, {"session_date": "2026-10-06"}, {"registration_date": None}])
def test_invalid_real_source_and_dates_rejected(updates):
    with pytest.raises(ValueError):
        evaluate([row(**updates)])


def test_leakage_between_splits_is_rejected():
    with pytest.raises(ValueError, match="多个数据分组"):
        evaluate([row(), row(sample_id="dev", split="development")])

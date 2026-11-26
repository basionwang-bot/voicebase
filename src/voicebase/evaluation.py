"""Acceptance reporting never treats fixture/synthetic rows as real participant evidence."""
from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


class EvaluationRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sample_id: str
    participant_id: str
    session_date: str
    registration_date: str | None = None
    split: Literal["enrollment", "development", "blind"]
    source: Literal["real", "synthetic", "fixture"]
    consent: bool
    registered: bool
    voiced_seconds: float
    expected_speaker_id: str | None
    predicted_speaker_id: str | None
    identity_state: Literal["confirmed", "candidate", "unknown"]
    address_truth: Literal["yes", "no", "uncertain"]
    address_prediction: Literal["yes", "no", "uncertain"]
    scenario: str
    audio_sha256: str
    model_revisions: dict[str, str]
    identity_ready_to_result_ms: float | None = None
    speech_end_to_decision_ms: float | None = None
    timing_mode: Literal["live", "file", "fixture"] = "file"
    overlap: bool = False


def ratio(n: int, d: int):
    return n / d if d else None


def percentile(values):
    return float(np.percentile(values, 95)) if values else None


def evaluate(rows: list[EvaluationRow]) -> dict:
    identifiers = [r.sample_id for r in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("sample_id 重复")
    groups = {}
    for row in rows:
        date.fromisoformat(row.session_date)
        if row.registration_date:
            date.fromisoformat(row.registration_date)
        key = row.audio_sha256
        prior = groups.get(key)
        if prior and prior != row.split:
            raise ValueError("同一录音出现在多个数据分组中")
        if prior:
            raise ValueError("同一录音重复计入评测")
        groups[key] = row.split
        if row.source == "real" and not row.consent:
            raise ValueError("真实录音缺少明确评测留存同意")
        if row.split == "blind" and row.registered and (not row.registration_date or row.registration_date >= row.session_date):
            raise ValueError("盲测必须在登记日期之后独立录制")
        if row.voiced_seconds < 0 or not row.audio_sha256 or not row.model_revisions:
            raise ValueError("评测记录缺少有效时间、录音摘要或模型版本")
        if row.registered != (row.expected_speaker_id is not None):
            raise ValueError("登记状态与真实说话人标识不一致")
        if any(v is not None and (not np.isfinite(v) or v < 0) for v in
               [row.identity_ready_to_result_ms, row.speech_end_to_decision_ms]):
            raise ValueError("耗时必须为有限非负值")
    real = [r for r in rows if r.source == "real" and r.split == "blind"]
    eligible = [r for r in real if r.registered and r.voiced_seconds >= 1.5 and not r.overlap]
    accepted = [r for r in eligible if r.identity_state == "confirmed"]
    correct = [r for r in accepted if r.predicted_speaker_id == r.expected_speaker_id]
    unknown = [r for r in real if not r.registered]
    addressed = [r for r in real if r.address_truth == "yes"]
    side = [r for r in real if r.address_truth == "no"]
    ambiguous = [r for r in real if r.address_truth == "uncertain"]
    live = [r for r in real if r.timing_mode == "live"]
    metrics = {
        "identity_precision": ratio(len(correct), len(accepted)),
        "identity_coverage": ratio(len(accepted), len(eligible)),
        "unknown_false_accept_rate": ratio(sum(r.identity_state == "confirmed" for r in unknown), len(unknown)),
        "address_recall": ratio(sum(r.address_prediction == "yes" for r in addressed), len(addressed)),
        "side_talk_false_response_rate": ratio(sum(r.address_prediction == "yes" for r in side), len(side)),
        "ambiguous_uncertain_rate": ratio(sum(r.address_prediction == "uncertain" for r in ambiguous), len(ambiguous)),
        "identity_latency_p95_ms": percentile([r.identity_ready_to_result_ms for r in live
                                              if r.identity_ready_to_result_ms is not None and r.identity_state == "confirmed"]),
        "dialogue_latency_p95_ms": percentile([r.speech_end_to_decision_ms for r in live
                                              if r.speech_end_to_decision_ms is not None]),
    }
    registered_people = {r.participant_id for r in real if r.registered}
    unknown_people = {r.participant_id for r in real if not r.registered}
    required_scenarios = {"轮流讲话", "突然换人", "插话", "多人重叠", "短句", "远距离", "背景电视", "对象切换"}
    scenarios = {r.scenario for r in real}
    checks = {"real_samples_500": len(real) >= 500, "registered_participants_4": len(registered_people) >= 4,
              "unknown_participants_6": len(unknown_people) >= 6, "scenarios_complete": required_scenarios <= scenarios}
    targets = {"identity_precision": (0.95, "min"), "identity_coverage": (0.85, "min"),
               "address_recall": (0.85, "min"), "side_talk_false_response_rate": (0.05, "max"),
               "identity_latency_p95_ms": (500, "max"), "dialogue_latency_p95_ms": (1000, "max")}
    for name, (target, direction) in targets.items():
        value = metrics[name]
        checks[name] = value is not None and (value >= target if direction == "min" else value <= target)
    return {"status": "passed" if all(checks.values()) else "not_accepted", "real_blind_samples": len(real),
            "excluded_sources": dict(Counter(r.source for r in rows if r not in real)),
            "metrics": metrics, "checks": checks, "missing_scenarios": sorted(required_scenarios - scenarios),
            "note": "自动检查只验证已提供的数据；同意与采集来源仍须保留可审核的记录。"}


def load_rows(path: Path):
    return [EvaluationRow.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def write_report(report: dict, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ["# 真实声音验收报告", "", f"状态：{report['status']}",
             f"真实盲测发言：{report['real_blind_samples']}", "", "| 指标 | 实测值 |", "|---|---|"]
    for name, value in report["metrics"].items():
        lines.append(f"| {name} | {'未提供' if value is None else round(value, 4)} |")
    lines += ["", "## 验收检查", ""] + [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in report["checks"].items()]
    lines += ["", report["note"]]
    output.with_suffix(".md").write_text("\n".join(lines))

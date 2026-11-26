from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from pathlib import Path

import numpy as np

from .types import Consent, ContextRef, Profile


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not vector.size or not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("无效的声音向量")
    return vector / norm


class ProfileStore:
    """Application-scoped profiles. No implicit updates from live conversation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        os.chmod(self.path, 0o600)
        self._db.execute("PRAGMA secure_delete=ON")
        self._db.execute("""CREATE TABLE IF NOT EXISTS profiles (
            application_id TEXT NOT NULL, speaker_id TEXT NOT NULL, label TEXT NOT NULL,
            version INTEGER NOT NULL, embedding_model TEXT NOT NULL, embedding TEXT NOT NULL,
            preferences TEXT NOT NULL, consent TEXT NOT NULL,
            PRIMARY KEY(application_id, speaker_id))""")
        self._db.commit()

    @staticmethod
    def _profile(row) -> Profile:
        return Profile(application_id=row[0], speaker_id=row[1], label=row[2], version=row[3],
                       embedding_model=row[4], preferences=row[6], consent=Consent.model_validate_json(row[7]))

    def enroll(self, application_id: str, label: str, embedding: np.ndarray, model: str,
               consent: Consent, preferences: str = "", speaker_id: str | None = None) -> Profile:
        if not consent.registration:
            raise ValueError("声音登记需要本人明确同意")
        if not label.strip() or len(label) > 80 or len(preferences) > 2000:
            raise ValueError("名称或偏好长度不合法")
        vector = normalize(embedding)
        speaker_id = speaker_id or uuid.uuid4().hex
        with self._lock:
            prior = self.get(application_id, speaker_id)
            version = prior.version + 1 if prior else 1
            self._db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?,?,?,?,?,?,?)", (
                application_id, speaker_id, label.strip(), version, model,
                json.dumps(vector.tolist()), preferences, consent.model_dump_json()))
            self._db.commit()
            return self.get(application_id, speaker_id)

    def get(self, application_id: str, speaker_id: str) -> Profile | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM profiles WHERE application_id=? AND speaker_id=?",
                                   (application_id, speaker_id)).fetchone()
        return self._profile(row) if row else None

    def list(self, application_id: str) -> list[Profile]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM profiles WHERE application_id=? ORDER BY label",
                                    (application_id,)).fetchall()
        return [self._profile(row) for row in rows]

    def search(self, application_id: str, embedding: np.ndarray, model: str):
        vector = normalize(embedding)
        with self._lock:
            rows = self._db.execute("SELECT * FROM profiles WHERE application_id=? AND embedding_model=?",
                                   (application_id, model)).fetchall()
        scores = []
        for row in rows:
            ref = np.asarray(json.loads(row[5]), dtype=np.float32)
            if ref.shape == vector.shape:
                scores.append((float(np.dot(vector, normalize(ref))), self._profile(row)))
        scores.sort(key=lambda x: x[0], reverse=True)
        if not scores:
            return None, None, None
        score, profile = scores[0]
        # With one enrolled person there is no nearest rival, but an absolute threshold still applies.
        margin = score - scores[1][0] if len(scores) > 1 else score
        return profile, score, margin

    def delete(self, application_id: str, speaker_id: str) -> bool:
        with self._lock:
            result = self._db.execute("DELETE FROM profiles WHERE application_id=? AND speaker_id=?",
                                      (application_id, speaker_id))
            self._db.commit()
            return result.rowcount > 0

    def resolve(self, ref: ContextRef) -> Profile | None:
        profile = self.get(ref.application_id, ref.speaker_id)
        if profile and profile.version == ref.profile_version and profile.consent.personal_context:
            return profile
        return None

    def close(self):
        with self._lock:
            self._db.close()

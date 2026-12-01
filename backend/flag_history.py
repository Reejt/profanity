"""Persist dashboard evidence and human-reviewed examples in the local Flask instance."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping

from .config import CATEGORY_SCORES
from .demo_audio import DEMO_AUDIO_SOURCES


REVIEW_LABELS = ("no_harm", *CATEGORY_SCORES)


class FlagHistory:
    def __init__(self, path: Path):
        self.path = path

    def record(self, analysis: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        analysis_id = analysis["analysis_id"]
        modality = analysis["input"]["kind"]
        if modality == "text":
            input_source = "Text submission"
        elif metadata.get("input_source") in DEMO_AUDIO_SOURCES:
            input_source = DEMO_AUDIO_SOURCES[metadata["input_source"]][1]
        elif metadata.get("input_source") == "microphone":
            input_source = "Microphone"
        else:
            input_source = "WAV upload"
        detected_at = datetime.now(timezone.utc).isoformat()
        attribution = {
            "platform": _label(metadata, "source", 64) or input_source,
            "context": _label(metadata, "context", 96),
            "person": _label(metadata, "person", 96),
            "inputSource": input_source,
            "detectedAt": detected_at,
        }
        flags = []
        for index, incident in enumerate(analysis["incidents"], start=1):
            quote = incident["quote"]
            model = next((signal for signal in incident["signals"] if signal["kind"] == "semantic"), None)
            flag = {
                **attribution,
                "id": f"{analysis_id}-{index}",
                "type": modality,
                "category": incident["category"],
                "band": incident["band"],
                "score": incident["score"],
                "quote": quote[:500] + ("…" if len(quote) > 500 else ""),
                "explanation": incident["explanation"],
                "startMs": incident["start_ms"],
                "endMs": incident["end_ms"],
                "modelEvidence": model["details"].get("model_version", "Local semantic model") if model else None,
                "speechRecognizer": analysis["input"].get("asr_provider"),
            }
            if model and all(signal["kind"] in {"semantic", "prosody"} for signal in incident["signals"]):
                # A model-only finding covers the full text or transcript segment.
                flag["reviewText"] = quote
            flags.append(flag)

        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, flags TEXT NOT NULL)")
            connection.execute("INSERT OR IGNORE INTO analyses (id, flags) VALUES (?, ?)", (analysis_id, json.dumps(flags)))

    def list_flags(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path)) as connection:
            if not _has_table(connection, "analyses"):
                return []
            labels = {}
            if _has_table(connection, "feedback"):
                labels = dict(connection.execute("SELECT flag_id, label FROM feedback"))
            rows = connection.execute("SELECT flags FROM analyses ORDER BY rowid DESC")
            flags = [flag for (payload,) in rows for flag in json.loads(payload)]
            for flag in flags:
                if "reviewText" in flag:
                    flag["reviewLabel"] = labels.get(flag["id"])
            return flags

    def save_review(self, flag_id: str, label: str) -> bool:
        if not self.path.exists():
            return False
        with closing(sqlite3.connect(self.path)) as connection, connection:
            if not _has_table(connection, "analyses"):
                return False
            analysis_id = flag_id.rpartition("-")[0]
            row = connection.execute("SELECT flags FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
            if row is None:
                return False
            flag = next((flag for flag in json.loads(row[0]) if flag["id"] == flag_id), None)
            if flag is None or "reviewText" not in flag:
                return False
            example = {
                "text": flag["reviewText"],
                "model_category": flag["category"],
                "model_version": flag["modelEvidence"],
                "input_kind": flag["type"],
                "asr_provider": flag["speechRecognizer"],
                "detected_at": flag["detectedAt"],
            }
            connection.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    flag_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    example TEXT NOT NULL
                )
            """)
            connection.execute("""
                INSERT INTO feedback (flag_id, label, reviewed_at, example) VALUES (?, ?, ?, ?)
                ON CONFLICT (flag_id) DO UPDATE SET label = excluded.label, reviewed_at = excluded.reviewed_at
                WHERE feedback.label != excluded.label
            """, (flag_id, label, datetime.now(timezone.utc).isoformat(), json.dumps(example, ensure_ascii=False)))
            return True

    def list_feedback(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path)) as connection:
            if not _has_table(connection, "feedback"):
                return []
            rows = connection.execute("SELECT flag_id, label, reviewed_at, example FROM feedback ORDER BY rowid")
            return [
                {"flag_id": flag_id, "label": label, "reviewed_at": reviewed_at, **json.loads(example)}
                for flag_id, label, reviewed_at, example in rows
            ]


def _has_table(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,),
    ).fetchone() is not None


def _label(metadata: Mapping[str, Any], key: str, length: int) -> str | None:
    value = metadata.get(key)
    if not isinstance(value, str):
        return None
    return value.strip()[:length] or None

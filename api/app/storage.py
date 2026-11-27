import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from .backends import Translation
from .features import TextFeatures


class QueuedRequest(BaseModel):
    request_id: UUID
    state: Literal["queued"] = "queued"
    received_at: datetime


class RequestResult(BaseModel):
    request_id: UUID
    state: Literal["completed"] = "completed"
    received_at: datetime
    backend_version: str
    inference_ms: float
    result: Translation


class RequestJournal:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY,
                    received_at TEXT NOT NULL,
                    backend_version TEXT NOT NULL,
                    inference_ms REAL NOT NULL,
                    result_json TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS queued_requests (
                    request_id TEXT PRIMARY KEY,
                    received_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS request_features (
                    request_id TEXT PRIMARY KEY,
                    received_at TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    math_symbol_ratio REAL NOT NULL,
                    topic TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS request_features_received
                ON request_features (received_at DESC, request_id DESC)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS drift_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    window_size INTEGER NOT NULL,
                    topic_status INTEGER NOT NULL CHECK (topic_status IN (-1, 0, 1))
                )
            """)

    def mark_queued(self, request_id: UUID, received_at: datetime, features: TextFeatures) -> None:
        key = str(request_id)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            self._insert_features(connection, request_id, received_at, features)
            connection.execute(
                """
                INSERT INTO queued_requests (request_id, received_at)
                SELECT ?, ? WHERE NOT EXISTS (SELECT 1 FROM requests WHERE request_id = ?)
                ON CONFLICT(request_id) DO NOTHING
                """,
                (key, received_at.isoformat(), key),
            )

    def record(self, entry: RequestResult, features: TextFeatures | None = None) -> RequestResult:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            if features is not None:
                self._insert_features(connection, entry.request_id, entry.received_at, features)
            cursor = connection.execute(
                """
                INSERT INTO requests
                    (request_id, received_at, backend_version, inference_ms, result_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(request_id) DO NOTHING
                """,
                (
                    str(entry.request_id),
                    entry.received_at.isoformat(),
                    entry.backend_version,
                    entry.inference_ms,
                    entry.result.model_dump_json(),
                ),
            )
            connection.execute("DELETE FROM queued_requests WHERE request_id = ?", (str(entry.request_id),))
            if cursor.rowcount == 1:
                return entry

            existing = self._get(connection, entry.request_id)
            if existing is None:
                raise RuntimeError("Existing request could not be read after insert conflict")
            return existing

    def get(self, request_id: UUID) -> RequestResult | None:
        with closing(sqlite3.connect(self.path)) as connection:
            return self._get(connection, request_id)

    def recent_features(self, limit: int) -> list[TextFeatures]:
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute(
                """
                SELECT char_count, math_symbol_ratio, topic
                FROM request_features
                ORDER BY received_at DESC, request_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [TextFeatures(*row) for row in rows]

    def load_drift_state(self) -> tuple[int, int]:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                "SELECT window_size, topic_status FROM drift_state WHERE id = 1"
            ).fetchone()
        return row if row is not None else (0, -1)

    def save_drift_state(self, window_size: int, topic_status: int) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO drift_state (id, window_size, topic_status)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    window_size = excluded.window_size,
                    topic_status = excluded.topic_status
                """,
                (window_size, topic_status),
            )

    def status(self, request_id: UUID) -> RequestResult | QueuedRequest | None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("BEGIN")
            completed = self._get(connection, request_id)
            if completed is not None:
                return completed
            row = connection.execute(
                "SELECT received_at FROM queued_requests WHERE request_id = ?", (str(request_id),)
            ).fetchone()
        if row is None:
            return None
        return QueuedRequest(request_id=request_id, received_at=datetime.fromisoformat(row[0]))

    @staticmethod
    def _insert_features(
        connection: sqlite3.Connection,
        request_id: UUID,
        received_at: datetime,
        features: TextFeatures,
    ) -> None:
        connection.execute(
            """
            INSERT INTO request_features (request_id, received_at, char_count, math_symbol_ratio, topic)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(request_id) DO NOTHING
            """,
            (
                str(request_id),
                received_at.isoformat(),
                features.char_count,
                features.math_symbol_ratio,
                features.topic,
            ),
        )

    @staticmethod
    def _get(connection: sqlite3.Connection, request_id: UUID) -> RequestResult | None:
        row = connection.execute(
            """
            SELECT received_at, backend_version, inference_ms, result_json
            FROM requests WHERE request_id = ?
            """,
            (str(request_id),),
        ).fetchone()
        if row is None:
            return None

        received_at, backend_version, inference_ms, result_json = row
        return RequestResult(
            request_id=request_id,
            received_at=datetime.fromisoformat(received_at),
            backend_version=backend_version,
            inference_ms=inference_ms,
            result=Translation.model_validate_json(result_json),
        )

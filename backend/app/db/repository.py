"""History repository supporting MongoDB with automatic local SQLite fallback."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

from app.config import Settings
from app.schemas.detection import (
    DetectionResult,
    FeedbackLabel,
    ForensicSignal,
    HistoryItem,
    InferenceMode,
    StatsResponse,
)

logger = logging.getLogger(__name__)


def _detection_to_doc(result: DetectionResult) -> dict[str, Any]:
    return {
        "id": result.id,
        "media_type": result.media_type,
        "created_at": result.created_at,
        "filename": result.metadata.filename,
        "verdict": result.verdict,
        "verdict_label": result.verdict_label,
        "confidence_score": result.confidence_score,
        "confidence_band": result.confidence_band,
        "probabilities": result.probabilities,
        "explanation": result.explanation,
        "latency_ms": result.latency_ms,
        "width": result.metadata.width,
        "height": result.metadata.height,
        "format": result.metadata.format,
        "file_size_bytes": result.metadata.file_size_bytes,
        "sha256": result.metadata.sha256,
        "has_exif": result.metadata.has_exif,
        "model_arch": result.model_info.architecture,
        "inference_mode": result.model_info.inference_mode,
        "heatmap_method": result.model_info.heatmap_method,
        "thumbnail_base64": result.thumbnail_base64,
        "user_feedback": result.user_feedback,
        "forensic_signals": [s.model_dump() for s in result.forensic_signals],
    }


def _doc_to_history_item(doc: dict[str, Any]) -> HistoryItem:
    raw_signals = doc.get("forensic_signals") or []
    signals = [
        ForensicSignal(**s) if isinstance(s, dict) else s
        for s in raw_signals
    ]
    return HistoryItem(
        id=doc["id"],
        media_type=doc.get("media_type", "image"),
        created_at=doc["created_at"],
        filename=doc["filename"],
        verdict=doc["verdict"],
        verdict_label=doc["verdict_label"],
        confidence_score=float(doc["confidence_score"]),
        confidence_band=doc["confidence_band"],
        probabilities=doc["probabilities"],
        explanation=doc["explanation"],
        latency_ms=float(doc["latency_ms"]),
        width=int(doc["width"]),
        height=int(doc["height"]),
        format=doc["format"],
        file_size_bytes=int(doc["file_size_bytes"]),
        sha256=doc["sha256"],
        has_exif=bool(doc["has_exif"]),
        model_arch=doc["model_arch"],
        inference_mode=doc["inference_mode"],
        heatmap_method=doc["heatmap_method"],
        thumbnail_base64=doc["thumbnail_base64"],
        user_feedback=doc.get("user_feedback"),
        forensic_signals=signals,
    )


class HistoryRepository:
    """Stores detection records in MongoDB when configured, else local SQLite."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.backend: str = "sqlite"
        self._mongo_client: Any = None
        self._collection: Any = None
        self._sqlite_conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._init_storage()

    def _init_storage(self) -> None:
        if self.cfg.mongo_uri:
            try:
                from pymongo import MongoClient

                client: Any = MongoClient(self.cfg.mongo_uri, serverSelectionTimeoutMS=2500)
                client.admin.command("ping")
                db = client[self.cfg.mongo_db_name]
                col = db["detections"]
                col.create_index("id", unique=True)
                col.create_index([("created_at", -1)])
                self._mongo_client = client
                self._collection = col
                self.backend = "mongodb"
                logger.info("Connected to MongoDB database '%s'.", self.cfg.mongo_db_name)
                return
            except Exception as exc:
                logger.warning(
                    "MongoDB connection failed (%s). Falling back to local SQLite.",
                    exc,
                )

        db_path: Path = self.cfg.sqlite_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id TEXT PRIMARY KEY,
                media_type TEXT NOT NULL DEFAULT 'image',
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                verdict TEXT NOT NULL,
                verdict_label TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                confidence_band TEXT NOT NULL,
                probabilities_json TEXT NOT NULL,
                explanation TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                format TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                has_exif INTEGER NOT NULL,
                model_arch TEXT NOT NULL,
                inference_mode TEXT NOT NULL,
                heatmap_method TEXT NOT NULL,
                thumbnail_base64 TEXT NOT NULL,
                user_feedback TEXT,
                forensic_signals_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_detections_created_at ON detections (created_at DESC)"
        )
        conn.commit()
        self._sqlite_conn = conn
        self.backend = "sqlite"
        logger.info("Using local SQLite storage at %s.", db_path)

    def save(self, result: DetectionResult) -> None:
        doc = _detection_to_doc(result)
        if self.backend == "mongodb" and self._collection is not None:
            self._collection.insert_one(doc)
            return

        assert self._sqlite_conn is not None
        with self._lock:
            self._sqlite_conn.execute(
                """
                INSERT INTO detections (
                    id, media_type, created_at, filename, verdict, verdict_label,
                    confidence_score, confidence_band, probabilities_json, explanation,
                    latency_ms, width, height, format, file_size_bytes, sha256, has_exif,
                    model_arch, inference_mode, heatmap_method, thumbnail_base64,
                    user_feedback, forensic_signals_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["id"],
                    doc["media_type"],
                    doc["created_at"],
                    doc["filename"],
                    doc["verdict"],
                    doc["verdict_label"],
                    doc["confidence_score"],
                    doc["confidence_band"],
                    json.dumps(doc["probabilities"]),
                    doc["explanation"],
                    doc["latency_ms"],
                    doc["width"],
                    doc["height"],
                    doc["format"],
                    doc["file_size_bytes"],
                    doc["sha256"],
                    1 if doc["has_exif"] else 0,
                    doc["model_arch"],
                    doc["inference_mode"],
                    doc["heatmap_method"],
                    doc["thumbnail_base64"],
                    doc["user_feedback"],
                    json.dumps(doc["forensic_signals"]),
                ),
            )
            self._sqlite_conn.commit()

    def _row_to_doc(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "media_type": row["media_type"],
            "created_at": row["created_at"],
            "filename": row["filename"],
            "verdict": row["verdict"],
            "verdict_label": row["verdict_label"],
            "confidence_score": row["confidence_score"],
            "confidence_band": row["confidence_band"],
            "probabilities": json.loads(row["probabilities_json"]),
            "explanation": row["explanation"],
            "latency_ms": row["latency_ms"],
            "width": row["width"],
            "height": row["height"],
            "format": row["format"],
            "file_size_bytes": row["file_size_bytes"],
            "sha256": row["sha256"],
            "has_exif": bool(row["has_exif"]),
            "model_arch": row["model_arch"],
            "inference_mode": row["inference_mode"],
            "heatmap_method": row["heatmap_method"],
            "thumbnail_base64": row["thumbnail_base64"],
            "user_feedback": row["user_feedback"],
            "forensic_signals": json.loads(row["forensic_signals_json"] or "[]"),
        }

    def list_items(
        self,
        page: int = 1,
        page_size: int = 12,
        verdict: str | None = None,
        search: str | None = None,
    ) -> tuple[list[HistoryItem], int]:
        skip = max(0, (page - 1) * page_size)
        if self.backend == "mongodb" and self._collection is not None:
            query: dict[str, Any] = {}
            if verdict and verdict != "all":
                query["verdict"] = verdict
            if search and search.strip():
                query["filename"] = {"$regex": search.strip(), "$options": "i"}
            total = int(self._collection.count_documents(query))
            cursor = (
                self._collection.find(query, {"_id": 0})
                .sort("created_at", -1)
                .skip(skip)
                .limit(page_size)
            )
            return [_doc_to_history_item(doc) for doc in cursor], total

        assert self._sqlite_conn is not None
        where_clauses: list[str] = []
        params: list[Any] = []
        if verdict and verdict != "all":
            where_clauses.append("verdict = ?")
            params.append(verdict)
        if search and search.strip():
            where_clauses.append("LOWER(filename) LIKE ?")
            params.append(f"%{search.strip().lower()}%")
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._lock:
            total = int(
                self._sqlite_conn.execute(
                    f"SELECT COUNT(*) FROM detections {where_sql}", params
                ).fetchone()[0]
            )
            rows = self._sqlite_conn.execute(
                f"SELECT * FROM detections {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, page_size, skip],
            ).fetchall()
        return [_doc_to_history_item(self._row_to_doc(r)) for r in rows], total

    def get_by_id(self, record_id: str) -> HistoryItem | None:
        if self.backend == "mongodb" and self._collection is not None:
            doc = self._collection.find_one({"id": record_id}, {"_id": 0})
            return _doc_to_history_item(doc) if doc else None

        assert self._sqlite_conn is not None
        with self._lock:
            row = self._sqlite_conn.execute(
                "SELECT * FROM detections WHERE id = ?", (record_id,)
            ).fetchone()
        return _doc_to_history_item(self._row_to_doc(row)) if row else None

    def update_feedback(self, record_id: str, feedback: FeedbackLabel) -> HistoryItem | None:
        if self.backend == "mongodb" and self._collection is not None:
            res = self._collection.update_one(
                {"id": record_id}, {"$set": {"user_feedback": feedback}}
            )
            if res.matched_count == 0:
                return None
            return self.get_by_id(record_id)

        assert self._sqlite_conn is not None
        with self._lock:
            cur = self._sqlite_conn.execute(
                "UPDATE detections SET user_feedback = ? WHERE id = ?",
                (feedback, record_id),
            )
            self._sqlite_conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_by_id(record_id)

    def delete_one(self, record_id: str) -> bool:
        if self.backend == "mongodb" and self._collection is not None:
            res = self._collection.delete_one({"id": record_id})
            return bool(res.deleted_count > 0)

        assert self._sqlite_conn is not None
        with self._lock:
            cur = self._sqlite_conn.execute("DELETE FROM detections WHERE id = ?", (record_id,))
            self._sqlite_conn.commit()
            return cur.rowcount > 0

    def clear_all(self) -> int:
        if self.backend == "mongodb" and self._collection is not None:
            res = self._collection.delete_many({})
            return int(res.deleted_count)

        assert self._sqlite_conn is not None
        with self._lock:
            cur = self._sqlite_conn.execute("DELETE FROM detections")
            self._sqlite_conn.commit()
            return int(cur.rowcount)

    def get_stats(self, model_mode: InferenceMode) -> StatsResponse:
        if self.backend == "mongodb" and self._collection is not None:
            docs = list(
                self._collection.find(
                    {},
                    {"_id": 0, "verdict": 1, "confidence_score": 1, "latency_ms": 1, "user_feedback": 1},
                )
            )
        else:
            assert self._sqlite_conn is not None
            with self._lock:
                rows = self._sqlite_conn.execute(
                    "SELECT verdict, confidence_score, latency_ms, user_feedback FROM detections"
                ).fetchall()
            docs = [dict(r) for r in rows]

        total = len(docs)
        likely_ai = sum(1 for d in docs if d["verdict"] == "likely_ai_generated")
        likely_real = sum(1 for d in docs if d["verdict"] == "likely_real")
        inconclusive = sum(1 for d in docs if d["verdict"] == "inconclusive")
        avg_conf = round(sum(float(d["confidence_score"]) for d in docs) / total, 4) if total else 0.0
        avg_lat = round(sum(float(d["latency_ms"]) for d in docs) / total, 1) if total else 0.0

        feedback_counts = {"correct": 0, "incorrect": 0, "uncertain": 0}
        for d in docs:
            fb = d.get("user_feedback")
            if fb in feedback_counts:
                feedback_counts[fb] += 1

        return StatsResponse(
            total_scans=total,
            likely_ai_count=likely_ai,
            likely_real_count=likely_real,
            inconclusive_count=inconclusive,
            average_confidence=avg_conf,
            average_latency_ms=avg_lat,
            feedback_counts=feedback_counts,
            storage_backend=self.backend,
            model_mode=model_mode,
        )

    def close(self) -> None:
        if self._mongo_client is not None:
            self._mongo_client.close()
            self._mongo_client = None
        if self._sqlite_conn is not None:
            self._sqlite_conn.close()
            self._sqlite_conn = None

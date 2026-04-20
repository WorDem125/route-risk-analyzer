from __future__ import annotations

import json
import math
from typing import Any

from sqlalchemy import text

from src.common.db import DBConfig, get_connection, set_search_path


_INITIALIZED_SCHEMAS: set[str] = set()


def ensure_inference_store() -> None:
    cfg = DBConfig.from_env(require=True)
    if cfg.schema in _INITIALIZED_SCHEMAS:
        return
    ddl = f"""
    CREATE TABLE IF NOT EXISTS "{cfg.schema}"."inference_runs" (
        run_id               BIGSERIAL PRIMARY KEY,
        file_name            TEXT NOT NULL,
        file_size_bytes      BIGINT,
        segment_size         INT NOT NULL CHECK (segment_size >= 2),
        routes_found         INT NOT NULL CHECK (routes_found >= 0),
        segments_analyzed    INT NOT NULL CHECK (segments_analyzed >= 0),
        worst_risk           TEXT NOT NULL CHECK (worst_risk IN ('none', 'flood', 'fire')),
        worst_evac           TEXT NOT NULL CHECK (worst_evac IN ('easy', 'medium', 'hard')),
        max_risk_score       DOUBLE PRECISION CHECK (max_risk_score IS NULL OR (max_risk_score >= 0 AND max_risk_score <= 1)),
        avg_risk_score       DOUBLE PRECISION CHECK (avg_risk_score IS NULL OR (avg_risk_score >= 0 AND avg_risk_score <= 1)),
        max_anomaly_score    DOUBLE PRECISION CHECK (max_anomaly_score IS NULL OR (max_anomaly_score >= 0 AND max_anomaly_score <= 1)),
        avg_anomaly_score    DOUBLE PRECISION CHECK (avg_anomaly_score IS NULL OR (avg_anomaly_score >= 0 AND avg_anomaly_score <= 1)),
        high_risk_segments   INT NOT NULL DEFAULT 0 CHECK (high_risk_segments >= 0),
        elevated_anomaly_segments INT NOT NULL DEFAULT 0 CHECK (elevated_anomaly_segments >= 0),
        critical_anomaly_segments INT NOT NULL DEFAULT 0 CHECK (critical_anomaly_segments >= 0),
        risk_distribution    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        evac_distribution    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        anomaly_distribution JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        cluster_distribution JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        summary              JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        model_meta           JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    ALTER TABLE "{cfg.schema}"."inference_runs"
        ADD COLUMN IF NOT EXISTS max_anomaly_score DOUBLE PRECISION CHECK (max_anomaly_score IS NULL OR (max_anomaly_score >= 0 AND max_anomaly_score <= 1)),
        ADD COLUMN IF NOT EXISTS avg_anomaly_score DOUBLE PRECISION CHECK (avg_anomaly_score IS NULL OR (avg_anomaly_score >= 0 AND avg_anomaly_score <= 1)),
        ADD COLUMN IF NOT EXISTS elevated_anomaly_segments INT NOT NULL DEFAULT 0 CHECK (elevated_anomaly_segments >= 0),
        ADD COLUMN IF NOT EXISTS critical_anomaly_segments INT NOT NULL DEFAULT 0 CHECK (critical_anomaly_segments >= 0),
        ADD COLUMN IF NOT EXISTS anomaly_distribution JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        ADD COLUMN IF NOT EXISTS cluster_distribution JSONB NOT NULL DEFAULT '{{}}'::jsonb;

    CREATE INDEX IF NOT EXISTS ix_inference_runs_created_at
        ON "{cfg.schema}"."inference_runs"(created_at DESC);

    CREATE INDEX IF NOT EXISTS ix_inference_runs_worst_risk
        ON "{cfg.schema}"."inference_runs"(worst_risk);

    CREATE INDEX IF NOT EXISTS ix_inference_runs_risk_date
        ON "{cfg.schema}"."inference_runs"(worst_risk, created_at DESC);

    CREATE TABLE IF NOT EXISTS "{cfg.schema}"."inference_segments" (
        run_segment_id       BIGSERIAL PRIMARY KEY,
        run_id               BIGINT NOT NULL REFERENCES "{cfg.schema}"."inference_runs"(run_id) ON DELETE CASCADE,
        route_index          INT NOT NULL,
        route_name           TEXT,
        segment_index        INT NOT NULL,
        start_seq            INT,
        end_seq              INT,
        lat_center           DOUBLE PRECISION,
        lon_center           DOUBLE PRECISION,
        risk_label           TEXT NOT NULL CHECK (risk_label IN ('none', 'flood', 'fire')),
        evac_label           TEXT NOT NULL CHECK (evac_label IN ('easy', 'medium', 'hard')),
        risk_score           DOUBLE PRECISION CHECK (risk_score IS NULL OR (risk_score >= 0 AND risk_score <= 1)),
        risk_confidence      DOUBLE PRECISION CHECK (risk_confidence IS NULL OR (risk_confidence >= 0 AND risk_confidence <= 1)),
        evac_confidence      DOUBLE PRECISION CHECK (evac_confidence IS NULL OR (evac_confidence >= 0 AND evac_confidence <= 1)),
        severity             TEXT NOT NULL DEFAULT 'low',
        features             JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        pred                 JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        UNIQUE (run_id, route_index, segment_index)
    );

    CREATE INDEX IF NOT EXISTS ix_inference_segments_run_id
        ON "{cfg.schema}"."inference_segments"(run_id);

    CREATE INDEX IF NOT EXISTS ix_inference_segments_risk_label
        ON "{cfg.schema}"."inference_segments"(risk_label);

    CREATE INDEX IF NOT EXISTS ix_inference_segments_risk_score
        ON "{cfg.schema}"."inference_segments"(risk_score DESC);

    DROP VIEW IF EXISTS "{cfg.schema}"."v_inference_segments_hotspots";
    DROP VIEW IF EXISTS "{cfg.schema}"."v_inference_runs_overview";

    CREATE VIEW "{cfg.schema}"."v_inference_runs_overview" AS
    SELECT
        r.run_id,
        r.created_at,
        r.file_name,
        r.segment_size,
        r.routes_found,
        r.segments_analyzed,
        r.worst_risk,
        r.worst_evac,
        r.max_risk_score,
        r.avg_risk_score,
        r.max_anomaly_score,
        r.avg_anomaly_score,
        r.high_risk_segments,
        r.elevated_anomaly_segments,
        r.critical_anomaly_segments
    FROM "{cfg.schema}"."inference_runs" r
    ORDER BY r.created_at DESC, r.run_id DESC;

    CREATE VIEW "{cfg.schema}"."v_inference_segments_hotspots" AS
    SELECT
        s.run_id,
        r.created_at,
        r.file_name,
        s.route_index,
        s.route_name,
        s.segment_index,
        s.risk_label,
        s.evac_label,
        s.risk_score,
        s.risk_confidence,
        s.evac_confidence,
        s.severity,
        s.lat_center,
        s.lon_center
    FROM "{cfg.schema}"."inference_segments" s
    JOIN "{cfg.schema}"."inference_runs" r
      ON r.run_id = s.run_id
    WHERE s.risk_label <> 'none'
       OR COALESCE(s.risk_score, 0) >= 0.35
    ORDER BY s.risk_score DESC NULLS LAST, r.created_at DESC, s.run_id DESC;
    """

    with get_connection() as conn:
        set_search_path(conn)
        conn.execute(text(ddl))
        conn.commit()
    _INITIALIZED_SCHEMAS.add(cfg.schema)


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value


def _to_json(value: Any) -> str:
    return json.dumps(_sanitize(value), ensure_ascii=False, allow_nan=False)


def save_inference_run(
    *,
    file_name: str,
    file_size_bytes: int,
    segment_size: int,
    prediction: dict[str, Any],
    model_meta: dict[str, Any],
) -> int:
    cfg = DBConfig.from_env(require=True)
    summary = prediction["summary"]

    insert_run = text(
        f"""
        INSERT INTO "{cfg.schema}"."inference_runs" (
            file_name,
            file_size_bytes,
            segment_size,
            routes_found,
            segments_analyzed,
            worst_risk,
            worst_evac,
            max_risk_score,
            avg_risk_score,
            max_anomaly_score,
            avg_anomaly_score,
            high_risk_segments,
            elevated_anomaly_segments,
            critical_anomaly_segments,
            risk_distribution,
            evac_distribution,
            anomaly_distribution,
            cluster_distribution,
            summary,
            model_meta
        )
        VALUES (
            :file_name,
            :file_size_bytes,
            :segment_size,
            :routes_found,
            :segments_analyzed,
            :worst_risk,
            :worst_evac,
            :max_risk_score,
            :avg_risk_score,
            :max_anomaly_score,
            :avg_anomaly_score,
            :high_risk_segments,
            :elevated_anomaly_segments,
            :critical_anomaly_segments,
            CAST(:risk_distribution AS jsonb),
            CAST(:evac_distribution AS jsonb),
            CAST(:anomaly_distribution AS jsonb),
            CAST(:cluster_distribution AS jsonb),
            CAST(:summary AS jsonb),
            CAST(:model_meta AS jsonb)
        )
        RETURNING run_id;
        """
    )

    insert_segment = text(
        f"""
        INSERT INTO "{cfg.schema}"."inference_segments" (
            run_id,
            route_index,
            route_name,
            segment_index,
            start_seq,
            end_seq,
            lat_center,
            lon_center,
            risk_label,
            evac_label,
            risk_score,
            risk_confidence,
            evac_confidence,
            severity,
            features,
            pred
        )
        VALUES (
            :run_id,
            :route_index,
            :route_name,
            :segment_index,
            :start_seq,
            :end_seq,
            :lat_center,
            :lon_center,
            :risk_label,
            :evac_label,
            :risk_score,
            :risk_confidence,
            :evac_confidence,
            :severity,
            CAST(:features AS jsonb),
            CAST(:pred AS jsonb)
        );
        """
    )

    with get_connection() as conn:
        set_search_path(conn)
        run_id = int(
            conn.execute(
                insert_run,
                {
                    "file_name": file_name,
                    "file_size_bytes": file_size_bytes,
                    "segment_size": segment_size,
                    "routes_found": int(prediction["routes_found"]),
                    "segments_analyzed": int(prediction["segments_analyzed"]),
                    "worst_risk": str(summary["worst_risk"]),
                    "worst_evac": str(summary["worst_evac"]),
                    "max_risk_score": summary.get("max_risk_score"),
                    "avg_risk_score": summary.get("avg_risk_score"),
                    "max_anomaly_score": summary.get("max_anomaly_score"),
                    "avg_anomaly_score": summary.get("avg_anomaly_score"),
                    "high_risk_segments": int(summary.get("high_risk_segments", 0)),
                    "elevated_anomaly_segments": int(summary.get("elevated_anomaly_segments", 0)),
                    "critical_anomaly_segments": int(summary.get("critical_anomaly_segments", 0)),
                    "risk_distribution": _to_json(summary.get("risk_distribution", {})),
                    "evac_distribution": _to_json(summary.get("evac_distribution", {})),
                    "anomaly_distribution": _to_json(summary.get("anomaly_distribution", {})),
                    "cluster_distribution": _to_json(summary.get("local_cluster_distribution", {})),
                    "summary": _to_json(summary),
                    "model_meta": _to_json(model_meta),
                },
            ).scalar_one()
        )

        for segment in prediction.get("segments", []):
            pred = segment.get("pred", {})
            conn.execute(
                insert_segment,
                {
                    "run_id": run_id,
                    "route_index": int(segment["route_index"]),
                    "route_name": segment.get("route_name"),
                    "segment_index": int(segment["segment_index"]),
                    "start_seq": int(segment["start_seq"]),
                    "end_seq": int(segment["end_seq"]),
                    "lat_center": segment.get("lat_center"),
                    "lon_center": segment.get("lon_center"),
                    "risk_label": str(pred.get("risk_label", "none")),
                    "evac_label": str(pred.get("evac_label", "easy")),
                    "risk_score": pred.get("risk_score"),
                    "risk_confidence": pred.get("risk_confidence"),
                    "evac_confidence": pred.get("evac_confidence"),
                    "severity": str(pred.get("severity", "low")),
                    "features": _to_json(segment.get("features", {})),
                    "pred": _to_json(pred),
                },
            )

        conn.commit()
    return run_id


def list_recent_runs(limit: int = 20) -> list[dict[str, Any]]:
    cfg = DBConfig.from_env(require=True)
    sql = text(
        f"""
        SELECT
            run_id,
            created_at,
            file_name,
            segment_size,
            routes_found,
            segments_analyzed,
            worst_risk,
            worst_evac,
            max_risk_score,
            avg_risk_score,
            max_anomaly_score,
            avg_anomaly_score,
            high_risk_segments,
            elevated_anomaly_segments,
            critical_anomaly_segments
        FROM "{cfg.schema}"."v_inference_runs_overview"
        ORDER BY created_at DESC, run_id DESC
        LIMIT :limit;
        """
    )

    with get_connection() as conn:
        set_search_path(conn)
        rows = conn.execute(sql, {"limit": int(limit)}).mappings().all()

    return [
        {
            "run_id": int(row["run_id"]),
            "created_at": row["created_at"].isoformat() if row["created_at"] is not None else None,
            "file_name": row["file_name"],
            "segment_size": int(row["segment_size"]),
            "routes_found": int(row["routes_found"]),
            "segments_analyzed": int(row["segments_analyzed"]),
            "worst_risk": row["worst_risk"],
            "worst_evac": row["worst_evac"],
            "max_risk_score": float(row["max_risk_score"]) if row["max_risk_score"] is not None else None,
            "avg_risk_score": float(row["avg_risk_score"]) if row["avg_risk_score"] is not None else None,
            "max_anomaly_score": float(row["max_anomaly_score"]) if row["max_anomaly_score"] is not None else None,
            "avg_anomaly_score": float(row["avg_anomaly_score"]) if row["avg_anomaly_score"] is not None else None,
            "high_risk_segments": int(row["high_risk_segments"]),
            "elevated_anomaly_segments": int(row["elevated_anomaly_segments"]),
            "critical_anomaly_segments": int(row["critical_anomaly_segments"]),
        }
        for row in rows
    ]


def get_inference_stats(days: int = 30) -> dict[str, Any]:
    cfg = DBConfig.from_env(require=True)

    sql_totals = text(
        f"""
        SELECT
            COUNT(*)                                        AS total_runs,
            COUNT(DISTINCT file_name)                       AS unique_files,
            COALESCE(SUM(segments_analyzed), 0)             AS total_segments,
            COALESCE(SUM(high_risk_segments), 0)            AS total_high_risk_segments,
            ROUND(AVG(avg_risk_score)::numeric, 4)          AS global_avg_risk_score,
            ROUND(AVG(max_risk_score)::numeric, 4)          AS global_avg_peak_score
        FROM "{cfg.schema}"."inference_runs";
        """
    )

    sql_risk_dist = text(
        f"""
        SELECT
            worst_risk,
            COUNT(*)                                    AS runs,
            ROUND(AVG(max_risk_score)::numeric, 4)      AS avg_peak_score
        FROM "{cfg.schema}"."inference_runs"
        GROUP BY worst_risk
        ORDER BY runs DESC;
        """
    )

    sql_daily = text(
        f"""
        SELECT
            date_trunc('day', created_at)::date         AS day,
            COUNT(*)                                    AS runs,
            ROUND(AVG(avg_risk_score)::numeric, 4)      AS avg_score,
            ROUND(MAX(max_risk_score)::numeric, 4)      AS peak_score
        FROM "{cfg.schema}"."inference_runs"
        WHERE created_at >= NOW() - INTERVAL '{days} days'
        GROUP BY 1
        ORDER BY 1;
        """
    )

    sql_top_files = text(
        f"""
        SELECT
            file_name,
            COUNT(*)                                    AS times_uploaded,
            ROUND(MAX(max_risk_score)::numeric, 4)      AS peak_score,
            MAX(created_at)                             AS last_seen
        FROM "{cfg.schema}"."inference_runs"
        WHERE worst_risk <> 'none'
        GROUP BY file_name
        ORDER BY peak_score DESC NULLS LAST
        LIMIT 10;
        """
    )

    with get_connection() as conn:
        set_search_path(conn)
        totals_row = conn.execute(sql_totals).mappings().one()
        risk_rows = conn.execute(sql_risk_dist).mappings().all()
        daily_rows = conn.execute(sql_daily).mappings().all()
        top_file_rows = conn.execute(sql_top_files).mappings().all()

    def _f(v: Any) -> Any:
        return float(v) if v is not None else None

    totals = {
        "total_runs": int(totals_row["total_runs"]),
        "unique_files": int(totals_row["unique_files"]),
        "total_segments": int(totals_row["total_segments"]),
        "total_high_risk_segments": int(totals_row["total_high_risk_segments"]),
        "global_avg_risk_score": _f(totals_row["global_avg_risk_score"]),
        "global_avg_peak_score": _f(totals_row["global_avg_peak_score"]),
    }

    risk_distribution = [
        {
            "risk_label": row["worst_risk"],
            "runs": int(row["runs"]),
            "avg_peak_score": _f(row["avg_peak_score"]),
        }
        for row in risk_rows
    ]

    daily_trend = [
        {
            "day": str(row["day"]),
            "runs": int(row["runs"]),
            "avg_score": _f(row["avg_score"]),
            "peak_score": _f(row["peak_score"]),
        }
        for row in daily_rows
    ]

    top_files = [
        {
            "file_name": row["file_name"],
            "times_uploaded": int(row["times_uploaded"]),
            "peak_score": _f(row["peak_score"]),
            "last_seen": row["last_seen"].isoformat() if row["last_seen"] is not None else None,
        }
        for row in top_file_rows
    ]

    return {
        "period_days": days,
        "totals": totals,
        "risk_distribution": risk_distribution,
        "daily_trend": daily_trend,
        "top_risky_files": top_files,
    }


def list_hotspots(limit: int = 50) -> list[dict[str, Any]]:
    cfg = DBConfig.from_env(require=True)
    sql = text(
        f"""
        SELECT
            run_id,
            created_at,
            file_name,
            route_index,
            route_name,
            segment_index,
            risk_label,
            evac_label,
            risk_score,
            risk_confidence,
            evac_confidence,
            severity,
            lat_center,
            lon_center
        FROM "{cfg.schema}"."v_inference_segments_hotspots"
        LIMIT :limit;
        """
    )

    with get_connection() as conn:
        set_search_path(conn)
        rows = conn.execute(sql, {"limit": int(limit)}).mappings().all()

    return [
        {
            "run_id": int(row["run_id"]),
            "created_at": row["created_at"].isoformat() if row["created_at"] is not None else None,
            "file_name": row["file_name"],
            "route_index": int(row["route_index"]),
            "route_name": row["route_name"],
            "segment_index": int(row["segment_index"]),
            "risk_label": row["risk_label"],
            "evac_label": row["evac_label"],
            "risk_score": float(row["risk_score"]) if row["risk_score"] is not None else None,
            "risk_confidence": float(row["risk_confidence"]) if row["risk_confidence"] is not None else None,
            "evac_confidence": float(row["evac_confidence"]) if row["evac_confidence"] is not None else None,
            "severity": row["severity"],
            "lat_center": float(row["lat_center"]) if row["lat_center"] is not None else None,
            "lon_center": float(row["lon_center"]) if row["lon_center"] is not None else None,
        }
        for row in rows
    ]

BEGIN;

CREATE TABLE IF NOT EXISTS inference_runs (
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
    risk_distribution    JSONB NOT NULL DEFAULT '{}'::jsonb,
    evac_distribution    JSONB NOT NULL DEFAULT '{}'::jsonb,
    anomaly_distribution JSONB NOT NULL DEFAULT '{}'::jsonb,
    cluster_distribution JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary              JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_meta           JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_inference_runs_created_at
    ON inference_runs(created_at DESC);

CREATE INDEX IF NOT EXISTS ix_inference_runs_worst_risk
    ON inference_runs(worst_risk);

CREATE TABLE IF NOT EXISTS inference_segments (
    run_segment_id       BIGSERIAL PRIMARY KEY,
    run_id               BIGINT NOT NULL REFERENCES inference_runs(run_id) ON DELETE CASCADE,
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
    features             JSONB NOT NULL DEFAULT '{}'::jsonb,
    pred                 JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, route_index, segment_index)
);

CREATE INDEX IF NOT EXISTS ix_inference_segments_run_id
    ON inference_segments(run_id);

CREATE INDEX IF NOT EXISTS ix_inference_segments_risk_label
    ON inference_segments(risk_label);

CREATE INDEX IF NOT EXISTS ix_inference_segments_risk_score
    ON inference_segments(risk_score DESC);

CREATE OR REPLACE VIEW v_inference_runs_overview AS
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
FROM inference_runs r
ORDER BY r.created_at DESC, r.run_id DESC;

CREATE OR REPLACE VIEW v_inference_segments_hotspots AS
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
FROM inference_segments s
JOIN inference_runs r
  ON r.run_id = s.run_id
WHERE s.risk_label <> 'none'
   OR COALESCE(s.risk_score, 0) >= 0.35
ORDER BY s.risk_score DESC NULLS LAST, r.created_at DESC, s.run_id DESC;

COMMIT;

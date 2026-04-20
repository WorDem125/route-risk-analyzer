BEGIN;

CREATE TABLE IF NOT EXISTS segment_labels (
    segment_id      BIGSERIAL PRIMARY KEY,
    track_id        BIGINT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    segment_index   INT NOT NULL,
    start_seq       INT,
    end_seq         INT,
    lat_center      DOUBLE PRECISION,
    lon_center      DOUBLE PRECISION,
    features        JSONB NOT NULL DEFAULT '{}'::jsonb,
    cluster_id      INT,
    risk_label      TEXT,
    evac_label      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (track_id, segment_index)
);

CREATE INDEX IF NOT EXISTS ix_segment_labels_track_id
    ON segment_labels(track_id);

CREATE INDEX IF NOT EXISTS ix_segment_labels_cluster_id
    ON segment_labels(cluster_id);

CREATE INDEX IF NOT EXISTS ix_segment_labels_lat_lon
    ON segment_labels(lat_center, lon_center);

COMMENT ON TABLE segment_labels IS 'Segment-level feature store for training and route inference.';

COMMIT;

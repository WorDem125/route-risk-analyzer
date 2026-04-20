BEGIN;

DROP INDEX IF EXISTS ux_track_points_track_seq;

CREATE UNIQUE INDEX IF NOT EXISTS ux_track_points_track_segment_seq
    ON track_points(track_id, segment_index, seq);

COMMIT;

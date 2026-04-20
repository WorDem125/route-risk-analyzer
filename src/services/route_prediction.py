from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from typing import Any, Iterable, List, Sequence

import gpxpy
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


FEATURE_COLS: List[str] = [
    "distance_m",
    "duration_s",
    "avg_speed_mps",
    "elev_gain_m",
    "elev_loss_m",
    "elev_min_m",
    "elev_max_m",
    "slope",
    "points",
    "temp_c",
    "nearby_waterway_total",
    "nearby_highway_total",
    "nearby_natural_total",
    "nearby_landuse_total",
    "nearby_building_total",
    "cluster_id",
]

RISK_PRIORITY = {"none": 0, "flood": 1, "fire": 2}
EVAC_PRIORITY = {"easy": 0, "medium": 1, "hard": 2}
EARTH_RADIUS_M = 6_371_000.0
UNSUPERVISED_FEATURES = [
    "distance_m",
    "duration_s",
    "avg_speed_mps",
    "elev_gain_m",
    "elev_loss_m",
    "elev_min_m",
    "elev_max_m",
    "slope",
    "points",
]
EXPLAIN_FEATURES = [
    "distance_m",
    "duration_s",
    "avg_speed_mps",
    "elev_gain_m",
    "elev_loss_m",
    "elev_min_m",
    "elev_max_m",
    "slope",
    "points",
]


@dataclass
class RoutePoint:
    seq: int
    lat: float
    lon: float
    ele: float | None
    time: datetime | None


@dataclass
class ParsedRoute:
    name: str
    points: list[RoutePoint]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    a = (
        np.sin(delta_phi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    )
    return float(2.0 * EARTH_RADIUS_M * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)))


def parse_gpx_bytes(content: bytes, filename: str) -> list[ParsedRoute]:
    text = content.decode("utf-8", errors="replace")
    gpx = gpxpy.parse(StringIO(text))
    routes: list[ParsedRoute] = []

    for index, track in enumerate(gpx.tracks):
        points: list[RoutePoint] = []
        seq = 1
        for segment in track.segments:
            for point in segment.points:
                points.append(
                    RoutePoint(
                        seq=seq,
                        lat=float(point.latitude),
                        lon=float(point.longitude),
                        ele=_safe_float(point.elevation),
                        time=point.time,
                    )
                )
                seq += 1
        if points:
            routes.append(ParsedRoute(name=track.name or f"{filename}-track-{index + 1}", points=points))

    if routes:
        return routes

    for index, route in enumerate(gpx.routes):
        points = [
            RoutePoint(
                seq=seq,
                lat=float(point.latitude),
                lon=float(point.longitude),
                ele=_safe_float(point.elevation),
                time=point.time,
            )
            for seq, point in enumerate(route.points, start=1)
        ]
        if points:
            routes.append(ParsedRoute(name=route.name or f"{filename}-route-{index + 1}", points=points))

    return routes


def _compute_segment_features(points: Sequence[RoutePoint]) -> dict[str, Any]:
    if len(points) < 2:
        raise ValueError("At least two points are required to build segment features.")

    start = points[0]
    end = points[-1]
    distance_m = haversine_m(start.lat, start.lon, end.lat, end.lon)

    elev_values = [point.ele for point in points if point.ele is not None]
    elev_min_m = min(elev_values) if elev_values else None
    elev_max_m = max(elev_values) if elev_values else None
    elev_gain_m = None
    elev_loss_m = None
    if len(elev_values) > 1:
        diffs = np.diff(np.array(elev_values, dtype=float))
        elev_gain_m = float(diffs[diffs > 0].sum())
        elev_loss_m = float((-diffs[diffs < 0]).sum())

    time_values = [point.time for point in points if point.time is not None]
    duration_s = None
    if len(time_values) >= 2:
        duration_s = float((time_values[-1] - time_values[0]).total_seconds())

    avg_speed_mps = None
    if duration_s and duration_s > 0:
        avg_speed_mps = distance_m / duration_s

    slope = None
    if elev_min_m is not None and elev_max_m is not None and distance_m > 0:
        slope = float((elev_max_m - elev_min_m) / distance_m)

    return {
        "distance_m": float(distance_m),
        "duration_s": duration_s,
        "avg_speed_mps": avg_speed_mps,
        "elev_gain_m": elev_gain_m,
        "elev_loss_m": elev_loss_m,
        "elev_min_m": elev_min_m,
        "elev_max_m": elev_max_m,
        "slope": slope,
        "points": int(len(points)),
        "temp_c": np.nan,
        "nearby_waterway_total": np.nan,
        "nearby_highway_total": np.nan,
        "nearby_natural_total": np.nan,
        "nearby_landuse_total": np.nan,
        "nearby_building_total": np.nan,
        "cluster_id": np.nan,
    }


def build_segment_rows(routes: Sequence[ParsedRoute], segment_size: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for route_index, route in enumerate(routes, start=1):
        for segment_index, start in enumerate(range(0, len(route.points), segment_size), start=1):
            segment_points = route.points[start : start + segment_size]
            if len(segment_points) < 2:
                continue

            center_lat = float(np.mean([point.lat for point in segment_points]))
            center_lon = float(np.mean([point.lon for point in segment_points]))
            features = _compute_segment_features(segment_points)

            rows.append(
                {
                    "route_index": route_index,
                    "route_name": route.name,
                    "segment_index": segment_index,
                    "start_seq": segment_points[0].seq,
                    "end_seq": segment_points[-1].seq,
                    "lat_center": center_lat,
                    "lon_center": center_lon,
                    **features,
                }
            )

    if not rows:
        raise ValueError("The uploaded GPX file does not contain enough points for prediction.")
    return rows


def build_feature_frame(segment_rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(segment_rows)
    return frame[FEATURE_COLS].copy()


def _predict_proba(model: Any, features: pd.DataFrame) -> list[dict[str, float]] | None:
    if not hasattr(model, "predict_proba"):
        return None
    try:
        matrix = model.predict_proba(features)
    except Exception:
        return None

    classes = getattr(model, "classes_", None)
    if classes is None:
        return None

    probabilities: list[dict[str, float]] = []
    for row in matrix:
        probabilities.append({str(label): float(value) for label, value in zip(classes, row)})
    return probabilities


def _confidence_from_proba(proba: dict[str, float] | None, fallback_label: str) -> tuple[str, float]:
    if not proba:
        return fallback_label, 1.0
    label, value = max(proba.items(), key=lambda item: item[1])
    return str(label), float(value)


def _risk_score_from_proba(risk_label: str, proba: dict[str, float] | None) -> float:
    if not proba:
        return 0.7 if risk_label in {"flood", "fire"} else 0.05
    score = 1.0 - float(proba.get("none", 0.0))
    return float(min(1.0, max(0.0, score)))


def _severity_from_score(risk_label: str, risk_score: float) -> str:
    if risk_label == "fire" or risk_score >= 0.7:
        return "critical"
    if risk_label == "flood" or risk_score >= 0.35:
        return "elevated"
    return "low"


def _top_risk_segments(segments: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    ordered = sorted(
        segments,
        key=lambda segment: (
            float(segment["pred"].get("risk_score", 0.0)),
            RISK_PRIORITY.get(str(segment["pred"].get("risk_label", "none")), -1),
        ),
        reverse=True,
    )
    return [
        {
            "route_name": segment["route_name"],
            "segment_index": int(segment["segment_index"]),
            "risk_label": segment["pred"]["risk_label"],
            "evac_label": segment["pred"]["evac_label"],
            "risk_score": float(segment["pred"].get("risk_score", 0.0)),
            "severity": segment["pred"].get("severity", "low"),
        }
        for segment in ordered[:limit]
    ]


def _extract_estimator(model: Any) -> Any:
    named_steps = getattr(model, "named_steps", None)
    if isinstance(named_steps, dict) and "model" in named_steps:
        return named_steps["model"]
    return model


def _extract_feature_weights(model: Any, feature_names: Sequence[str]) -> dict[str, float]:
    estimator = _extract_estimator(model)
    raw_values: np.ndarray | None = None

    if hasattr(estimator, "feature_importances_"):
        raw_values = np.asarray(getattr(estimator, "feature_importances_"), dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(getattr(estimator, "coef_"), dtype=float)
        if coef.ndim == 1:
            raw_values = np.abs(coef)
        elif coef.ndim > 1:
            raw_values = np.mean(np.abs(coef), axis=0)

    weights = np.zeros(len(feature_names), dtype=float)
    if raw_values is not None and raw_values.size > 0:
        usable = min(len(feature_names), len(raw_values))
        weights[:usable] = raw_values[:usable]

    if float(weights.sum()) <= 1e-12:
        weights = np.ones(len(feature_names), dtype=float)

    weights = weights / float(weights.sum())
    return {name: float(weights[index]) for index, name in enumerate(feature_names)}


def _build_driver_matrix(
    features: pd.DataFrame,
    feature_weights: dict[str, float],
) -> dict[str, Any]:
    cols = [name for name in EXPLAIN_FEATURES if name in features.columns and name in feature_weights]
    if not cols:
        return {
            "features": [],
            "values": np.empty((0, 0), dtype=float),
            "z_scores": np.empty((0, 0), dtype=float),
            "contributions": np.empty((0, 0), dtype=float),
            "weights": np.empty((0,), dtype=float),
        }

    frame = features[cols].copy()
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.fillna(frame.median(numeric_only=True)).fillna(0.0)

    values = frame.to_numpy(dtype=float)
    means = values.mean(axis=0)
    stds = values.std(axis=0)
    stds = np.where(stds < 1e-9, 1.0, stds)
    z_scores = (values - means) / stds
    weights = np.asarray([feature_weights[col] for col in cols], dtype=float)
    contributions = np.abs(z_scores) * weights

    return {
        "features": cols,
        "values": values,
        "z_scores": z_scores,
        "contributions": contributions,
        "weights": weights,
    }


def _segment_drivers(matrix: dict[str, Any], row_index: int, limit: int = 3) -> list[dict[str, Any]]:
    features = matrix["features"]
    values = matrix["values"]
    z_scores = matrix["z_scores"]
    contributions = matrix["contributions"]
    weights = matrix["weights"]

    if not features or row_index >= len(values):
        return []

    row_contrib = np.asarray(contributions[row_index], dtype=float)
    order = np.argsort(row_contrib)[::-1]
    drivers: list[dict[str, Any]] = []
    for index in order:
        score = float(row_contrib[index])
        if score <= 0 and drivers:
            continue
        z_value = float(z_scores[row_index, index])
        if z_value >= 0.5:
            direction = "high"
        elif z_value <= -0.5:
            direction = "low"
        else:
            direction = "neutral"
        drivers.append(
            {
                "feature": str(features[index]),
                "value": float(values[row_index, index]),
                "z_score": z_value,
                "weight": float(weights[index]),
                "driver_score": score,
                "direction": direction,
            }
        )
        if len(drivers) >= limit:
            break
    return drivers


def _top_weighted_features(feature_weights: dict[str, float], limit: int = 6) -> list[dict[str, Any]]:
    ordered = sorted(
        ((name, weight) for name, weight in feature_weights.items() if float(weight) > 0.0),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"feature": str(name), "weight": float(weight)}
        for name, weight in ordered[:limit]
    ]


def _aggregate_driver_contributions(matrix: dict[str, Any], limit: int = 6) -> list[dict[str, Any]]:
    features = matrix["features"]
    contributions = matrix["contributions"]
    weights = matrix["weights"]
    if not features or contributions.size == 0:
        return []

    mean_contrib = np.mean(contributions, axis=0)
    order = np.argsort(mean_contrib)[::-1]
    rows: list[dict[str, Any]] = []
    for index in order[:limit]:
        rows.append(
            {
                "feature": str(features[index]),
                "mean_driver_score": float(mean_contrib[index]),
                "weight": float(weights[index]),
            }
        )
    return rows


def _fit_unsupervised_signals(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    frame = features[UNSUPERVISED_FEATURES].copy()
    n_rows = len(frame)
    if n_rows == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    matrix = SimpleImputer(strategy="median").fit_transform(frame)
    scaled = StandardScaler().fit_transform(matrix)

    if n_rows >= 6:
        n_clusters = min(4, max(2, int(np.sqrt(max(2, n_rows // 2)))))
        cluster_id = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit_predict(scaled).astype(int)
    else:
        cluster_id = np.zeros(n_rows, dtype=int)

    if n_rows >= 10:
        contamination = float(min(0.15, max(0.03, 5.0 / n_rows)))
        iso = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
        )
        raw = -iso.fit(scaled).score_samples(scaled)
    else:
        raw = np.linalg.norm(scaled, axis=1)

    raw = np.asarray(raw, dtype=float)
    if np.ptp(raw) <= 1e-12:
        anomaly_score = np.zeros(n_rows, dtype=float)
    else:
        anomaly_score = (raw - raw.min()) / (raw.max() - raw.min())
    return cluster_id, anomaly_score


def _anomaly_level(score: float) -> str:
    if score >= 0.75:
        return "critical"
    if score >= 0.50:
        return "elevated"
    return "normal"


def _top_anomaly_segments(segments: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    ordered = sorted(
        segments,
        key=lambda segment: float(segment["pred"].get("anomaly_score", 0.0)),
        reverse=True,
    )
    return [
        {
            "route_name": segment["route_name"],
            "segment_index": int(segment["segment_index"]),
            "anomaly_score": float(segment["pred"].get("anomaly_score", 0.0)),
            "anomaly_level": segment["pred"].get("anomaly_level", "normal"),
            "risk_label": segment["pred"].get("risk_label", "none"),
        }
        for segment in ordered[:limit]
    ]


def _pick_worst(labels: Iterable[str], priority: dict[str, int]) -> str:
    return max(labels, key=lambda label: priority.get(label, -1))


def predict_routes(
    *,
    filename: str,
    content: bytes,
    risk_model: Any,
    evac_model: Any,
    segment_size: int,
) -> dict[str, Any]:
    routes = parse_gpx_bytes(content, filename)
    if not routes:
        raise ValueError("The uploaded file does not contain GPX tracks or routes.")

    segment_rows = build_segment_rows(routes, segment_size=segment_size)
    features = build_feature_frame(segment_rows)

    risk_predictions = risk_model.predict(features)
    evac_predictions = evac_model.predict(features)
    risk_probabilities = _predict_proba(risk_model, features)
    evac_probabilities = _predict_proba(evac_model, features)
    local_cluster_ids, anomaly_scores = _fit_unsupervised_signals(features)
    risk_feature_weights = _extract_feature_weights(risk_model, FEATURE_COLS)
    evac_feature_weights = _extract_feature_weights(evac_model, FEATURE_COLS)
    risk_driver_matrix = _build_driver_matrix(features, risk_feature_weights)
    evac_driver_matrix = _build_driver_matrix(features, evac_feature_weights)

    segments: list[dict[str, Any]] = []
    for index, row in enumerate(segment_rows):
        risk_proba = risk_probabilities[index] if risk_probabilities is not None else None
        evac_proba = evac_probabilities[index] if evac_probabilities is not None else None
        risk_label = str(risk_predictions[index])
        evac_label = str(evac_predictions[index])
        risk_proba_label, risk_confidence = _confidence_from_proba(risk_proba, risk_label)
        evac_proba_label, evac_confidence = _confidence_from_proba(evac_proba, evac_label)
        risk_score = _risk_score_from_proba(risk_label, risk_proba)
        severity = _severity_from_score(risk_label, risk_score)
        anomaly_score = float(anomaly_scores[index]) if index < len(anomaly_scores) else 0.0
        anomaly_level = _anomaly_level(anomaly_score)

        item = {
            "route_index": row["route_index"],
            "route_name": row["route_name"],
            "segment_index": row["segment_index"],
            "start_seq": row["start_seq"],
            "end_seq": row["end_seq"],
            "lat_center": row["lat_center"],
            "lon_center": row["lon_center"],
            "features": {name: row[name] for name in FEATURE_COLS},
            "pred": {
                "risk_label": risk_label,
                "evac_label": evac_label,
                "risk_confidence": float(risk_confidence),
                "evac_confidence": float(evac_confidence),
                "risk_score": float(risk_score),
                "severity": severity,
                "risk_proba_label": risk_proba_label,
                "evac_proba_label": evac_proba_label,
                "cluster_id_local": int(local_cluster_ids[index]) if index < len(local_cluster_ids) else 0,
                "anomaly_score": anomaly_score,
                "anomaly_level": anomaly_level,
                "risk_drivers": _segment_drivers(risk_driver_matrix, index, limit=3),
                "evac_drivers": _segment_drivers(evac_driver_matrix, index, limit=3),
            },
        }
        if risk_proba is not None:
            item["pred"]["risk_proba"] = risk_proba
        if evac_proba is not None:
            item["pred"]["evac_proba"] = evac_proba
        segments.append(item)

    risk_counts = pd.Series([segment["pred"]["risk_label"] for segment in segments]).value_counts().to_dict()
    evac_counts = pd.Series([segment["pred"]["evac_label"] for segment in segments]).value_counts().to_dict()
    anomaly_counts = pd.Series([segment["pred"]["anomaly_level"] for segment in segments]).value_counts().to_dict()
    cluster_ids, cluster_counts = np.unique(local_cluster_ids, return_counts=True)
    risk_scores = [float(segment["pred"].get("risk_score", 0.0)) for segment in segments]
    anomaly_scores_summary = [float(segment["pred"].get("anomaly_score", 0.0)) for segment in segments]
    high_risk_segments = sum(1 for score in risk_scores if score >= 0.35)
    elevated_anomaly_segments = sum(1 for score in anomaly_scores_summary if score >= 0.50)
    critical_anomaly_segments = sum(1 for score in anomaly_scores_summary if score >= 0.75)

    return {
        "file_name": filename,
        "routes_found": len(routes),
        "segments_analyzed": len(segments),
        "segment_size": segment_size,
        "summary": {
            "worst_risk": _pick_worst((segment["pred"]["risk_label"] for segment in segments), RISK_PRIORITY),
            "worst_evac": _pick_worst((segment["pred"]["evac_label"] for segment in segments), EVAC_PRIORITY),
            "risk_distribution": {str(key): int(value) for key, value in risk_counts.items()},
            "evac_distribution": {str(key): int(value) for key, value in evac_counts.items()},
            "max_risk_score": float(max(risk_scores)) if risk_scores else 0.0,
            "avg_risk_score": float(np.mean(risk_scores)) if risk_scores else 0.0,
            "high_risk_segments": int(high_risk_segments),
            "top_risk_segments": _top_risk_segments(segments),
            "max_anomaly_score": float(max(anomaly_scores_summary)) if anomaly_scores_summary else 0.0,
            "avg_anomaly_score": float(np.mean(anomaly_scores_summary)) if anomaly_scores_summary else 0.0,
            "elevated_anomaly_segments": int(elevated_anomaly_segments),
            "critical_anomaly_segments": int(critical_anomaly_segments),
            "top_anomaly_segments": _top_anomaly_segments(segments),
            "anomaly_distribution": {str(key): int(value) for key, value in anomaly_counts.items()},
            "local_cluster_distribution": {
                str(int(cluster_id)): int(count)
                for cluster_id, count in zip(cluster_ids.tolist(), cluster_counts.tolist())
            },
            "risk_top_features_global": _top_weighted_features(risk_feature_weights),
            "evac_top_features_global": _top_weighted_features(evac_feature_weights),
            "risk_top_drivers": _aggregate_driver_contributions(risk_driver_matrix),
            "evac_top_drivers": _aggregate_driver_contributions(evac_driver_matrix),
        },
        "segments": segments,
    }

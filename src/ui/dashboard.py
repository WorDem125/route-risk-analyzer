from __future__ import annotations

import json
import os
from dataclasses import dataclass
from math import log2
from typing import Any

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

from src.services.route_prediction import ParsedRoute, haversine_m, parse_gpx_bytes


DEFAULT_API_BASE = os.getenv("STREAMLIT_API_BASE_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_S = 120
CARTO_LIGHT_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
GEOCODER_URL = "https://nominatim.openstreetmap.org/reverse"

RISK_COLORS = {
    "none": [34, 139, 34, 180],
    "flood": [255, 140, 0, 220],
    "fire": [220, 20, 60, 230],
}

EVAC_RADIUS = {
    "easy": 70,
    "medium": 100,
    "hard": 140,
}

RISK_TITLES = {
    "none": "Низкий",
    "flood": "Подтопление",
    "fire": "Пожар",
}

EVAC_TITLES = {
    "easy": "Простая",
    "medium": "Средняя",
    "hard": "Сложная",
}

RISK_ORDER = {"none": 0, "flood": 1, "fire": 2}
EVAC_ORDER = {"easy": 0, "medium": 1, "hard": 2}
SEVERITY_TITLES = {
    "low": "Низкая",
    "elevated": "Повышенная",
    "critical": "Критическая",
}
ANOMALY_TITLES = {
    "normal": "Норма",
    "elevated": "Аномалия",
    "critical": "Критичная аномалия",
}


@dataclass
class DashboardState:
    file_name: str
    file_bytes: bytes
    prediction: dict[str, Any]
    segment_size: int


def api_get(base_url: str, path: str) -> tuple[bool, Any]:
    try:
        response = requests.get(f"{base_url.rstrip('/')}{path}", timeout=REQUEST_TIMEOUT_S)
        return response.ok, response.json()
    except Exception as exc:
        return False, str(exc)


def api_predict(base_url: str, file_name: str, content: bytes, segment_size: int) -> tuple[bool, Any]:
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/predict",
            files={"file": (file_name, content, "application/gpx+xml")},
            data={"segment_size": segment_size},
            timeout=REQUEST_TIMEOUT_S,
        )
        return response.ok, response.json()
    except Exception as exc:
        return False, str(exc)


def pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _fmt_number(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "н/д"
    try:
        return f"{float(value):,.{digits}f}{suffix}".replace(",", " ")
    except (TypeError, ValueError):
        return str(value)


def _point_to_coords(point: Any) -> list[float]:
    return [float(point.lon), float(point.lat)]


@st.cache_data(show_spinner=False, ttl=86400)
def reverse_geocode_point(lat: float, lon: float) -> str | None:
    try:
        response = requests.get(
            GEOCODER_URL,
            params={
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "format": "jsonv2",
                "zoom": 10,
                "addressdetails": 1,
            },
            headers={"User-Agent": "route-risk-analyzer/1.0"},
            timeout=8,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return None

    address = payload.get("address", {})
    parts = [
        address.get("city")
        or address.get("town")
        or address.get("village")
        or address.get("hamlet")
        or address.get("county"),
        address.get("state"),
        address.get("country"),
    ]
    label = ", ".join(part for part in parts if part)
    return label or payload.get("display_name")


def _route_distance_m(route: ParsedRoute) -> float:
    total = 0.0
    for start, end in zip(route.points, route.points[1:]):
        total += haversine_m(start.lat, start.lon, end.lat, end.lon)
    return total


def _route_elevation_stats(route: ParsedRoute) -> tuple[float | None, float | None, float | None]:
    elev_values = [float(point.ele) for point in route.points if point.ele is not None]
    if not elev_values:
        return None, None, None

    elev_gain = 0.0
    prev = elev_values[0]
    for current in elev_values[1:]:
        diff = current - prev
        if diff > 0:
            elev_gain += diff
        prev = current
    return min(elev_values), max(elev_values), elev_gain


def _route_summary(routes: list[ParsedRoute]) -> dict[str, Any]:
    point_count = sum(len(route.points) for route in routes)
    distance_m = sum(_route_distance_m(route) for route in routes)
    return {
        "routes": len(routes),
        "points": point_count,
        "distance_m": distance_m,
    }


def _route_paths(routes: list[ParsedRoute]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, route in enumerate(routes, start=1):
        rows.append(
            {
                "route_index": index,
                "route_name": route.name,
                "path": [_point_to_coords(point) for point in route.points],
            }
        )
    return rows


def _route_markers(routes: list[ParsedRoute]) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    for index, route in enumerate(routes, start=1):
        start = route.points[0]
        end = route.points[-1]
        markers.extend(
            [
                {
                    "route_index": index,
                    "route_name": route.name,
                    "marker_type": "Старт",
                    "label": f"Старт {index}",
                    "lat": float(start.lat),
                    "lon": float(start.lon),
                    "color": [0, 102, 204, 220],
                },
                {
                    "route_index": index,
                    "route_name": route.name,
                    "marker_type": "Финиш",
                    "label": f"Финиш {index}",
                    "lat": float(end.lat),
                    "lon": float(end.lon),
                    "color": [198, 40, 40, 220],
                },
            ]
        )
    return markers


def _elevation_profile_dataframe(routes: list[ParsedRoute]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cumulative_distance = 0.0
    for route_index, route in enumerate(routes, start=1):
        route_distance = 0.0
        previous_point = None
        for point in route.points:
            if previous_point is not None:
                step_distance = haversine_m(previous_point.lat, previous_point.lon, point.lat, point.lon)
                route_distance += step_distance
                cumulative_distance += step_distance
            rows.append(
                {
                    "route_index": route_index,
                    "route_name": route.name,
                    "distance_km": cumulative_distance / 1000.0,
                    "route_distance_km": route_distance / 1000.0,
                    "elevation_m": float(point.ele) if point.ele is not None else None,
                }
            )
            previous_point = point
    return pd.DataFrame(rows)


def _segment_score_dataframe(prediction: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for segment in prediction.get("segments", []):
        pred = segment.get("pred", {})
        rows.append(
            {
                "segment_key": f"{segment['route_index']}-{segment['segment_index']}",
                "route_name": segment["route_name"],
                "segment_index": int(segment["segment_index"]),
                "risk_score": float(pred.get("risk_score", 0.0)),
                "risk_confidence": float(pred.get("risk_confidence", 0.0)),
                "evac_confidence": float(pred.get("evac_confidence", 0.0)),
                "anomaly_score": float(pred.get("anomaly_score", 0.0)),
                "risk_label": pred.get("risk_label", "none"),
                "severity": pred.get("severity", "low"),
                "anomaly_level": pred.get("anomaly_level", "normal"),
                "cluster_id_local": int(pred.get("cluster_id_local", 0)),
                "distance_m": segment["features"].get("distance_m"),
                "slope": segment["features"].get("slope"),
            }
        )
    return pd.DataFrame(rows)


def _segment_map_rows(routes: list[ParsedRoute], prediction: dict[str, Any], segment_size: int) -> list[dict[str, Any]]:
    prediction_by_key = {
        (int(segment["route_index"]), int(segment["segment_index"])): segment
        for segment in prediction.get("segments", [])
    }

    rows: list[dict[str, Any]] = []
    for route_index, route in enumerate(routes, start=1):
        for segment_index, start in enumerate(range(0, len(route.points), segment_size), start=1):
            segment_points = route.points[start : start + segment_size]
            if len(segment_points) < 2:
                continue

            payload = prediction_by_key.get((route_index, segment_index), {})
            pred = payload.get("pred", {})
            features = payload.get("features", {})
            risk_label = str(pred.get("risk_label", "none"))
            evac_label = str(pred.get("evac_label", "easy"))

            rows.append(
                {
                    "route_index": route_index,
                    "route_name": route.name,
                    "segment_index": segment_index,
                    "risk_label": risk_label,
                    "evac_label": evac_label,
                    "distance_m": features.get("distance_m"),
                    "avg_speed_mps": features.get("avg_speed_mps"),
                    "slope": features.get("slope"),
                    "anomaly_score": pred.get("anomaly_score"),
                    "anomaly_level": pred.get("anomaly_level"),
                    "anomaly_title": ANOMALY_TITLES.get(pred.get("anomaly_level", "normal"), pred.get("anomaly_level", "normal")),
                    "lat_center": float(payload.get("lat_center", segment_points[len(segment_points) // 2].lat)),
                    "lon_center": float(payload.get("lon_center", segment_points[len(segment_points) // 2].lon)),
                    "path": [_point_to_coords(point) for point in segment_points],
                    "color": RISK_COLORS.get(risk_label, [120, 120, 120, 180]),
                    "radius": EVAC_RADIUS.get(evac_label, 70),
                }
            )
    return rows


def _default_zoom(routes: list[ParsedRoute]) -> float:
    points = [point for route in routes for point in route.points]
    lat_min = min(point.lat for point in points)
    lat_max = max(point.lat for point in points)
    lon_min = min(point.lon for point in points)
    lon_max = max(point.lon for point in points)
    span = max(lat_max - lat_min, lon_max - lon_min, 0.0005)
    zoom = 8.5 - log2(span * 111)
    return float(max(3.5, min(14.0, zoom)))


def _build_map(routes: list[ParsedRoute], prediction: dict[str, Any], segment_size: int) -> pdk.Deck:
    route_rows = _route_paths(routes)
    marker_rows = _route_markers(routes)
    segment_rows = _segment_map_rows(routes, prediction, segment_size)

    all_points = [point for route in routes for point in route.points]
    view_state = pdk.ViewState(
        latitude=sum(point.lat for point in all_points) / len(all_points),
        longitude=sum(point.lon for point in all_points) / len(all_points),
        zoom=_default_zoom(routes),
        pitch=25,
        bearing=0,
    )

    route_layer = pdk.Layer(
        "PathLayer",
        route_rows,
        get_path="path",
        get_width=4,
        get_color=[35, 35, 35, 120],
        pickable=True,
        auto_highlight=False,
    )

    segment_path_layer = pdk.Layer(
        "PathLayer",
        segment_rows,
        get_path="path",
        get_width=8,
        get_color="color",
        pickable=True,
        auto_highlight=True,
    )

    segment_point_layer = pdk.Layer(
        "ScatterplotLayer",
        segment_rows,
        get_position="[lon_center, lat_center]",
        get_fill_color="color",
        get_radius="radius",
        radius_min_pixels=4,
        radius_max_pixels=16,
        pickable=True,
        auto_highlight=True,
    )

    marker_layer = pdk.Layer(
        "ScatterplotLayer",
        marker_rows,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius=120,
        radius_min_pixels=5,
        radius_max_pixels=10,
        pickable=True,
        auto_highlight=True,
    )

    marker_text_layer = pdk.Layer(
        "TextLayer",
        marker_rows,
        get_position="[lon, lat]",
        get_text="label",
        get_color=[24, 24, 27, 220],
        get_size=14,
        get_alignment_baseline="'top'",
        get_pixel_offset=[0, 14],
        pickable=False,
    )

    tooltip = {
        "html": """
        <b>Маршрут:</b> {route_name}<br/>
        <b>Сегмент:</b> {segment_index}<br/>
        <b>Точка:</b> {marker_type}<br/>
        <b>Риск:</b> {risk_label}<br/>
        <b>Эвакуация:</b> {evac_label}<br/>
        <b>Anomaly score:</b> {anomaly_score}<br/>
        <b>Аномалия:</b> {anomaly_title}<br/>
        <b>Дистанция:</b> {distance_m} м<br/>
        <b>Средняя скорость:</b> {avg_speed_mps} м/с<br/>
        <b>Уклон:</b> {slope}
        """,
        "style": {
            "backgroundColor": "rgba(17, 24, 39, 0.92)",
            "color": "white",
            "fontSize": "12px",
        },
    }

    return pdk.Deck(
        map_style=CARTO_LIGHT_STYLE,
        initial_view_state=view_state,
        layers=[route_layer, segment_path_layer, segment_point_layer, marker_layer, marker_text_layer],
        tooltip=tooltip,
    )


def _segments_dataframe(prediction: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for segment in prediction.get("segments", []):
        rows.append(
            {
                "Маршрут": segment["route_name"],
                "Сегмент": segment["segment_index"],
                "Начальная точка": segment["start_seq"],
                "Конечная точка": segment["end_seq"],
                "Риск": RISK_TITLES.get(segment["pred"]["risk_label"], segment["pred"]["risk_label"]),
                "Эвакуация": EVAC_TITLES.get(segment["pred"]["evac_label"], segment["pred"]["evac_label"]),
                "Risk score": segment["pred"].get("risk_score"),
                "Уверенность риска": segment["pred"].get("risk_confidence"),
                "Уверенность эвакуации": segment["pred"].get("evac_confidence"),
                "Серьёзность": SEVERITY_TITLES.get(
                    segment["pred"].get("severity", "low"),
                    segment["pred"].get("severity", "low"),
                ),
                "Anomaly score": segment["pred"].get("anomaly_score"),
                "Аномалия": ANOMALY_TITLES.get(
                    segment["pred"].get("anomaly_level", "normal"),
                    segment["pred"].get("anomaly_level", "normal"),
                ),
                "Локальный кластер": segment["pred"].get("cluster_id_local"),
                "Дистанция, м": segment["features"]["distance_m"],
                "Скорость, м/с": segment["features"]["avg_speed_mps"],
                "Уклон": segment["features"]["slope"],
                "_risk_order": RISK_ORDER.get(segment["pred"]["risk_label"], -1),
                "_evac_order": EVAC_ORDER.get(segment["pred"]["evac_label"], -1),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(
        by=["_risk_order", "_evac_order", "Дистанция, м"],
        ascending=[False, False, False],
    ).drop(columns=["_risk_order", "_evac_order"])
    return frame


def _show_status(api_base: str) -> None:
    status_col, models_col = st.columns(2)

    with status_col:
        st.subheader("Состояние сервиса")
        health_ok, health_payload = api_get(api_base, "/health")
        if health_ok:
            st.success("API доступен")
            db_info = health_payload["db"]
            st.write(f"База данных: `{'доступна' if db_info['reachable'] else 'недоступна'}`")
            st.caption(db_info["message"])
            inference_store = health_payload.get("inference_store", {})
            if inference_store:
                st.write(
                    "История inference: "
                    f"`{'включена' if inference_store.get('enabled') else 'выключена'}`"
                )
                st.caption(inference_store.get("message", ""))
        else:
            st.error("API недоступен")
            st.code(str(health_payload))

    with models_col:
        st.subheader("Реестр моделей")
        models_ok, models_payload = api_get(api_base, "/models")
        if models_ok:
            risk_meta = models_payload["risk"]
            evac_meta = models_payload["evac"]
            st.write(f"Модель риска: `{'загружена' if risk_meta['loaded'] else 'не загружена'}`")
            st.write(f"Модель эвакуации: `{'загружена' if evac_meta['loaded'] else 'не загружена'}`")
            if risk_meta.get("meta"):
                st.caption(
                    f"F1 macro риска: {_fmt_number(risk_meta['meta'].get('best_f1_macro'), 3)} | "
                    f"F1 macro эвакуации: {_fmt_number(evac_meta['meta'].get('best_f1_macro'), 3)}"
                )
        else:
            st.error("Метаданные моделей недоступны")
            st.code(str(models_payload))


def _show_legend() -> None:
    st.markdown(
        """
        **Легенда**

        - зелёный сегмент: низкий риск
        - оранжевый сегмент: подтопление
        - красный сегмент: пожар
        - размер точки: сложность эвакуации
        """
    )


def _render_upload_overview(routes: list[ParsedRoute]) -> None:
    summary = _route_summary(routes)
    st.subheader("Предпросмотр маршрута")
    col1, col2, col3 = st.columns(3)
    col1.metric("Маршрутов в файле", summary["routes"])
    col2.metric("Точек трека", summary["points"])
    col3.metric("Протяжённость", f"{summary['distance_m'] / 1000:.2f} км")

    preview_rows = []
    for index, route in enumerate(routes, start=1):
        preview_rows.append(
            {
                "Маршрут": route.name,
                "Индекс": index,
                "Точек": len(route.points),
                "Длина, км": round(_route_distance_m(route) / 1000, 2),
            }
        )
    st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)


def _render_route_passport(routes: list[ParsedRoute]) -> None:
    st.subheader("Паспорт маршрута")
    rows = []

    for index, route in enumerate(routes, start=1):
        mid_point = route.points[len(route.points) // 2]
        start = route.points[0]
        end = route.points[-1]
        start_name = reverse_geocode_point(start.lat, start.lon) or f"{start.lat:.5f}, {start.lon:.5f}"
        mid_name = reverse_geocode_point(mid_point.lat, mid_point.lon) or f"{mid_point.lat:.5f}, {mid_point.lon:.5f}"
        end_name = reverse_geocode_point(end.lat, end.lon) or f"{end.lat:.5f}, {end.lon:.5f}"
        elev_min, elev_max, elev_gain = _route_elevation_stats(route)

        rows.append(
            {
                "Маршрут": route.name,
                "Индекс": index,
                "Старт": start_name,
                "Через": mid_name,
                "Финиш": end_name,
                "Протяжённость, км": round(_route_distance_m(route) / 1000, 2),
                "Мин. высота, м": round(elev_min, 1) if elev_min is not None else None,
                "Макс. высота, м": round(elev_max, 1) if elev_max is not None else None,
                "Набор высоты, м": round(elev_gain, 1) if elev_gain is not None else None,
            }
        )

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if rows:
        first = rows[0]
        st.caption(
            "Маршрут проходит "
            f"от {first['Старт']} "
            f"через {first['Через']} "
            f"к {first['Финиш']}."
        )


def _render_prediction_summary(state: DashboardState, routes: list[ParsedRoute]) -> None:
    prediction = state.prediction
    summary = prediction["summary"]
    route_summary = _route_summary(routes)

    st.markdown("---")
    metric_row_top = st.columns(4)
    metric_row_top[0].metric("Файл", state.file_name)
    metric_row_top[1].metric("Маршрутов", prediction["routes_found"])
    metric_row_top[2].metric("Сегментов", prediction["segments_analyzed"])
    metric_row_top[3].metric("Протяжённость", f"{route_summary['distance_m'] / 1000:.2f} км")

    metric_row_bottom = st.columns(4)
    metric_row_bottom[0].metric("Критичный риск", RISK_TITLES.get(summary["worst_risk"], summary["worst_risk"]))
    metric_row_bottom[1].metric(
        "Эвакуация",
        EVAC_TITLES.get(summary["worst_evac"], summary["worst_evac"]),
    )
    metric_row_bottom[2].metric("Макс. risk score", f"{summary.get('max_risk_score', 0.0):.3f}")
    metric_row_bottom[3].metric("Высокорисковых сегментов", summary.get("high_risk_segments", 0))

    metric_row_extra = st.columns(4)
    metric_row_extra[0].metric("Средний risk score", f"{summary.get('avg_risk_score', 0.0):.3f}")
    metric_row_extra[1].metric("Размер сегмента", state.segment_size)
    metric_row_extra[2].metric("Макс. anomaly score", f"{summary.get('max_anomaly_score', 0.0):.3f}")
    metric_row_extra[3].metric("Точек в файле", route_summary["points"])

    metric_row_anomaly = st.columns(3)
    metric_row_anomaly[0].metric("Средний anomaly score", f"{summary.get('avg_anomaly_score', 0.0):.3f}")
    metric_row_anomaly[1].metric("Аномальных сегментов", summary.get("elevated_anomaly_segments", 0))
    metric_row_anomaly[2].metric("Критичных аномалий", summary.get("critical_anomaly_segments", 0))


def _render_ml_narrative(prediction: dict[str, Any]) -> None:
    summary = prediction["summary"]
    top_risk_segments = summary.get("top_risk_segments", [])
    top_anomaly_segments = summary.get("top_anomaly_segments", [])
    if not top_risk_segments and not top_anomaly_segments:
        st.info("Модель не выделила сегменты с повышенным score риска.")
        return

    first_risk = top_risk_segments[0] if top_risk_segments else None
    first_anomaly = top_anomaly_segments[0] if top_anomaly_segments else None

    details = []
    details.append(
        f"- Текущий маршрут классифицирован как `{RISK_TITLES.get(summary['worst_risk'], summary['worst_risk'])}`."
    )
    details.append(f"- Максимальный `risk score` по сегментам: `{summary.get('max_risk_score', 0.0):.3f}`.")
    details.append(f"- Максимальный `anomaly score` по сегментам: `{summary.get('max_anomaly_score', 0.0):.3f}`.")

    if first_risk is not None:
        risk_title = RISK_TITLES.get(first_risk["risk_label"], first_risk["risk_label"])
        severity_title = SEVERITY_TITLES.get(first_risk.get("severity", "low"), first_risk.get("severity", "low"))
        details.append(
            "- Наиболее рискованный участок: "
            f"маршрут `{first_risk['route_name']}`, сегмент `{first_risk['segment_index']}` "
            f"({risk_title}, {severity_title})."
        )

    if first_anomaly is not None:
        anomaly_title = ANOMALY_TITLES.get(
            first_anomaly.get("anomaly_level", "normal"),
            first_anomaly.get("anomaly_level", "normal"),
        )
        details.append(
            "- Самый аномальный участок: "
            f"маршрут `{first_anomaly['route_name']}`, сегмент `{first_anomaly['segment_index']}` "
            f"(anomaly score `{first_anomaly.get('anomaly_score', 0.0):.3f}`, {anomaly_title})."
        )

    st.markdown("**Интерпретация модели**\n\n" + "\n".join(details))


def _render_distribution(summary: dict[str, Any]) -> None:
    st.subheader("Распределение классов")
    dist_col1, dist_col2, dist_col3 = st.columns(3)

    risk_df = pd.DataFrame(summary["risk_distribution"].items(), columns=["Риск", "Количество"])
    evac_df = pd.DataFrame(summary["evac_distribution"].items(), columns=["Эвакуация", "Количество"])
    anomaly_df = pd.DataFrame(summary.get("anomaly_distribution", {}).items(), columns=["Аномалия", "Количество"])

    with dist_col1:
        st.bar_chart(risk_df.set_index("Риск"))
        st.dataframe(risk_df, width="stretch", hide_index=True)

    with dist_col2:
        st.bar_chart(evac_df.set_index("Эвакуация"))
        st.dataframe(evac_df, width="stretch", hide_index=True)

    with dist_col3:
        if anomaly_df.empty:
            st.info("Аномалии не рассчитаны.")
        else:
            anomaly_df["Аномалия"] = anomaly_df["Аномалия"].map(
                lambda value: ANOMALY_TITLES.get(value, value)
            )
            st.bar_chart(anomaly_df.set_index("Аномалия"))
            st.dataframe(anomaly_df, width="stretch", hide_index=True)


def _render_score_profile(prediction: dict[str, Any]) -> None:
    score_df = _segment_score_dataframe(prediction)
    if score_df.empty:
        st.info("Сегментные ML-метрики отсутствуют.")
        return

    st.subheader("ML-профиль сегментов")
    st.line_chart(
        score_df.set_index("segment_key")[["risk_score", "risk_confidence", "evac_confidence", "anomaly_score"]],
        width="stretch",
        height=280,
    )

    chart_col1, chart_col2, chart_col3 = st.columns(3)
    severity_counts = (
        score_df["severity"]
        .map(lambda value: SEVERITY_TITLES.get(value, value))
        .value_counts()
        .rename_axis("Серьёзность")
        .reset_index(name="Количество")
    )
    anomaly_counts = (
        score_df["anomaly_level"]
        .map(lambda value: ANOMALY_TITLES.get(value, value))
        .value_counts()
        .rename_axis("Аномалия")
        .reset_index(name="Количество")
    )
    cluster_counts = (
        score_df["cluster_id_local"]
        .value_counts()
        .sort_index()
        .rename_axis("Кластер")
        .reset_index(name="Количество")
    )
    with chart_col1:
        st.bar_chart(severity_counts.set_index("Серьёзность"), width="stretch", height=220)
    with chart_col2:
        st.bar_chart(anomaly_counts.set_index("Аномалия"), width="stretch", height=220)
    with chart_col3:
        st.bar_chart(cluster_counts.set_index("Кластер"), width="stretch", height=220)


def _render_elevation_profile(routes: list[ParsedRoute]) -> None:
    profile_df = _elevation_profile_dataframe(routes)
    if profile_df.empty or profile_df["elevation_m"].notna().sum() < 2:
        st.info("Профиль высоты недоступен: в GPX не хватает данных по elevation.")
        return

    st.subheader("Профиль высоты")
    chart_df = profile_df.dropna(subset=["elevation_m"]).set_index("distance_km")[["elevation_m"]]
    st.area_chart(chart_df, width="stretch", height=260)


def _render_top_risk_segments(summary: dict[str, Any]) -> None:
    top_segments = summary.get("top_risk_segments", [])
    if not top_segments:
        st.info("Опасные сегменты не выделены.")
        return

    rows = []
    for segment in top_segments:
        rows.append(
            {
                "Маршрут": segment["route_name"],
                "Сегмент": segment["segment_index"],
                "Риск": RISK_TITLES.get(segment["risk_label"], segment["risk_label"]),
                "Эвакуация": EVAC_TITLES.get(segment["evac_label"], segment["evac_label"]),
                "Risk score": segment["risk_score"],
                "Серьёзность": SEVERITY_TITLES.get(segment.get("severity", "low"), segment.get("severity", "low")),
            }
        )
    st.subheader("Самые рискованные сегменты")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_top_anomaly_segments(summary: dict[str, Any]) -> None:
    top_segments = summary.get("top_anomaly_segments", [])
    if not top_segments:
        st.info("Аномальные сегменты не выделены.")
        return

    rows = []
    for segment in top_segments:
        rows.append(
            {
                "Маршрут": segment["route_name"],
                "Сегмент": segment["segment_index"],
                "Anomaly score": segment.get("anomaly_score"),
                "Уровень": ANOMALY_TITLES.get(
                    segment.get("anomaly_level", "normal"),
                    segment.get("anomaly_level", "normal"),
                ),
                "Риск": RISK_TITLES.get(segment.get("risk_label", "none"), segment.get("risk_label", "none")),
            }
        )
    st.subheader("Топ аномальных сегментов")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_feature_analysis(summary: dict[str, Any]) -> None:
    st.subheader("Факторный анализ моделей")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Risk: глобальная важность признаков**")
        risk_global = pd.DataFrame(summary.get("risk_top_features_global", []))
        if risk_global.empty:
            st.info("Данные по важности признаков риска отсутствуют.")
        else:
            risk_global = risk_global.rename(columns={"feature": "Признак", "weight": "Вес"})
            st.bar_chart(risk_global.set_index("Признак"), width="stretch", height=220)
            st.dataframe(risk_global, width="stretch", hide_index=True)

        st.markdown("**Risk: вклад признаков на текущем файле**")
        risk_driver = pd.DataFrame(summary.get("risk_top_drivers", []))
        if risk_driver.empty:
            st.info("Данные по вкладам признаков риска отсутствуют.")
        else:
            risk_driver = risk_driver.rename(
                columns={
                    "feature": "Признак",
                    "mean_driver_score": "Средний вклад",
                    "weight": "Вес",
                }
            )
            st.dataframe(risk_driver, width="stretch", hide_index=True)

    with col2:
        st.markdown("**Evac: глобальная важность признаков**")
        evac_global = pd.DataFrame(summary.get("evac_top_features_global", []))
        if evac_global.empty:
            st.info("Данные по важности признаков эвакуации отсутствуют.")
        else:
            evac_global = evac_global.rename(columns={"feature": "Признак", "weight": "Вес"})
            st.bar_chart(evac_global.set_index("Признак"), width="stretch", height=220)
            st.dataframe(evac_global, width="stretch", hide_index=True)

        st.markdown("**Evac: вклад признаков на текущем файле**")
        evac_driver = pd.DataFrame(summary.get("evac_top_drivers", []))
        if evac_driver.empty:
            st.info("Данные по вкладам признаков эвакуации отсутствуют.")
        else:
            evac_driver = evac_driver.rename(
                columns={
                    "feature": "Признак",
                    "mean_driver_score": "Средний вклад",
                    "weight": "Вес",
                }
            )
            st.dataframe(evac_driver, width="stretch", hide_index=True)


def _render_storage_info(prediction: dict[str, Any]) -> None:
    storage = prediction.get("storage")
    if not storage:
        return

    if storage.get("saved"):
        st.success(f"Результат сохранён в PostgreSQL. run_id={storage.get('run_id')}")
    elif storage.get("enabled"):
        st.warning(f"История inference недоступна: {storage.get('message', 'неизвестная ошибка')}")
    else:
        st.caption(storage.get("message", "История inference выключена."))


def _render_recent_runs(api_base: str) -> None:
    st.subheader("Последние прогоны из PostgreSQL")
    ok, payload = api_get(api_base, "/runs")
    if not ok:
        st.info("История прогонов недоступна для этого контура.")
        return

    rows = payload.get("runs", [])
    if not rows:
        st.info("В БД пока нет сохранённых прогонов.")
        return

    frame = pd.DataFrame(rows)
    frame = frame.rename(
        columns={
            "run_id": "Run ID",
            "created_at": "Время",
            "file_name": "Файл",
            "segment_size": "Размер сегмента",
            "routes_found": "Маршрутов",
            "segments_analyzed": "Сегментов",
            "worst_risk": "Худший риск",
            "worst_evac": "Худшая эвакуация",
            "max_risk_score": "Макс. score",
            "avg_risk_score": "Средний score",
            "max_anomaly_score": "Макс. anomaly",
            "avg_anomaly_score": "Средний anomaly",
            "high_risk_segments": "Высокорисковых сегментов",
            "elevated_anomaly_segments": "Аномальных сегментов",
            "critical_anomaly_segments": "Критичных аномалий",
        }
    )
    st.dataframe(frame, width="stretch", hide_index=True)


def _render_model_diagnostics(api_base: str) -> None:
    st.subheader("Диагностика моделей")
    ok, payload = api_get(api_base, "/models")
    if not ok:
        st.info("Диагностика моделей сейчас недоступна.")
        return

    for task_key, title in (("risk", "Модель риска"), ("evac", "Модель эвакуации")):
        item = payload.get(task_key, {})
        st.markdown(f"**{title}**")
        if not item.get("loaded"):
            st.warning("Артефакт не загружен.")
            continue

        diagnostics = item.get("diagnostics", {})
        meta = item.get("meta", {})
        cards = st.columns(4)
        cards[0].metric("Профиль признаков", diagnostics.get("feature_profile", "legacy"))
        cards[1].metric("F1 macro", _fmt_number(meta.get("best_f1_macro"), 3))
        cards[2].metric("Классов", len(diagnostics.get("class_labels", [])))
        cards[3].metric("Алгоритмов в отборе", len(meta.get("all_results", [])))

        top_features = diagnostics.get("top_features", [])
        if top_features:
            feature_df = pd.DataFrame(top_features).rename(columns={"feature": "Признак", "importance": "Важность"})
            st.bar_chart(feature_df.set_index("Признак"), width="stretch", height=240)
            st.dataframe(feature_df, width="stretch", hide_index=True)

        label_distribution = meta.get("label_distribution")
        if isinstance(label_distribution, dict) and label_distribution:
            dist_df = pd.DataFrame(
                [{"Класс": str(key), "Количество": int(value)} for key, value in label_distribution.items()]
            )
            st.dataframe(dist_df, width="stretch", hide_index=True)


def render_dashboard() -> None:
    st.set_page_config(page_title="Route Risk Analyzer", layout="wide", initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.04);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 14px;
            padding: 0.8rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Route Risk Analyzer")
    st.caption("Загрузка GPX, расчёт рисков по сегментам и визуализация маршрута на карте.")

    with st.sidebar:
        st.header("Параметры расчёта")
        api_base = st.text_input("Адрес API", value=DEFAULT_API_BASE)
        segment_size = st.slider("Размер сегмента", min_value=2, max_value=50, value=10)
        uploaded_file = st.file_uploader("Файл маршрута", type=["gpx"])
        run_prediction = st.button("Рассчитать риски", type="primary", disabled=uploaded_file is None)

    _show_status(api_base)

    parsed_routes: list[ParsedRoute] = []
    if uploaded_file is not None:
        try:
            parsed_routes = parse_gpx_bytes(uploaded_file.getvalue(), uploaded_file.name)
        except Exception as exc:
            st.error("Не удалось прочитать GPX-файл.")
            st.code(str(exc))
            return

        if not parsed_routes:
            st.warning("В GPX-файле не найдено ни одного маршрута или трека.")
            return

        _render_upload_overview(parsed_routes)
        _render_route_passport(parsed_routes)

    if run_prediction and uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        with st.spinner("Выполняется сегментация и inference..."):
            ok, payload = api_predict(api_base, uploaded_file.name, file_bytes, segment_size)
        if ok:
            st.session_state["dashboard_state"] = DashboardState(
                file_name=uploaded_file.name,
                file_bytes=file_bytes,
                prediction=payload,
                segment_size=segment_size,
            )
        else:
            st.error("Не удалось получить предсказание")
            st.code(pretty_json(payload) if isinstance(payload, (dict, list)) else str(payload))

    state = st.session_state.get("dashboard_state")
    if state is None:
        st.info("Загрузите GPX-файл и запустите расчёт рисков.")
        return

    routes = parse_gpx_bytes(state.file_bytes, state.file_name)
    prediction = state.prediction
    summary = prediction["summary"]
    _render_prediction_summary(state, routes)
    _show_legend()
    _render_storage_info(prediction)

    download_col1, download_col2 = st.columns(2)
    download_col1.download_button(
        "Скачать JSON-ответ",
        data=pretty_json(prediction),
        file_name=f"{state.file_name}.prediction.json",
        mime="application/json",
        width="stretch",
    )
    download_col2.download_button(
        "Скачать таблицу сегментов",
        data=_segments_dataframe(prediction).to_csv(index=False).encode("utf-8"),
        file_name=f"{state.file_name}.segments.csv",
        mime="text/csv",
        width="stretch",
    )

    tab_map, tab_segments, tab_ml, tab_history, tab_json = st.tabs(
        ["Карта", "Сегменты", "ML", "История", "Сырые данные"]
    )

    with tab_map:
        deck = _build_map(routes, prediction, state.segment_size)
        st.pydeck_chart(deck, width="stretch", height=620)
        _render_elevation_profile(routes)

    with tab_segments:
        _render_distribution(summary)
        _render_top_risk_segments(summary)
        _render_top_anomaly_segments(summary)
        st.subheader("Таблица сегментов")
        st.dataframe(_segments_dataframe(prediction), width="stretch", hide_index=True)

    with tab_ml:
        _render_ml_narrative(prediction)
        _render_score_profile(prediction)
        _render_feature_analysis(summary)
        _render_model_diagnostics(api_base)

    with tab_history:
        _render_recent_runs(api_base)

    with tab_json:
        st.code(pretty_json(prediction), language="json")

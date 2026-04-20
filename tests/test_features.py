"""
Тесты модуля извлечения признаков из GPX-треков.
Проверяем геометрические расчёты и корректность парсинга.
"""

import pytest
from src.services.route_prediction import (
    RoutePoint,
    _compute_segment_features,
    haversine_m,
    parse_gpx_bytes,
)


# ---------------------------------------------------------------------------
# haversine_m
# ---------------------------------------------------------------------------

def test_haversine_known_distance():
    # Москва → точка ~1.3 км на восток
    dist = haversine_m(55.75, 37.61, 55.76, 37.62)
    assert 1200 < dist < 1500


def test_haversine_zero_distance():
    assert haversine_m(55.75, 37.61, 55.75, 37.61) == pytest.approx(0.0, abs=1e-6)


def test_haversine_symmetry():
    d1 = haversine_m(55.75, 37.61, 48.85, 2.35)
    d2 = haversine_m(48.85, 2.35, 55.75, 37.61)
    assert abs(d1 - d2) < 1.0


def test_haversine_moscow_paris():
    # Москва → Париж ≈ 2485 км
    dist = haversine_m(55.7558, 37.6173, 48.8566, 2.3522)
    assert 2_400_000 < dist < 2_600_000


# ---------------------------------------------------------------------------
# _compute_segment_features
# ---------------------------------------------------------------------------

def _make_points(n: int, lat_step: float = 0.001) -> list[RoutePoint]:
    return [
        RoutePoint(seq=i + 1, lat=55.75 + i * lat_step, lon=37.61, ele=100.0 + i * 5, time=None)
        for i in range(n)
    ]


def test_segment_features_basic():
    points = _make_points(5)
    f = _compute_segment_features(points)
    assert f["distance_m"] > 0
    assert f["points"] == 5
    assert f["elev_gain_m"] > 0      # высота растёт
    assert f["elev_loss_m"] == 0.0   # потерь нет
    assert f["slope"] is not None


def test_segment_features_distance_reasonable():
    # 10 точек с шагом ~111 м по широте
    points = _make_points(10, lat_step=0.001)
    f = _compute_segment_features(points)
    # расстояние ~1 км (haversine от первой до последней)
    assert 900 < f["distance_m"] < 1300


def test_segment_features_no_elevation():
    points = [RoutePoint(seq=i, lat=55.75 + i * 0.001, lon=37.61, ele=None, time=None) for i in range(3)]
    f = _compute_segment_features(points)
    assert f["elev_min_m"] is None
    assert f["elev_max_m"] is None
    assert f["slope"] is None


def test_segment_features_requires_two_points():
    with pytest.raises(ValueError):
        _compute_segment_features(_make_points(1))


# ---------------------------------------------------------------------------
# parse_gpx_bytes
# ---------------------------------------------------------------------------

MINIMAL_GPX = b"""<?xml version="1.0"?>
<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><name>Test Route</name><trkseg>
    <trkpt lat="55.75" lon="37.61"><ele>100</ele></trkpt>
    <trkpt lat="55.76" lon="37.62"><ele>110</ele></trkpt>
    <trkpt lat="55.77" lon="37.63"><ele>120</ele></trkpt>
  </trkseg></trk>
</gpx>"""


def test_parse_gpx_basic():
    routes = parse_gpx_bytes(MINIMAL_GPX, "test.gpx")
    assert len(routes) == 1
    assert routes[0].name == "Test Route"
    assert len(routes[0].points) == 3


def test_parse_gpx_coordinates():
    routes = parse_gpx_bytes(MINIMAL_GPX, "test.gpx")
    first = routes[0].points[0]
    assert first.lat == pytest.approx(55.75)
    assert first.lon == pytest.approx(37.61)
    assert first.ele == pytest.approx(100.0)


def test_parse_gpx_empty_returns_empty():
    routes = parse_gpx_bytes(b"""<?xml version="1.0"?>
    <gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"></gpx>""", "empty.gpx")
    assert routes == []


def test_parse_gpx_multiple_tracks():
    gpx = b"""<?xml version="1.0"?>
    <gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
      <trk><name>Track 1</name><trkseg>
        <trkpt lat="55.0" lon="37.0"><ele>100</ele></trkpt>
        <trkpt lat="55.1" lon="37.1"><ele>110</ele></trkpt>
      </trkseg></trk>
      <trk><name>Track 2</name><trkseg>
        <trkpt lat="56.0" lon="38.0"><ele>200</ele></trkpt>
        <trkpt lat="56.1" lon="38.1"><ele>210</ele></trkpt>
      </trkseg></trk>
    </gpx>"""
    routes = parse_gpx_bytes(gpx, "multi.gpx")
    assert len(routes) == 2
    assert routes[0].name == "Track 1"
    assert routes[1].name == "Track 2"

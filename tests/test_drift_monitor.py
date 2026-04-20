"""
Тесты мониторинга дрейфа данных.
Проверяем что детектор правильно находит аномальные распределения.
"""

import pandas as pd
import numpy as np
import pytest
from src.services.drift_monitor import check_drift, extract_feature_stats


def _make_stats(mean: float, std: float, n: int = 1000) -> dict:
    data = pd.Series(np.random.normal(mean, std, n))
    return {
        "mean": float(data.mean()),
        "std": float(data.std()),
        "p5": float(data.quantile(0.05)),
        "p95": float(data.quantile(0.95)),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Нет дрейфа — батч из того же распределения
# ---------------------------------------------------------------------------

def test_no_drift_same_distribution():
    np.random.seed(42)
    training_stats = {"distance_m": _make_stats(500.0, 50.0)}
    batch = pd.DataFrame({"distance_m": np.random.normal(500.0, 50.0, 30)})
    result = check_drift(batch, training_stats)
    assert result["checked"] is True
    assert result["drifted"] is False
    assert result["n_flagged"] == 0


# ---------------------------------------------------------------------------
# Явный дрейф — среднее сдвинуто на 10 std
# ---------------------------------------------------------------------------

def test_drift_detected_shifted_mean():
    np.random.seed(0)
    training_stats = {"distance_m": _make_stats(500.0, 50.0)}
    # батч со средним 1000 — сдвиг на 10 std
    batch = pd.DataFrame({"distance_m": np.random.normal(1000.0, 50.0, 30)})
    result = check_drift(batch, training_stats)
    assert result["drifted"] is True
    assert result["n_flagged"] == 1
    assert result["flagged_features"][0]["feature"] == "distance_m"
    assert result["flagged_features"][0]["z_score"] > 2.5


# ---------------------------------------------------------------------------
# Пустая статистика — не падает, возвращает checked=False
# ---------------------------------------------------------------------------

def test_no_stats_returns_unchecked():
    batch = pd.DataFrame({"distance_m": [100.0, 200.0]})
    result = check_drift(batch, {})
    assert result["checked"] is False


# ---------------------------------------------------------------------------
# Колонки из батча не совпадают со статистикой — игнорируем
# ---------------------------------------------------------------------------

def test_missing_feature_column_ignored():
    np.random.seed(1)
    training_stats = {"slope": _make_stats(0.05, 0.01)}
    # батч не содержит колонку slope
    batch = pd.DataFrame({"distance_m": [500.0, 600.0]})
    result = check_drift(batch, training_stats)
    assert result["n_flagged"] == 0


# ---------------------------------------------------------------------------
# extract_feature_stats — проверяем корректность расчёта
# ---------------------------------------------------------------------------

def test_extract_feature_stats_basic():
    np.random.seed(7)
    X = pd.DataFrame({
        "distance_m": np.random.normal(500, 50, 100),
        "slope": np.random.normal(0.05, 0.01, 100),
    })
    stats = extract_feature_stats(X, ["distance_m", "slope"])
    assert "distance_m" in stats
    assert "slope" in stats
    assert abs(stats["distance_m"]["mean"] - 500) < 20
    assert stats["distance_m"]["p5"] < stats["distance_m"]["p95"]
    assert stats["distance_m"]["n"] == 100


def test_extract_feature_stats_missing_col_skipped():
    X = pd.DataFrame({"distance_m": [100.0, 200.0, 300.0]})
    stats = extract_feature_stats(X, ["distance_m", "nonexistent"])
    assert "distance_m" in stats
    assert "nonexistent" not in stats

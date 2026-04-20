from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Any


# Порог z-score: если среднее входного батча отклоняется
# от обучающей выборки больше чем на Z стандартных отклонений — дрейф
DEFAULT_Z_THRESHOLD = 2.5

# Порог выброса: доля значений батча за пределами [p5, p95] обучающей выборки
DEFAULT_OOD_THRESHOLD = 0.30


def check_drift(
    features: pd.DataFrame,
    training_stats: dict[str, Any],
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    ood_threshold: float = DEFAULT_OOD_THRESHOLD,
) -> dict[str, Any]:
    """
    Сравниваем статистики входного батча с сохранёнными при обучении.

    Два критерия дрейфа:
    1. Z-score среднего: |mean_batch - mean_train| / std_train > z_threshold
    2. OOD-доля: процент значений батча за пределами [p5, p95] > ood_threshold
    """
    if not training_stats:
        return {"checked": False, "reason": "нет статистики обучающей выборки в метаданных модели"}

    flagged: list[dict[str, Any]] = []

    for col, stats in training_stats.items():
        if col not in features.columns:
            continue

        col_data = pd.to_numeric(features[col], errors="coerce").dropna()
        if len(col_data) < 2:
            continue

        train_mean = float(stats.get("mean", 0))
        train_std = float(stats.get("std", 0))
        train_p5 = float(stats.get("p5", train_mean - 3 * train_std))
        train_p95 = float(stats.get("p95", train_mean + 3 * train_std))

        if train_std < 1e-9:
            continue

        batch_mean = float(col_data.mean())
        z = abs(batch_mean - train_mean) / train_std

        # Доля значений батча за пределами обучающего диапазона [p5, p95]
        ood_ratio = float(((col_data < train_p5) | (col_data > train_p95)).mean())

        if z > z_threshold or ood_ratio > ood_threshold:
            flagged.append({
                "feature": col,
                "batch_mean": round(batch_mean, 4),
                "train_mean": round(train_mean, 4),
                "train_std": round(train_std, 4),
                "z_score": round(z, 2),
                "ood_ratio": round(ood_ratio, 3),
                "reason": _drift_reason(z, ood_ratio, z_threshold, ood_threshold),
            })

    flagged.sort(key=lambda x: x["z_score"], reverse=True)

    return {
        "checked": True,
        "drifted": len(flagged) > 0,
        "n_features_checked": len(training_stats),
        "n_flagged": len(flagged),
        "flagged_features": flagged,
    }


def _drift_reason(z: float, ood_ratio: float, z_thr: float, ood_thr: float) -> str:
    reasons = []
    if z > z_thr:
        reasons.append(f"z-score среднего={z:.2f} > {z_thr}")
    if ood_ratio > ood_thr:
        reasons.append(f"OOD-доля={ood_ratio:.1%} > {ood_thr:.0%}")
    return "; ".join(reasons)


def extract_feature_stats(X: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Считаем статистику обучающей выборки для последующего drift-мониторинга."""
    stats: dict[str, Any] = {}
    for col in feature_cols:
        if col not in X.columns:
            continue
        col_data = pd.to_numeric(X[col], errors="coerce").dropna()
        if len(col_data) < 2:
            continue
        stats[col] = {
            "mean": round(float(col_data.mean()), 6),
            "std": round(float(col_data.std()), 6),
            "p5": round(float(col_data.quantile(0.05)), 6),
            "p95": round(float(col_data.quantile(0.95)), 6),
            "n": int(len(col_data)),
        }
    return stats

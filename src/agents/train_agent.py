from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import joblib
except Exception as e:
    raise RuntimeError("joblib is required. Install it via requirements.txt") from e

from src.common.db import DBConfig, get_connection, set_search_path, test_connection
from src.services.drift_monitor import extract_feature_stats


# ---------------------------------------------------------------------------
# Вспомогательные утилиты
# ---------------------------------------------------------------------------

def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def to_dict(x: Any) -> Dict[str, Any]:
    # JSONB из PostgreSQL может прийти как dict или как str — обрабатываем оба случая
    if x is None:
        return {}
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return {}
    return {}


def safe_get(d: Dict[str, Any], key: str, default: Any = np.nan) -> Any:
    try:
        return d.get(key, default)
    except Exception:
        return default


def ctx_get(d: Dict[str, Any], key: str, default: Any = np.nan) -> Any:
    ctx = d.get("ctx", {}) if isinstance(d.get("ctx", {}), dict) else {}
    return ctx.get(key, default)


# Признаки, доступные при онлайн-инференсе из GPX-геометрии
CORE_FEATURE_COLS = [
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

# Контекстные признаки (требуют внешних источников данных)
CONTEXT_FEATURE_COLS = [
    "temp_c",
    "nearby_waterway_total",
    "nearby_highway_total",
    "nearby_natural_total",
    "nearby_landuse_total",
    "nearby_building_total",
    "cluster_id",
]


# ---------------------------------------------------------------------------
# Работа с таблицей model_runs — гибкий INSERT под любую схему БД
# ---------------------------------------------------------------------------

def _get_table_columns(cfg: DBConfig, table_name: str) -> List[Dict[str, Any]]:
    sql = text(
        """
        SELECT column_name, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema = :schema
          AND table_name = :table
        ORDER BY ordinal_position;
        """
    )
    with get_connection() as conn:
        set_search_path(conn)
        rows = conn.execute(sql, {"schema": cfg.schema, "table": table_name}).mappings().all()
    return [dict(r) for r in rows]


def _build_flexible_insert(cfg: DBConfig, task: str, algo: str, metrics: Dict[str, Any], params: Dict[str, Any], artifacts: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    # Строим INSERT, адаптируясь к существующей схеме — не ломаем старые БД
    cols = _get_table_columns(cfg, "model_runs")
    colnames = [c["column_name"] for c in cols]

    ts = _now_utc().strftime("%Y%m%d_%H%M%S")
    run_tag = f"{task}_{algo}_{ts}"

    payload: Dict[str, Any] = {
        "task": task,
        "algorithm": algo,
        "metrics": json.dumps(metrics, ensure_ascii=False),
        "params": json.dumps(params, ensure_ascii=False),
        "artifacts": json.dumps(artifacts, ensure_ascii=False),
        "created_at": _now_utc().isoformat(),
        "run_tag": run_tag,
        "run_name": run_tag,
        "run_version": "1",
        "task_type": "classification",
        "target_name": task,
    }

    required = []
    for c in cols:
        name = c["column_name"]
        if name == "model_run_id":
            continue
        is_nullable = (c.get("is_nullable") or "YES")
        default = c.get("column_default")
        if is_nullable == "NO" and default is None:
            required.append(name)

    insert_cols = [name for name in colnames if name in payload and name != "model_run_id"]

    for req in required:
        if req in payload and req not in insert_cols:
            insert_cols.append(req)

    cols_sql = ", ".join(f'"{c}"' for c in insert_cols)
    vals_sql_parts = []
    for c in insert_cols:
        if c in ("metrics", "params", "artifacts"):
            vals_sql_parts.append(f"CAST(:{c} AS jsonb)")
        elif c == "created_at":
            vals_sql_parts.append(f"CAST(:{c} AS timestamptz)")
        else:
            vals_sql_parts.append(f":{c}")

    vals_sql = ", ".join(vals_sql_parts)

    sql = text(
        f"""
        INSERT INTO \"{cfg.schema}\".\"model_runs\" ({cols_sql})
        VALUES ({vals_sql})
        RETURNING model_run_id;
        """
    )

    exec_params = {k: v for k, v in payload.items() if k in insert_cols}

    missing_required = [r for r in required if r not in exec_params]
    if missing_required:
        raise RuntimeError(
            "model_runs has required columns without defaults that the agent cannot fill: "
            + ", ".join(missing_required)
        )

    return sql, exec_params


def ensure_tables(cfg: DBConfig) -> None:
    # CREATE TABLE IF NOT EXISTS — безопасно на уже существующей БД
    create_model_runs = f"""
    CREATE TABLE IF NOT EXISTS "{cfg.schema}"."model_runs" (
        model_run_id   BIGSERIAL PRIMARY KEY,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        task           TEXT NOT NULL,
        algorithm      TEXT NOT NULL,
        task_type      TEXT,
        target_name    TEXT,
        run_tag        TEXT,
        metrics        JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        params         JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        artifacts      JSONB NOT NULL DEFAULT '{{}}'::jsonb
    );
    """

    create_segment_predictions = f"""
    CREATE TABLE IF NOT EXISTS "{cfg.schema}"."segment_predictions" (
        pred_id        BIGSERIAL PRIMARY KEY,
        model_run_id   BIGINT NOT NULL REFERENCES "{cfg.schema}"."model_runs"(model_run_id) ON DELETE CASCADE,
        segment_id     BIGINT NOT NULL,
        y_true         TEXT NULL,
        y_pred         TEXT NOT NULL,
        y_proba        JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """

    # ADD COLUMN IF NOT EXISTS — мигрируем старые таблицы без пересоздания
    alter_model_runs = f"""
    ALTER TABLE "{cfg.schema}"."model_runs"
        ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        ADD COLUMN IF NOT EXISTS task TEXT,
        ADD COLUMN IF NOT EXISTS algorithm TEXT,
        ADD COLUMN IF NOT EXISTS task_type TEXT,
        ADD COLUMN IF NOT EXISTS target_name TEXT,
        ADD COLUMN IF NOT EXISTS metrics JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        ADD COLUMN IF NOT EXISTS params JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        ADD COLUMN IF NOT EXISTS artifacts JSONB NOT NULL DEFAULT '{{}}'::jsonb;
    """

    alter_model_runs_extra = f"""
    ALTER TABLE \"{cfg.schema}\".\"model_runs\"
        ADD COLUMN IF NOT EXISTS run_tag TEXT;

    DO $$
    BEGIN
        IF EXISTS (
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = '{cfg.schema}'
              AND table_name = 'model_runs'
              AND column_name = 'run_tag'
              AND column_default IS NULL
        ) THEN
            EXECUTE 'ALTER TABLE "{cfg.schema}"."model_runs" ALTER COLUMN run_tag SET DEFAULT ''manual''';
        END IF;
    END $$;
    """

    with get_connection() as conn:
        set_search_path(conn)
        conn.execute(text(create_model_runs))
        conn.execute(text(create_segment_predictions))
        conn.execute(text(alter_model_runs))
        conn.execute(text(alter_model_runs_extra))
        conn.commit()


def read_df(sql: str, params: Optional[dict] = None) -> pd.DataFrame:
    with get_connection() as conn:
        cfg = DBConfig.from_env()
        set_search_path(conn)
        return pd.read_sql(text(sql), conn, params=params)


# ---------------------------------------------------------------------------
# Сигнатура датасета — определяем нужно ли переобучение
# ---------------------------------------------------------------------------

def get_current_data_signature(limit: Optional[int] = None) -> Dict[str, int]:
    sql = text(
        """
        SELECT
          COUNT(*)::bigint AS row_count,
          COALESCE(MAX(segment_id), 0)::bigint AS max_segment_id
        FROM segment_labels
        WHERE risk_label IS NOT NULL
          AND evac_label IS NOT NULL;
        """
    )
    with get_connection() as conn:
        set_search_path(conn)
        row = conn.execute(sql).mappings().one()
    return {"row_count": int(row["row_count"]), "max_segment_id": int(row["max_segment_id"])}


def _table_has_column(cfg: DBConfig, table: str, column: str) -> bool:
    cols = _get_table_columns(cfg, table)
    return any(c.get("column_name") == column for c in cols)


def _parse_json_like(x: Any) -> Dict[str, Any]:
    if x is None:
        return {}
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return {}
    return {}


def get_last_run_for_task(cfg: DBConfig, task: str) -> Optional[Dict[str, Any]]:
    # Поддерживаем оба варианта схемы: колонка task или target_name
    has_task = _table_has_column(cfg, "model_runs", "task")
    has_target = _table_has_column(cfg, "model_runs", "target_name")

    if not has_task and not has_target:
        return None

    where_col = "task" if has_task else "target_name"

    sql = text(
        f"""
        SELECT model_run_id, created_at, algorithm, metrics, params, artifacts
        FROM \"{cfg.schema}\".\"model_runs\"
        WHERE {where_col} = :task
        ORDER BY created_at DESC, model_run_id DESC
        LIMIT 1;
        """
    )

    with get_connection() as conn:
        set_search_path(conn)
        row = conn.execute(sql, {"task": task}).mappings().first()

    if row is None:
        return None

    out = dict(row)
    out["metrics_dict"] = _parse_json_like(out.get("metrics"))
    out["params_dict"] = _parse_json_like(out.get("params"))
    out["artifacts_dict"] = _parse_json_like(out.get("artifacts"))
    return out


# ---------------------------------------------------------------------------
# Загрузка датасета из PostgreSQL
# ---------------------------------------------------------------------------

def load_labeled_segments(limit: Optional[int] = None) -> pd.DataFrame:
    sql = """
    SELECT
      segment_id,
      track_id,
      segment_index,
      cluster_id,
      risk_label,
      evac_label,
      features
    FROM segment_labels
    WHERE risk_label IS NOT NULL
      AND evac_label IS NOT NULL
    ORDER BY segment_id
    """
    if limit is not None:
        sql += " LIMIT :limit"
        df = read_df(sql, {"limit": int(limit)})
    else:
        df = read_df(sql)

    return df


def build_dataset(df: pd.DataFrame, feature_profile: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    df = df.copy()
    df["features_dict"] = df["features"].apply(to_dict)

    df["distance_m"] = df["features_dict"].apply(lambda d: safe_get(d, "distance_m"))
    df["duration_s"] = df["features_dict"].apply(lambda d: safe_get(d, "duration_s"))
    df["avg_speed_mps"] = df["features_dict"].apply(lambda d: safe_get(d, "avg_speed_mps"))
    df["elev_gain_m"] = df["features_dict"].apply(lambda d: safe_get(d, "elev_gain_m"))
    df["elev_loss_m"] = df["features_dict"].apply(lambda d: safe_get(d, "elev_loss_m"))
    df["elev_min_m"] = df["features_dict"].apply(lambda d: safe_get(d, "elev_min_m"))
    df["elev_max_m"] = df["features_dict"].apply(lambda d: safe_get(d, "elev_max_m"))
    df["slope"] = df["features_dict"].apply(lambda d: safe_get(d, "slope"))
    df["points"] = df["features_dict"].apply(lambda d: safe_get(d, "points"))

    df["temp_c"] = df["features_dict"].apply(lambda d: ctx_get(d, "temp_c"))
    df["nearby_waterway_total"] = df["features_dict"].apply(lambda d: ctx_get(d, "nearby_waterway_total", 0.0))
    df["nearby_highway_total"] = df["features_dict"].apply(lambda d: ctx_get(d, "nearby_highway_total", 0.0))
    df["nearby_natural_total"] = df["features_dict"].apply(lambda d: ctx_get(d, "nearby_natural_total", 0.0))
    df["nearby_landuse_total"] = df["features_dict"].apply(lambda d: ctx_get(d, "nearby_landuse_total", 0.0))
    df["nearby_building_total"] = df["features_dict"].apply(lambda d: ctx_get(d, "nearby_building_total", 0.0))

    feature_cols = list(CORE_FEATURE_COLS)
    if feature_profile == "full":
        feature_cols.extend(CONTEXT_FEATURE_COLS)

    X = df[feature_cols].copy()
    y_risk = df["risk_label"].astype(str)
    y_evac = df["evac_label"].astype(str)
    return X, y_risk, y_evac, feature_cols


# ---------------------------------------------------------------------------
# Обучение и отбор лучшей модели
# ---------------------------------------------------------------------------

def make_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[("num", numeric_pipe, feature_cols)],
        remainder="drop",
    )


def candidate_models(random_state: int) -> List[Tuple[str, Any]]:
    return [
        (
            "logreg",
            LogisticRegression(
                max_iter=2000,
                n_jobs=None,
                class_weight="balanced",
                solver="lbfgs",
                multi_class="auto",
                random_state=random_state,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=300,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
        (
            "hist_gboost",
            HistGradientBoostingClassifier(
                max_iter=300,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    ]


def train_and_select(
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: List[str],
    random_state: int,
    test_size: float,
    verbose: bool,
) -> Tuple[str, Pipeline, Dict[str, Any]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    pre = make_preprocessor(feature_cols)
    # CV только на train-части — test остаётся честно held-out
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    can_stratify = y.nunique() > 1

    results: List[Dict[str, Any]] = []
    best_name = ""
    best_pipe: Optional[Pipeline] = None
    best_f1 = -1.0

    for name, model in candidate_models(random_state=random_state):
        pipe = Pipeline(steps=[("pre", pre), ("model", model)])

        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_s = time.time() - t0

        y_pred = pipe.predict(X_test)
        f1m = float(f1_score(y_test, y_pred, average="macro")) if y_test.nunique() > 1 else 0.0
        labels = [str(label) for label in sorted(y.astype(str).unique())]
        report = classification_report(y_test, y_pred, digits=4, output_dict=True, zero_division=0)
        conf = confusion_matrix(y_test, y_pred, labels=labels)

        cv_scores: List[float] = []
        cv_f1_mean: Optional[float] = None
        cv_f1_std: Optional[float] = None
        if can_stratify:
            raw = cross_val_score(
                pipe, X_train, y_train,
                cv=cv, scoring="f1_macro", n_jobs=-1, error_score=0.0,
            )
            cv_scores = [round(float(s), 4) for s in raw.tolist()]
            cv_f1_mean = round(float(raw.mean()), 4)
            cv_f1_std = round(float(raw.std()), 4)

        rec = {
            "algorithm": name,
            "f1_macro": f1m,
            "cv_f1_mean": cv_f1_mean,
            "cv_f1_std": cv_f1_std,
            "cv_f1_scores": cv_scores,
            "train_seconds": float(train_s),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "labels": labels,
            "classification_report": report,
            "confusion_matrix": conf.tolist(),
        }
        results.append(rec)

        if verbose:
            _print_header(f"Модель: {name}")
            print(f"Время обучения: {train_s:.3f}с")
            print(f"F1_macro (held-out): {f1m:.4f}")
            if cv_f1_mean is not None:
                print(f"CV F1_macro: {cv_f1_mean:.4f} ± {cv_f1_std:.4f}  {cv_scores}")
            print(classification_report(y_test, y_pred, digits=4))

        if f1m > best_f1:
            best_f1 = f1m
            best_name = name
            best_pipe = pipe

    if best_pipe is None:
        raise RuntimeError("Ни одна модель не была обучена")

    best_rec = next((r for r in results if r["algorithm"] == best_name), {})
    meta = {
        "best_f1_macro": best_f1,
        "best_cv_f1_mean": best_rec.get("cv_f1_mean"),
        "best_cv_f1_std": best_rec.get("cv_f1_std"),
        "best_cv_f1_scores": best_rec.get("cv_f1_scores", []),
        "selected_algorithm": best_name,
        "all_results": results,
        "label_distribution": y.value_counts().to_dict(),
        "feature_cols": feature_cols,
        "n_rows": int(len(X)),
        "class_labels": [str(label) for label in sorted(y.astype(str).unique())],
        # Статистика обучающей выборки — нужна для мониторинга дрейфа при инференсе
        "feature_stats": extract_feature_stats(X_train, feature_cols),
    }

    return best_name, best_pipe, meta


def save_artifacts(
    models_dir: Path,
    task: str,
    algo: str,
    pipeline: Pipeline,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)

    ts = _now_utc().strftime("%Y%m%d_%H%M%S")
    model_path = models_dir / f"{task}_{algo}_{ts}.joblib"
    meta_path = models_dir / f"{task}_{algo}_{ts}.json"

    joblib.dump(pipeline, model_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "meta_path": str(meta_path),
        "created_at": _now_utc().isoformat(),
    }


def insert_model_run(cfg: DBConfig, task: str, algo: str, metrics: Dict[str, Any], params: Dict[str, Any], artifacts: Dict[str, Any]) -> int:
    sql, exec_params = _build_flexible_insert(
        cfg=cfg,
        task=task,
        algo=algo,
        metrics=metrics,
        params=params,
        artifacts=artifacts,
    )

    with get_connection() as conn:
        set_search_path(conn)
        res = conn.execute(sql, exec_params)
        model_run_id = int(res.scalar_one())
        conn.commit()
    return model_run_id


def save_predictions_to_db(cfg: DBConfig, model_run_id: int, segment_ids: np.ndarray, y_true: Optional[pd.Series], y_pred: np.ndarray, y_proba: Optional[np.ndarray], classes_: Optional[np.ndarray]) -> int:
    insert_sql = text(
        f"""
        INSERT INTO "{cfg.schema}"."segment_predictions" (model_run_id, segment_id, y_true, y_pred, y_proba)
        VALUES (:model_run_id, :segment_id, :y_true, :y_pred, CAST(:y_proba AS jsonb));
        """
    )

    rows = 0
    with get_connection() as conn:
        set_search_path(conn)
        for i in range(len(segment_ids)):
            proba_obj: Dict[str, float] = {}
            if y_proba is not None and classes_ is not None:
                proba_obj = {str(classes_[j]): float(y_proba[i, j]) for j in range(len(classes_))}

            conn.execute(
                insert_sql,
                {
                    "model_run_id": int(model_run_id),
                    "segment_id": int(segment_ids[i]),
                    "y_true": str(y_true.iloc[i]) if y_true is not None else None,
                    "y_pred": str(y_pred[i]),
                    "y_proba": json.dumps(proba_obj, ensure_ascii=False),
                },
            )
            rows += 1
        conn.commit()
    return rows


# ---------------------------------------------------------------------------
# Основной цикл агента
# ---------------------------------------------------------------------------

def run_once(args: argparse.Namespace) -> None:
    _print_header("Запуск агента обучения")

    test_connection(verbose=True)
    cfg = DBConfig.from_env()
    print(f"Схема БД: {cfg.schema}")

    if args.ensure_tables:
        ensure_tables(cfg)

    _print_header("Шаг 1. Загрузка размеченных сегментов")
    df = load_labeled_segments(limit=args.limit)
    print(f"Загружено строк: {len(df)}")
    if df.empty:
        print("Нет размеченных данных в segment_labels. Останавливаемся.")
        return

    data_sig = get_current_data_signature(limit=args.limit)
    print(f"Сигнатура датасета: строк={data_sig['row_count']}, max_segment_id={data_sig['max_segment_id']}")

    _print_header("Шаг 2. Построение датасета")
    X, y_risk, y_evac, feature_cols = build_dataset(df, feature_profile=args.feature_profile)
    print(f"Форма X: {X.shape}")
    print(f"Профиль признаков: {args.feature_profile}")
    print(f"Признаки: {feature_cols}")
    print("Пропуски по признакам:")
    print(X.isna().sum().to_string())
    print("Распределение меток (risk):")
    print(y_risk.value_counts().to_string())
    print("Распределение меток (evac):")
    print(y_evac.value_counts().to_string())

    tasks: List[Tuple[str, pd.Series]] = []
    if args.task in ("risk", "both"):
        tasks.append(("risk", y_risk))
    if args.task in ("evac", "both"):
        tasks.append(("evac", y_evac))

    models_dir = Path(args.models_dir)

    for task_name, y in tasks:
        last = get_last_run_for_task(cfg, task_name)
        last_sig = None
        last_best_f1 = None
        if last is not None:
            last_sig = (last.get("params_dict") or {}).get("data_signature")
            try:
                last_best_f1 = float((last.get("metrics_dict") or {}).get("best_f1_macro"))
            except Exception:
                last_best_f1 = None

        if (not args.force) and last_sig == data_sig:
            _print_header(f"Шаг 3. Обучение моделей: {task_name}")
            print("Пропускаем: данные не изменились с последнего запуска.")
            if last is not None:
                print(f"model_run_id={last.get('model_run_id')} | algo={last.get('algorithm')} | best_f1_macro={last_best_f1}")
            continue

        _print_header(f"Шаг 3. Обучение моделей: {task_name}")

        best_algo, best_pipe, meta = train_and_select(
            X=X,
            y=y,
            feature_cols=feature_cols,
            random_state=args.random_state,
            test_size=args.test_size,
            verbose=args.verbose,
        )

        print("Итоги по всем алгоритмам:")
        for r in meta["all_results"]:
            print(f"  {r['algorithm']}: f1_macro={r['f1_macro']:.4f}, обучение={r['train_seconds']:.3f}с")

        print(f"Лучший алгоритм: {best_algo}")
        print(f"Лучший F1_macro: {meta['best_f1_macro']:.4f}")

        improved = True
        if last_best_f1 is not None:
            improved = (meta["best_f1_macro"] - last_best_f1) >= float(args.min_improve)

        if not improved:
            _print_header("Шаг 4. Сохранение артефактов")
            print(
                f"Нет улучшения относительно предыдущей модели. "
                f"Предыдущий F1={last_best_f1:.4f} | Новый F1={meta['best_f1_macro']:.4f} | min_improve={args.min_improve}"
            )
            print("Предыдущая модель остаётся. Ничего не сохранено.")
            continue

        _print_header("Шаг 4. Сохранение артефактов")
        artifacts = save_artifacts(
            models_dir=models_dir,
            task=task_name,
            algo=best_algo,
            pipeline=best_pipe,
            meta=meta,
        )
        print("Сохранено:")
        print(json.dumps(artifacts, ensure_ascii=False, indent=2))

        _print_header("Шаг 5. Запись в БД")
        params = {
            "task": task_name,
            "test_size": args.test_size,
            "random_state": args.random_state,
            "feature_cols": feature_cols,
            "feature_profile": args.feature_profile,
            "limit": args.limit,
            "data_signature": data_sig,
            "min_improve": float(args.min_improve),
        }
        metrics = {
            "best_f1_macro": meta["best_f1_macro"],
            "all_results": meta["all_results"],
            "label_distribution": meta["label_distribution"],
            "previous_best_f1_macro": last_best_f1,
        }

        model_run_id = insert_model_run(
            cfg=cfg,
            task=task_name,
            algo=best_algo,
            metrics=metrics,
            params=params,
            artifacts=artifacts,
        )
        print(f"Запись в model_runs создана. model_run_id={model_run_id}")

        if args.save_predictions:
            _print_header("Шаг 6. Сохранение предсказаний (опционально)")
            y_pred_all = best_pipe.predict(X)

            y_proba_all = None
            classes_ = None
            model = best_pipe.named_steps.get("model")
            if hasattr(model, "predict_proba"):
                try:
                    y_proba_all = best_pipe.predict_proba(X)
                    classes_ = getattr(model, "classes_", None)
                except Exception:
                    y_proba_all = None
                    classes_ = None

            rows = save_predictions_to_db(
                cfg=cfg,
                model_run_id=model_run_id,
                segment_ids=df["segment_id"].to_numpy(),
                y_true=y,
                y_pred=y_pred_all,
                y_proba=y_proba_all,
                classes_=classes_,
            )
            print(f"Вставлено строк в segment_predictions: {rows}")

    _print_header("Агент обучения завершил работу")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Агент обучения моделей risk/evac")

    p.add_argument("--task", choices=["risk", "evac", "both"], default="both")
    p.add_argument("--models-dir", default=str(Path("models")))
    p.add_argument("--feature-profile", choices=["runtime", "full"], default="runtime")
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--force", action="store_true", help="Переобучить даже если данные не изменились")
    p.add_argument("--min-improve", type=float, default=0.0005, help="Минимальный прирост F1 для замены модели")
    p.add_argument("--limit", type=int, default=None, help="Ограничить выборку (для отладки)")
    p.add_argument("--save-predictions", action="store_true", help="Сохранить предсказания в segment_predictions")
    p.add_argument("--ensure-tables", action="store_true", help="Создать/мигрировать таблицы model_runs и segment_predictions")
    p.add_argument("--verbose", action="store_true", help="Подробный вывод по каждому алгоритму")
    p.add_argument("--loop-minutes", type=int, default=0, help="Запускать в цикле каждые N минут")

    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    if args.loop_minutes and args.loop_minutes > 0:
        _print_header("Режим непрерывного обучения")
        print(f"Интервал: {args.loop_minutes} минут")
        while True:
            try:
                run_once(args)
            except KeyboardInterrupt:
                print("Остановлено пользователем.")
                return
            except Exception as e:
                print("Ошибка в цикле агента:")
                print(str(e))

            sleep_s = int(args.loop_minutes * 60)
            print(f"Ожидание {sleep_s} секунд до следующего запуска...")
            time.sleep(sleep_s)
    else:
        run_once(args)


if __name__ == "__main__":
    main()

# Примеры запуска:
# python -m src.agents.train_agent --task both           # пропустит если данные не изменились
# python -m src.agents.train_agent --task both --force   # всегда переобучает
# python -m src.agents.train_agent --task both --loop-minutes 30  # периодический запуск
# python -m src.agents.train_agent --task both --ensure-tables     # создать/мигрировать таблицы
# python -m src.agents.train_agent --task both --save-predictions  # сохранить предсказания в БД

from __future__ import annotations

import json
import logging
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.common.db import DBConfig, has_database_config, test_connection
from src.services.inference_store import (
    ensure_inference_store,
    get_inference_stats,
    list_hotspots,
    list_recent_runs,
    save_inference_run,
)
from src.services.drift_monitor import check_drift
from src.services.route_prediction import FEATURE_COLS, build_feature_frame, build_segment_rows, parse_gpx_bytes, predict_routes

try:
    import joblib
except Exception as exc:  # pragma: no cover
    raise RuntimeError("joblib is required for model loading.") from exc


logger = logging.getLogger("route_risk.api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_artifact_timestamp(path: Path) -> datetime:
    try:
        stamp = path.stem.rsplit("_", 2)[-2] + "_" + path.stem.rsplit("_", 1)[-1]
        return datetime.strptime(stamp, TIMESTAMP_FORMAT).replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def find_latest_artifacts(task: str) -> Tuple[Optional[Path], Optional[Path]]:
    joblibs = sorted(MODELS_DIR.glob(f"{task}_*.joblib"), key=_extract_artifact_timestamp)
    if not joblibs:
        return None, None

    model_path = joblibs[-1]
    meta_path = model_path.with_suffix(".json")
    if not meta_path.exists():
        meta_path = None
    return model_path, meta_path


@dataclass
class LoadedModel:
    task: str
    model_path: Optional[Path] = None
    meta_path: Optional[Path] = None
    model: Any = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def is_loaded(self) -> bool:
        return self.model is not None and self.model_path is not None


class ModelRegistry:
    def __init__(self) -> None:
        self._cache: Dict[str, LoadedModel] = {}

    def load(self, task: str) -> LoadedModel:
        model_path, meta_path = find_latest_artifacts(task)
        cached = self._cache.get(task)
        if cached and cached.model_path == model_path and cached.is_loaded():
            return cached

        loaded = LoadedModel(task=task, model_path=model_path, meta_path=meta_path)
        if model_path is None:
            self._cache[task] = loaded
            return loaded

        loaded.model = joblib.load(model_path)
        if meta_path is not None:
            loaded.meta = json.loads(meta_path.read_text(encoding="utf-8"))

        self._cache[task] = loaded
        logger.info("Loaded %s model from %s", task, model_path)
        return loaded


registry = ModelRegistry()


class TrainRequest(BaseModel):
    task: str = Field("both", description="risk | evac | both")


app = FastAPI(
    title="Route Risk Analyzer API",
    version="2.0.0",
    description="Route-level risk inference for uploaded GPX files.",
)


def _db_status() -> Dict[str, Any]:
    if not has_database_config():
        return {
            "configured": False,
            "reachable": False,
            "message": "Database is not configured.",
        }

    cfg = DBConfig.from_env(require=True)
    try:
        message = test_connection(verbose=False)
        return {
            "configured": True,
            "reachable": True,
            "message": message,
            "host": cfg.host,
            "port": cfg.port,
            "db": cfg.db,
            "schema": cfg.schema,
        }
    except Exception as exc:
        return {
            "configured": True,
            "reachable": False,
            "host": cfg.host,
            "port": cfg.port,
            "db": cfg.db,
            "schema": cfg.schema,
            "message": str(exc),
        }


def _models_status() -> Dict[str, Any]:
    risk_model = registry.load("risk")
    evac_model = registry.load("evac")
    return {
        "models_dir": str(MODELS_DIR),
        "risk": {
            "loaded": risk_model.is_loaded(),
            "model_path": str(risk_model.model_path) if risk_model.model_path else None,
            "meta_path": str(risk_model.meta_path) if risk_model.meta_path else None,
            "meta": risk_model.meta,
            "diagnostics": _model_diagnostics(risk_model),
        },
        "evac": {
            "loaded": evac_model.is_loaded(),
            "model_path": str(evac_model.model_path) if evac_model.model_path else None,
            "meta_path": str(evac_model.meta_path) if evac_model.meta_path else None,
            "meta": evac_model.meta,
            "diagnostics": _model_diagnostics(evac_model),
        },
    }


def _feature_names_for_model(loaded: LoadedModel) -> list[str]:
    names = loaded.meta.get("feature_cols")
    if isinstance(names, list) and names:
        return [str(name) for name in names]
    return [str(name) for name in FEATURE_COLS]


def _extract_estimator(loaded: LoadedModel) -> Any:
    model = loaded.model
    if model is None:
        return None
    named_steps = getattr(model, "named_steps", None)
    if isinstance(named_steps, dict):
        return named_steps.get("model", model)
    return model


def _model_diagnostics(loaded: LoadedModel) -> Dict[str, Any]:
    if not loaded.is_loaded():
        return {}

    estimator = _extract_estimator(loaded)
    feature_names = _feature_names_for_model(loaded)
    raw_labels = loaded.meta.get("class_labels") or getattr(estimator, "classes_", None)
    diagnostics: Dict[str, Any] = {
        "feature_profile": loaded.meta.get("feature_profile", "legacy"),
        "class_labels": [str(label) for label in list(raw_labels)] if raw_labels is not None else [],
    }

    importance_source = None
    raw_values = None

    if hasattr(estimator, "feature_importances_"):
        importance_source = "feature_importances"
        raw_values = getattr(estimator, "feature_importances_", None)
    elif hasattr(estimator, "coef_"):
        importance_source = "coef_abs"
        coef = getattr(estimator, "coef_", None)
        if coef is not None:
            try:
                raw_values = abs(coef).mean(axis=0)
            except Exception:
                raw_values = None

    if raw_values is not None:
        values = [float(value) for value in list(raw_values)[: len(feature_names)]]
        ranked = sorted(
            (
                {
                    "feature": feature_names[index],
                    "importance": values[index],
                }
                for index in range(min(len(feature_names), len(values)))
            ),
            key=lambda item: item["importance"],
            reverse=True,
        )
        diagnostics["importance_source"] = importance_source
        diagnostics["top_features"] = ranked[:8]

    return diagnostics


def _inference_store_status() -> Dict[str, Any]:
    if not has_database_config():
        return {
            "enabled": False,
            "reachable": False,
            "message": "Database is not configured. Inference history is disabled.",
        }

    cfg = DBConfig.from_env(require=True)
    try:
        ensure_inference_store()
        return {
            "enabled": True,
            "reachable": True,
            "schema": cfg.schema,
            "message": "Inference history is enabled.",
        }
    except Exception as exc:
        logger.warning("Inference store initialization failed: %s", exc)
        return {
            "enabled": True,
            "reachable": False,
            "schema": cfg.schema,
            "message": str(exc),
        }


def _ensure_models_loaded() -> Tuple[LoadedModel, LoadedModel]:
    risk_model = registry.load("risk")
    evac_model = registry.load("evac")
    if not (risk_model.is_loaded() and evac_model.is_loaded()):
        raise HTTPException(
            status_code=500,
            detail="Model artifacts were not found in ./models. Train or copy the models first.",
        )
    return risk_model, evac_model


def _run_training_subprocess(task: str) -> str:
    command = [sys.executable, "-m", "src.agents.train_agent", "--task", task]
    process = subprocess.run(
        command,
        cwd=str(MODELS_DIR.parent),
        capture_output=True,
        text=True,
    )
    output = (process.stdout or "") + ("\n" + process.stderr if process.stderr else "")
    if process.returncode != 0:
        raise RuntimeError(output[-4000:] or f"Training exited with code {process.returncode}")
    return output


@app.on_event("startup")
async def startup_event() -> None:
    status = _db_status()
    logger.info("Database configured=%s reachable=%s", status["configured"], status["reachable"])
    if status["configured"] and status["reachable"]:
        _inference_store_status()
    registry.load("risk")
    registry.load("evac")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "time_utc": now_utc(),
        "db": _db_status(),
        "inference_store": _inference_store_status(),
        "models": _models_status(),
    }


@app.get("/models")
def models() -> Dict[str, Any]:
    return {
        "time_utc": now_utc(),
        **_models_status(),
    }


@app.get("/runs")
def runs(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    if not has_database_config():
        raise HTTPException(status_code=503, detail="Database is not configured.")

    try:
        rows = list_recent_runs(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "time_utc": now_utc(),
        "limit": limit,
        "runs": rows,
    }


@app.get("/stats")
def stats(days: int = Query(30, ge=1, le=365)) -> Dict[str, Any]:
    if not has_database_config():
        raise HTTPException(status_code=503, detail="Database is not configured.")

    try:
        data = get_inference_stats(days=days)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"time_utc": now_utc(), **data}


@app.get("/hotspots")
def hotspots(limit: int = Query(50, ge=1, le=500)) -> Dict[str, Any]:
    if not has_database_config():
        raise HTTPException(status_code=503, detail="Database is not configured.")

    try:
        rows = list_hotspots(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "time_utc": now_utc(),
        "limit": limit,
        "count": len(rows),
        "hotspots": rows,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    segment_size: int = Form(10, ge=2, le=1000),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a name.")
    if not file.filename.lower().endswith(".gpx"):
        raise HTTPException(status_code=400, detail="Only .gpx files are supported.")

    risk_model, evac_model = _ensure_models_loaded()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = predict_routes(
            filename=file.filename,
            content=content,
            risk_model=risk_model.model,
            evac_model=evac_model.model,
            segment_size=segment_size,
        )

        # Проверяем дрейф входных данных относительно обучающей выборки
        try:
            routes = parse_gpx_bytes(content, file.filename)
            segment_rows = build_segment_rows(routes, segment_size=segment_size)
            features_df = build_feature_frame(segment_rows)
            risk_stats = risk_model.meta.get("feature_stats", {})
            result["drift"] = check_drift(features_df, risk_stats)
        except Exception as drift_exc:
            logger.warning("Drift check failed: %s", drift_exc)
            result["drift"] = {"checked": False, "reason": str(drift_exc)}

        storage = _inference_store_status()
        if storage["enabled"] and storage["reachable"]:
            try:
                run_id = save_inference_run(
                    file_name=file.filename,
                    file_size_bytes=len(content),
                    segment_size=segment_size,
                    prediction=result,
                    model_meta={
                        "risk_model_path": str(risk_model.model_path) if risk_model.model_path else None,
                        "evac_model_path": str(evac_model.model_path) if evac_model.model_path else None,
                        "risk_meta": risk_model.meta,
                        "evac_meta": evac_model.meta,
                    },
                )
                storage = {
                    **storage,
                    "saved": True,
                    "run_id": run_id,
                }
            except Exception as exc:
                logger.warning("Failed to persist inference run: %s", exc)
                storage = {
                    **storage,
                    "saved": False,
                    "message": str(exc),
                }
        else:
            storage = {
                **storage,
                "saved": False,
            }
        result["storage"] = storage
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/train")
def train(req: TrainRequest) -> Dict[str, Any]:
    task = req.task.strip().lower()
    if task not in {"risk", "evac", "both"}:
        raise HTTPException(status_code=400, detail="task must be one of: risk, evac, both")
    if not has_database_config():
        raise HTTPException(status_code=503, detail="Database is not configured.")

    try:
        output = _run_training_subprocess(task)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    registry.load("risk")
    registry.load("evac")
    return {
        "status": "ok",
        "task": task,
        "time_utc": now_utc(),
        "output_tail": output[-4000:],
    }

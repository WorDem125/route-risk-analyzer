# Route Risk Analyzer

Сервис для анализа безопасности маршрутов по GPX-файлам. Делит трек на сегменты, вытаскивает геометрические признаки и прогоняет через два ML-классификатора.

Что выдаёт на каждый сегмент:
- тип риска — `none`, `flood`, `fire`
- сложность эвакуации — `easy`, `medium`, `hard`
- аномальность сегмента — `normal`, `elevated`, `critical`
- локальный кластер (unsupervised)
- отчёт о дрейфе данных относительно обучающей выборки

История прогонов пишется в PostgreSQL, всё это видно в Streamlit-дашборде.

## Стек

- FastAPI + Uvicorn
- Streamlit + pydeck (карта с цветными сегментами)
- PostgreSQL 16 (JSONB, вьюхи, индексы)
- scikit-learn — HistGradientBoosting, RandomForest, LogisticRegression
- gpxpy
- Docker + Docker Compose

## Запуск

```bash
docker compose up --build -d
```

Всё поднимается само: PostgreSQL, API, Streamlit.

| Сервис | Адрес |
|---|---|
| API | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| UI | http://localhost:8501 |

Для локального запуска без Docker:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api.api:app --reload
# в отдельном терминале:
streamlit run streamlit/streamlit_maps.py
```

Без базы данных API всё равно работает и выдаёт прогнозы — PostgreSQL нужен только для истории.

## API

```bash
# Прогноз по GPX-файлу
curl -X POST http://localhost:8000/predict \
  -F "file=@data/raw/gpx/grand_canyon.gpx" \
  -F "segment_size=10"

# Статистика за последние 30 дней
curl http://localhost:8000/stats?days=30

# Горячие точки из истории
curl http://localhost:8000/hotspots
```

Полный список эндпоинтов в Swagger: http://localhost:8000/docs

## ML

Два пайплайна — отбор лучшего алгоритма из трёх кандидатов по F1 macro через 5-fold Stratified CV:

```
risk  → HistGradientBoostingClassifier (class_weight=balanced)
evac  → RandomForestClassifier
```

Дисбаланс классов решается через `class_weight='balanced'` — без этого модель просто игнорирует редкие классы.

Для каждого прогона считается дрейф входных данных: если распределение признаков сильно отличается от обучающей выборки, API об этом сообщает.

Переобучение (нужны размеченные сегменты в БД):

```bash
docker compose exec api python -m src.agents.train_agent --task both
```

## Тесты

```bash
python -m pytest tests/ -v
```

## Конфигурация

Переменные окружения (уже зашиты в `compose.yaml`, для локального запуска нужен `.env`):

```
PG_HOST=postgres
PG_PORT=5432
PG_DB=route_risk
PG_USER=route_risk
PG_PASSWORD=route_risk
PG_SCHEMA=public
```

## Структура

```
src/
  api/api.py                — FastAPI
  agents/train_agent.py     — обучение моделей
  services/
    route_prediction.py     — парсинг GPX, признаки, инференс
    inference_store.py      — сохранение истории в PostgreSQL
    drift_monitor.py        — мониторинг дрейфа данных
  common/db.py              — подключение к БД
  ui/dashboard.py           — Streamlit-дашборд
sql/                        — схема и миграции
models/                     — обученные артефакты (.joblib + .json)
tests/                      — pytest
```

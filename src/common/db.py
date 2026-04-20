from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class DBConfig:
    host: str
    port: int
    db: str
    user: str
    password: str
    schema: str = "public"
    sslmode: Optional[str] = None

    @classmethod
    def from_env(cls, require: bool = True) -> Optional["DBConfig"]:
        values = {
            "PG_HOST": os.getenv("PG_HOST"),
            "PG_PORT": os.getenv("PG_PORT"),
            "PG_DB": os.getenv("PG_DB"),
            "PG_USER": os.getenv("PG_USER"),
            "PG_PASSWORD": os.getenv("PG_PASSWORD"),
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            if require:
                raise RuntimeError(
                    "Missing PostgreSQL environment variables: "
                    + ", ".join(missing)
                    + ". Create .env from .env.example or export these values."
                )
            return None

        return cls(
            host=str(values["PG_HOST"]),
            port=int(str(values["PG_PORT"])),
            db=str(values["PG_DB"]),
            user=str(values["PG_USER"]),
            password=str(values["PG_PASSWORD"]),
            schema=os.getenv("PG_SCHEMA", "public"),
            sslmode=os.getenv("PG_SSLMODE") or None,
        )

    def sqlalchemy_url(self) -> str:
        base = (
            f"postgresql+psycopg2://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.db}"
        )
        if self.sslmode:
            return f"{base}?sslmode={self.sslmode}"
        return base


_engine: Optional[Engine] = None


def has_database_config() -> bool:
    return DBConfig.from_env(require=False) is not None


def get_db_config(require: bool = True) -> Optional[DBConfig]:
    return DBConfig.from_env(require=require)


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        cfg = DBConfig.from_env(require=True)
        _engine = create_engine(
            cfg.sqlalchemy_url(),
            pool_pre_ping=True,
            future=True,
        )
    return _engine


def get_connection() -> Connection:
    return get_engine().connect()


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def set_search_path(conn: Connection, schema: Optional[str] = None) -> None:
    cfg = DBConfig.from_env(require=True)
    target_schema = schema or cfg.schema
    conn.execute(text(f"SET search_path TO {_quote_ident(target_schema)};"))


def test_connection(verbose: bool = True) -> str:
    cfg = DBConfig.from_env(require=True)
    with get_connection() as conn:
        conn.execute(text("SELECT 1;"))
        set_search_path(conn, cfg.schema)

    message = (
        "OK: connected to PostgreSQL | "
        f"host={cfg.host} port={cfg.port} db={cfg.db} schema={cfg.schema}"
    )
    if verbose:
        print(message)
    return message


def run_sql_file(path: str, verbose: bool = True) -> None:
    sql_path = Path(path)
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")

    sql = sql_path.read_text(encoding="utf-8")
    cfg = DBConfig.from_env(require=False)
    raw = get_engine().raw_connection()
    try:
        with raw.cursor() as cursor:
            if cfg is not None:
                cursor.execute(f"SET search_path TO {_quote_ident(cfg.schema)};")
            cursor.execute(sql)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()

    if verbose:
        print(f"OK: executed SQL file: {sql_path}")

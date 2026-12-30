"""PostgreSQL schema validation / apply helpers (optional dependency).

docs/schema.sql was live-executed on PostgreSQL 16.2 (embedded pgserver)
during development: applied twice (idempotent), all 6 tables created,
inserts + full-text search + one-active-weights constraint verified.
Applying it to *your* database still needs your DATABASE_URL.
"""
from __future__ import annotations

import os
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docs" / "schema.sql"
EXPECTED_TABLES = ["users", "chats", "chat_messages", "documents",
                   "document_chunks", "weights"]


def validate_schema(path: str | Path = SCHEMA_PATH) -> dict:
    """Parse schema.sql with pglast (real PG grammar) when available."""
    sql = Path(path).read_text(encoding="utf-8")
    result = {"path": str(path), "chars": len(sql),
              "tables_expected": EXPECTED_TABLES,
              "tables_present": [t for t in EXPECTED_TABLES
                                 if f"CREATE TABLE IF NOT EXISTS {t}" in sql],
              "parser": None, "statements": None, "valid": None}
    try:
        import pglast
    except ImportError:
        result["parser"] = "pglast not installed (pip install pglast) - text checks only"
        result["valid"] = result["tables_present"] == EXPECTED_TABLES
        return result
    statements = pglast.parse_sql(sql)  # raises on invalid SQL
    result.update(parser=f"pglast {pglast.__version__}",
                  statements=len(statements), valid=True)
    return result


def apply_schema(database_url: str | None = None,
                 path: str | Path = SCHEMA_PATH) -> dict:
    """Apply schema.sql to a real database. Needs DATABASE_URL + a driver."""
    url = database_url or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "setup-required: set DATABASE_URL to your PostgreSQL URL, e.g. "
            "DATABASE_URL=postgresql://user:pass@host:5432/kai_model, or run: "
            'psql "$DATABASE_URL" -f docs/schema.sql')
    try:
        import psycopg2 as driver
    except ImportError:
        try:
            import psycopg as driver  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "setup-required: pip install 'kai-model[db]' "
                "(psycopg2-binary), or use psql -f docs/schema.sql") from exc
    sql = Path(path).read_text(encoding="utf-8")
    with driver.connect(url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            cur.execute(
                "select table_name from information_schema.tables "
                "where table_schema='public' order by 1")
            tables = [r[0] for r in cur.fetchall()]
    return {"applied": True, "tables": tables}

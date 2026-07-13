import json
import os
import sqlite3

from langchain_core.tools import tool

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DB_PATH = os.path.join(BASE_DIR, "data", "abinbev.db")

BLOCKED_KEYWORDS = ["drop", "delete", "insert", "update", "alter", "create", "truncate", "replace", "attach"]


def _connect_ro():
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


@tool
def validate_sql_query(sql: str) -> str:
    """Validate a SQL query: checks for unsafe keywords (DROP, DELETE, etc.) and syntax errors using EXPLAIN.
    Returns 'VALID' if safe and syntactically correct, otherwise returns the specific error."""
    if any(kw in sql.lower() for kw in BLOCKED_KEYWORDS):
        matched = [kw for kw in BLOCKED_KEYWORDS if kw in sql.lower()]
        return f"INVALID: unsafe keyword(s) detected: {matched}. Only SELECT statements are allowed."

    conn = _connect_ro()
    try:
        conn.execute(f"EXPLAIN {sql}")
        return "VALID"
    except sqlite3.OperationalError as e:
        return f"INVALID: syntax error — {e}"
    finally:
        conn.close()


@tool
def run_sql_query(sql: str) -> str:
    """Execute a validated SELECT query against the AB InBev SQLite database. Returns results as JSON.
    Always call validate_sql_query first."""
    if any(kw in sql.lower() for kw in BLOCKED_KEYWORDS):
        return "Blocked: only SELECT statements are allowed."

    conn = _connect_ro()
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql)
        rows = [dict(r) for r in cursor.fetchall()]
        if not rows:
            return "Query returned no results."
        return json.dumps(rows[:100], indent=2, default=str)
    except Exception as e:
        return f"SQL error: {e}"
    finally:
        conn.close()

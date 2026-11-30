"""Журнал: әр сұрау мен шешім SQLite деректер қорына жазылады (logs/decisions.db)."""
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(os.getenv("LOG_DB", Path(__file__).resolve().parent.parent / "logs" / "decisions.db"))


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        endpoint TEXT NOT NULL,
        input TEXT NOT NULL,
        decision TEXT,
        source TEXT,
        predicted_cost REAL,
        package TEXT)""")
    return con


def log_decision(endpoint: str, data: dict, result: dict) -> None:
    with _conn() as con:
        con.execute(
            "INSERT INTO decisions (ts, endpoint, input, decision, source, predicted_cost, package) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), endpoint,
             json.dumps(data, ensure_ascii=False), result.get("decision"),
             result.get("source"), result.get("predicted_cost"), result.get("package")))


def last_decisions(n: int = 10) -> list:
    with _conn() as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [dict(r) for r in rows]

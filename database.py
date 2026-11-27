"""SQLite storage for advisor-confirmed outcomes."""
import os
import sqlite3
import pandas as pd
import model_pipeline as mp

DB_PATH = os.getenv("DB_PATH", "feedback.db")


def _conn():
    return sqlite3.connect(DB_PATH)


def init():
    cols = [f"{c} REAL" for c in mp.NUMERIC] + [f"{c} TEXT" for c in mp.CATEGORICAL]
    with _conn() as c:
        c.execute(f"""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(cols)},
            {mp.TARGET} TEXT NOT NULL, predicted TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")


def add(features, actual, predicted):
    names = mp.FEATURES + [mp.TARGET, "predicted"]
    vals = [features[f] for f in mp.FEATURES] + [actual, predicted]
    with _conn() as c:
        c.execute(f"INSERT INTO feedback ({','.join(names)}) "
                  f"VALUES ({','.join('?' * len(names))})", vals)


def all_feedback():
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM feedback", c)

"""SQLite storage for advisor-confirmed outcomes."""
import os
import sqlite3
import pandas as pd
import model_pipeline as mp

DB_PATH = os.getenv("DB_PATH", os.path.join(mp.BASE, "feedback.db"))


def _conn():
    return sqlite3.connect(DB_PATH)


def init():
    cols = [f"{c} REAL" for c in mp.NUMERIC] + [f"{c} TEXT" for c in mp.CATEGORICAL]
    with _conn() as c:
        c.execute(f"""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(cols)},
            {mp.TARGET} TEXT NOT NULL, predicted TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")


def add(features, actual, predicted):
    names = mp.FEATURES + [mp.TARGET, "predicted"]
    vals = [features[f] for f in mp.FEATURES] + [actual, predicted]
    with _conn() as c:
        c.execute(f"INSERT INTO feedback ({','.join(names)}) "
                  f"VALUES ({','.join('?' * len(names))})", vals)


def all_feedback():
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM feedback", c)


def last_retrain_id():
    """Highest feedback id that the most recent retraining already included."""
    with _conn() as c:
        row = c.execute("SELECT value FROM meta WHERE key='last_retrain_id'").fetchone()
    return int(row[0]) if row else 0


def set_last_retrain_id(i):
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_retrain_id', ?)", (str(i),))

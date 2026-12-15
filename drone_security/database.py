"""SQLite persistence layer for processed drone observations and security events."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd


def init_database(db_path: str | Path) -> Path:
    """Create the SQLite database tables and indexes if they do not exist.

    Why: Defines a clean relational schema separating raw-merged observations
    from structured security events, with indexes for fast Streamlit queries.
    """
    resolved_path = Path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    location TEXT NOT NULL,
                    object_id TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    object_description TEXT,
                    activity TEXT NOT NULL,
                    confidence_score REAL,
                    is_restricted_area INTEGER NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    altitude REAL,
                    battery_percentage REAL,
                    drone_status TEXT,
                    speed REAL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS security_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    end_timestamp TEXT,
                    object_id TEXT NOT NULL,
                    location TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    is_suspicious INTEGER NOT NULL,
                    evidence TEXT NOT NULL
                )
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_timestamp ON observations(timestamp)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_object_id ON observations(object_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_evt_timestamp ON security_events(timestamp)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_evt_severity ON security_events(severity)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_evt_type ON security_events(event_type)"
            )

    return resolved_path


def get_dashboard_metrics(db_path: str | Path) -> dict[str, Any]:
    """Return observation and event totals for dashboard summary cards."""
    with closing(sqlite3.connect(db_path)) as conn:
        obs_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_frames,
                COUNT(DISTINCT object_id) AS unique_objects,
                MIN(timestamp) AS start_time,
                MAX(timestamp) AS end_time,
                MIN(battery_percentage) AS min_battery,
                MAX(battery_percentage) AS max_battery,
                SUM(is_restricted_area) AS restricted_frames
            FROM observations
            """
        ).fetchone()
        evt_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_events,
                SUM(CASE WHEN is_suspicious = 1 THEN 1 ELSE 0 END) AS suspicious_events
            FROM security_events
            """
        ).fetchone()

    return {
        "total_frames": int(obs_row[0] or 0),
        "unique_objects": int(obs_row[1] or 0),
        "start_time": obs_row[2] or "N/A",
        "end_time": obs_row[3] or "N/A",
        "min_battery": float(obs_row[4]) if obs_row[4] is not None else 0.0,
        "max_battery": float(obs_row[5]) if obs_row[5] is not None else 0.0,
        "restricted_frames": int(obs_row[6] or 0),
        "total_events": int(evt_row[0] or 0),
        "suspicious_events": int(evt_row[1] or 0),
    }


def query_observations(
    db_path: str | Path,
    search_text: str = "",
    location: str = "All",
    object_type: str = "All",
    restricted_only: bool = False,
    start_time: str = "",
    end_time: str = "",
) -> pd.DataFrame:
    """Query indexed observations with parameterized filters."""
    clauses: list[str] = ["1=1"]
    params: list[Any] = []

    if search_text.strip():
        like = f"%{search_text.strip()}%"
        clauses.append(
            "(frame_id LIKE ? OR object_id LIKE ? OR object_type LIKE ? "
            "OR object_description LIKE ? OR activity LIKE ? OR location LIKE ?)"
        )
        params.extend([like, like, like, like, like, like])

    if location and location != "All":
        clauses.append("location = ?")
        params.append(location)

    if object_type and object_type != "All":
        clauses.append("object_type = ?")
        params.append(object_type)

    if restricted_only:
        clauses.append("is_restricted_area = 1")

    if start_time.strip():
        clauses.append("timestamp >= ?")
        params.append(start_time.strip())

    if end_time.strip():
        clauses.append("timestamp <= ?")
        params.append(end_time.strip())

    sql = f"""
        SELECT
            frame_id, timestamp, location, object_id, object_type,
            object_description, activity, confidence_score, is_restricted_area,
            latitude, longitude, altitude, battery_percentage, drone_status, speed
        FROM observations
        WHERE {' AND '.join(clauses)}
        ORDER BY timestamp ASC
    """
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(sql, conn, params=params)

    if not df.empty:
        df["is_restricted_area"] = df["is_restricted_area"].astype(bool)
    return df


def query_events(
    db_path: str | Path,
    suspicious_only: bool = False,
    severity: str = "All",
    event_type: str = "All",
) -> pd.DataFrame:
    """Query indexed security events with optional filters."""
    clauses: list[str] = ["1=1"]
    params: list[Any] = []

    if suspicious_only:
        clauses.append("is_suspicious = 1")

    if severity and severity != "All":
        clauses.append("severity = ?")
        params.append(severity)

    if event_type and event_type != "All":
        clauses.append("event_type = ?")
        params.append(event_type)

    sql = f"""
        SELECT
            event_id, event_type, timestamp, end_timestamp,
            object_id, location, severity, is_suspicious, evidence
        FROM security_events
        WHERE {' AND '.join(clauses)}
        ORDER BY timestamp ASC
    """
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(sql, conn, params=params)

    if not df.empty:
        df["is_suspicious"] = df["is_suspicious"].astype(bool)
    return df


def save_observations(
    df: pd.DataFrame,
    db_path: str | Path,
    replace_existing: bool = True,
) -> int:
    """Persist merged observation rows to the SQLite observations table.

    Why: Uses parameterized SQL inserts inside a transaction so re-running the
    pipeline stays idempotent and safe from SQL injection or partial writes.
    """
    init_database(db_path)
    if df.empty:
        return 0

    rows = []
    for _, row in df.iterrows():
        ts_str = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(
            (
                str(row["frame_id"]),
                ts_str,
                str(row["location"]),
                str(row["object_id"]),
                str(row["object_type"]),
                str(row["object_description"]),
                str(row["activity"]),
                float(row["confidence_score"]) if pd.notna(row["confidence_score"]) else None,
                1 if bool(row["is_restricted_area"]) else 0,
                float(row["latitude"]) if pd.notna(row.get("latitude")) else None,
                float(row["longitude"]) if pd.notna(row.get("longitude")) else None,
                float(row["altitude"]) if pd.notna(row.get("altitude")) else None,
                float(row["battery_percentage"])
                if pd.notna(row.get("battery_percentage"))
                else None,
                str(row["drone_status"]) if pd.notna(row.get("drone_status")) else None,
                float(row["speed"]) if pd.notna(row.get("speed")) else None,
            )
        )

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cursor = conn.cursor()
            if replace_existing:
                cursor.execute("DELETE FROM observations")
            cursor.executemany(
                """
                INSERT OR REPLACE INTO observations (
                    frame_id, timestamp, location, object_id, object_type,
                    object_description, activity, confidence_score, is_restricted_area,
                    latitude, longitude, altitude, battery_percentage, drone_status, speed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    return len(rows)


def save_events(
    events: list[dict[str, Any]],
    db_path: str | Path,
    replace_existing: bool = True,
) -> int:
    """Persist structured security event records to the security_events table.

    Why: Stores deterministic alerts and entry logs in SQLite so downstream
    agents and Streamlit dashboards can query incidents by severity or time.
    """
    init_database(db_path)
    if not events:
        if replace_existing:
            with closing(sqlite3.connect(db_path)) as conn:
                with conn:
                    conn.execute("DELETE FROM security_events")
        return 0

    rows = [
        (
            str(evt["event_id"]),
            str(evt["event_type"]),
            str(evt["timestamp"]),
            str(evt.get("end_timestamp", evt["timestamp"])),
            str(evt["object_id"]),
            str(evt["location"]),
            str(evt["severity"]),
            1 if bool(evt["is_suspicious"]) else 0,
            str(evt["evidence"]),
        )
        for evt in events
    ]

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cursor = conn.cursor()
            if replace_existing:
                cursor.execute("DELETE FROM security_events")
            cursor.executemany(
                """
                INSERT OR REPLACE INTO security_events (
                    event_id, event_type, timestamp, end_timestamp,
                    object_id, location, severity, is_suspicious, evidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    return len(rows)

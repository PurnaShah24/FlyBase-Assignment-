"""End-to-end pipeline orchestrating preprocessing, detection, and SQLite storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .database import save_events, save_observations
from .detectors import detect_all_events
from .preprocessing import preprocess_datasets


def run_pipeline(
    video_frames_path: str | Path = "data/video_frames.csv",
    telemetry_path: str | Path = "data/telemetry.csv",
    db_path: str | Path = "data/drone_security.db",
) -> dict[str, Any]:
    """Execute preprocessing, deterministic event detection, and SQLite export.

    Why: Ties the three pipeline stages together into one reproducible call that
    can be triggered from CLI, tests, or a future Streamlit application.
    """
    merged_df, quality_report = preprocess_datasets(video_frames_path, telemetry_path)
    events = detect_all_events(merged_df)

    obs_count = save_observations(merged_df, db_path)
    evt_count = save_events(events, db_path)

    return {
        "quality_report": quality_report,
        "observations_saved": obs_count,
        "events_saved": evt_count,
        "suspicious_events_count": sum(1 for e in events if e["is_suspicious"]),
        "events": events,
        "database_path": str(db_path),
    }


if __name__ == "__main__":
    summary = run_pipeline()
    print("=== Data Quality Report ===")
    print(json.dumps(summary["quality_report"], indent=2))
    print(
        f"\nSaved {summary['observations_saved']} observations and "
        f"{summary['events_saved']} events ({summary['suspicious_events_count']} suspicious) "
        f"to {summary['database_path']}."
    )
    print("\n=== Detected Events ===")
    for event in summary["events"]:
        flag = "SUSPICIOUS" if event["is_suspicious"] else "ROUTINE"
        print(
            f"[{event['event_id']}] {event['severity']} ({flag}) | "
            f"{event['event_type']} | {event['timestamp']} | "
            f"{event['object_id']} @ {event['location']}"
        )
        print(f"    Evidence: {event['evidence']}")

"""SQLite query helpers and Gemini-powered reasoning agent for drone security."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from .database import (
    get_dashboard_metrics as _get_dashboard_metrics,
    query_events as _query_events,
    query_observations as _query_observations,
)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

RECOMMENDATION_PLAYBOOK: dict[str, str] = {
    "RESTRICTED_AREA_ENTRY": (
        "Dispatch on-site security immediately, lock down adjacent access doors, "
        "and audit badge/gate logs for the Restricted Server Annex."
    ),
    "GATE_LOITERING": (
        "Alert gate security to inspect the perimeter, review keypad access logs, "
        "and keep the drone hovering on active track until the individual departs."
    ),
    "UNUSUAL_VEHICLE_STOP": (
        "Verify license plate against authorized night-shift rosters, dispatch patrol SUV "
        "to Service Road East, and inspect the adjacent perimeter fence."
    ),
    "REPEATED_VEHICLE_ENTRY": (
        "Cross-check recurring gate entries against scheduled warehouse delivery manifests "
        "to confirm authorized commercial turnaround."
    ),
    "VEHICLE_ENTRY": (
        "Log entry in facility gate ledger; no intervention required unless off-hours."
    ),
}


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing for AI reasoning requests."""


def get_recommended_action(event_type: str, severity: str) -> str:
    """Return a deterministic operational recommendation for a detected event.

    Why: Ensures every alert carries an immediate, reliable action plan even
    before an analyst triggers LLM synthesis.
    """
    base = RECOMMENDATION_PLAYBOOK.get(
        event_type,
        "Review linked video frames and verify with on-duty security personnel.",
    )
    if severity in {"CRITICAL", "HIGH"} and event_type == "VEHICLE_ENTRY":
        return "Verify off-hours vehicle authorization with gate security immediately."
    return base


def get_dashboard_metrics(db_path: str | Path) -> dict[str, Any]:
    """Compute summary KPIs directly from the SQLite database.

    Why: Powers top-level dashboard metrics using fast SQL aggregations.
    """
    return _get_dashboard_metrics(db_path)


def query_observations(
    db_path: str | Path,
    search_text: str = "",
    location: str = "All",
    object_type: str = "All",
    restricted_only: bool = False,
    start_time: str = "",
    end_time: str = "",
) -> pd.DataFrame:
    """Query indexed video observations from SQLite with parameterized filters.

    Why: Implements the assignment requirement for frame-by-frame indexing
    queryable by time, object, location, or keyword without SQL injection risk.
    """
    return _query_observations(
        db_path,
        search_text=search_text,
        location=location,
        object_type=object_type,
        restricted_only=restricted_only,
        start_time=start_time,
        end_time=end_time,
    )


def query_events(
    db_path: str | Path,
    suspicious_only: bool = False,
    severity: str = "All",
    event_type: str = "All",
) -> pd.DataFrame:
    """Query detected security events from SQLite with optional filters.

    Why: Enables clean separation between suspicious incidents and routine
    facility logs in the dashboard and agent context.
    """
    df = _query_events(
        db_path,
        suspicious_only=suspicious_only,
        severity=severity,
        event_type=event_type,
    )
    if not df.empty:
        df["recommended_action"] = df.apply(
            lambda r: get_recommended_action(str(r["event_type"]), str(r["severity"])),
            axis=1,
        )
    return df


def _create_gemini_client(api_key: str | None = None):
    """Initialize the official Google GenAI Python client from environment."""
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise GeminiConfigError(
            "GEMINI_API_KEY is not configured. Add it to your environment or "
            "Streamlit Secrets to enable AI summaries and follow-up Q&A."
        )
    from google import genai  # Imported lazily so offline tests don't require it.

    return genai.Client(api_key=resolved_key)


def _build_grounding_context(db_path: str | Path) -> str:
    """Assemble a concise, complete SQLite context digest for the LLM."""
    metrics = get_dashboard_metrics(db_path)
    events_df = query_events(db_path)
    obs_df = query_observations(db_path)

    event_lines = []
    for _, row in events_df.iterrows():
        flag = "SUSPICIOUS" if row["is_suspicious"] else "ROUTINE"
        event_lines.append(
            f"- [{row['event_id']}] {row['severity']} ({flag}) | {row['event_type']} | "
            f"{row['timestamp']} to {row['end_timestamp']} | {row['object_id']} @ "
            f"{row['location']} | Evidence: {row['evidence']}"
        )

    obs_lines = []
    for _, row in obs_df.iterrows():
        obs_lines.append(
            f"{row['frame_id']} | {row['timestamp']} | {row['location']} | "
            f"{row['object_id']} ({row['object_type']}: {row['object_description']}) | "
            f"{row['activity']} | restricted={row['is_restricted_area']} | "
            f"drone={row['drone_status']} ({row['battery_percentage']}%, {row['altitude']}m)"
        )

    return (
        f"MONITORING SUMMARY:\n"
        f"- Window: {metrics['start_time']} to {metrics['end_time']}\n"
        f"- Indexed Frames: {metrics['total_frames']}, Unique Objects: {metrics['unique_objects']}\n"
        f"- Total Events: {metrics['total_events']}, Suspicious Alerts: {metrics['suspicious_events']}\n\n"
        f"DETECTED EVENTS:\n" + "\n".join(event_lines) + "\n\n"
        f"INDEXED VIDEO FRAMES & TELEMETRY:\n" + "\n".join(obs_lines)
    )


def find_relevant_frames(question: str, db_path: str | Path, limit: int = 12) -> pd.DataFrame:
    """Retrieve SQLite observation rows matching keywords from a user question.

    Why: Gives the UI and user transparent frame-level citations alongside
    the agent's natural-language answer.
    """
    obs_df = query_observations(db_path)
    if obs_df.empty or not question.strip():
        return obs_df.head(limit)

    tokens = [
        tok.strip("?,.'\"!").lower()
        for tok in question.split()
        if len(tok.strip("?,.'\"!")) >= 3
    ]
    if not tokens:
        return obs_df.head(limit)

    def _score_row(row: pd.Series) -> int:
        haystack = " ".join(
            [
                str(row["frame_id"]),
                str(row["timestamp"]),
                str(row["location"]),
                str(row["object_id"]),
                str(row["object_type"]),
                str(row["object_description"]),
                str(row["activity"]),
                str(row["drone_status"]),
            ]
        ).lower()
        return sum(1 for tok in tokens if tok in haystack)

    scored = obs_df.copy()
    scored["_score"] = scored.apply(_score_row, axis=1)
    matched = scored[scored["_score"] > 0].sort_values(
        ["_score", "timestamp"], ascending=[False, True]
    )
    if matched.empty:
        return obs_df.head(limit)
    return matched.drop(columns=["_score"]).head(limit)


def generate_one_sentence_summary(
    db_path: str | Path,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Generate a single-sentence AI summary of the full monitoring period.

    Why: Satisfies the assignment's Video Summary deliverable using grounded
    SQLite events and observations.
    """
    client = _create_gemini_client(api_key=api_key)
    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    context = _build_grounding_context(db_path)

    prompt = (
        "You are a Drone Security Analyst Agent. Summarize the entire 24-hour "
        "monitoring dataset below in EXACTLY ONE clear, factual sentence that "
        "mentions normal operations and highlights the key suspicious incidents "
        "with object IDs or times.\n\n"
        f"{context}"
    )
    response = client.models.generate_content(model=selected_model, contents=prompt)
    return (response.text or "").strip()


def answer_followup_question(
    question: str,
    db_path: str | Path,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, pd.DataFrame]:
    """Answer an analyst's follow-up question grounded in the SQLite index.

    Why: Enables interactive investigation ('What objects were in the video?',
    'Show all truck events') while citing exact frame_ids and timestamps.
    """
    if not question.strip():
        raise ValueError("Please enter a non-empty question.")

    client = _create_gemini_client(api_key=api_key)
    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    context = _build_grounding_context(db_path)
    relevant_frames = find_relevant_frames(question, db_path)

    prompt = (
        "You are a Drone Security Analyst Agent answering questions over an indexed "
        "property surveillance database. Answer concisely and accurately using ONLY the "
        "grounded records below. Always cite specific frame_ids, object_ids, and "
        "timestamps, and provide a short security recommendation when relevant.\n\n"
        f"USER QUESTION: {question}\n\n"
        f"{context}"
    )
    response = client.models.generate_content(model=selected_model, contents=prompt)
    return (response.text or "").strip(), relevant_frames


def analyze_uploaded_frame_image(
    image_bytes: bytes,
    mime_type: str,
    location_hint: str = "Main Gate",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Caption and assess security risk on an uploaded camera/drone image.

    Why: Demonstrates multimodal VLM integration for live frame inspection.
    """
    client = _create_gemini_client(api_key=api_key)
    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    from google.genai import types

    prompt = (
        f"You are a Drone Security Analyst Agent inspecting a frame captured near "
        f"'{location_hint}'. Return:\n"
        "1. Detected objects (type + visual description)\n"
        "2. Observed activity\n"
        "3. Security risk level (INFO / LOW / MEDIUM / HIGH / CRITICAL) and brief reason\n"
        "4. Recommended next action."
    )
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    response = client.models.generate_content(
        model=selected_model,
        contents=[image_part, prompt],
    )
    return (response.text or "").strip()

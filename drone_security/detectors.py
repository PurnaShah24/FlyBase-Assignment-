"""Deterministic rule-based security event detection for drone observations."""

from __future__ import annotations

from typing import Any

import pandas as pd

ROAD_VEHICLE_TYPES = {"car", "truck", "suv", "van", "motorcycle"}
NORMAL_STOPPING_LOCATIONS = {"parking area", "warehouse loading bay", "warehouse yard"}
UNUSUAL_STOPPING_KEYWORDS = (
    "stopped unusually",
    "non-parking",
)
LOITERING_KEYWORDS = ("loitering", "pacing", "stationary", "waiting")
ENTRY_KEYWORDS = ("entering", "entered")


def _is_security_entity(object_id: str, object_description: str) -> bool:
    """Identify authorized security personnel or patrol vehicles.

    Why: Security guards and patrol vehicles routinely enter restricted zones,
    stop near fences, and monitor gates; excluding them prevents false alerts.
    """
    obj_id_upper = str(object_id).strip().upper()
    desc_lower = str(object_description).strip().lower()
    return (
        obj_id_upper.startswith("PER-SEC-")
        or obj_id_upper.startswith("VEH-SEC-")
        or "security officer" in desc_lower
        or "security patrol" in desc_lower
    )


def _is_road_vehicle(object_type: str) -> bool:
    """Return True for road vehicles (cars, trucks, SUVs, vans, motorcycles)."""
    return str(object_type).strip().lower() in ROAD_VEHICLE_TYPES


def _format_timestamp(ts: pd.Timestamp) -> str:
    """Format a Pandas Timestamp consistently as YYYY-MM-DD HH:MM:SS."""
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _build_event(
    event_type: str,
    timestamp: pd.Timestamp,
    object_id: str,
    location: str,
    severity: str,
    is_suspicious: bool,
    evidence: str,
    end_timestamp: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Construct a standardized event dictionary with consistent fields."""
    return {
        "event_type": event_type,
        "timestamp": _format_timestamp(timestamp),
        "end_timestamp": _format_timestamp(end_timestamp or timestamp),
        "object_id": str(object_id),
        "location": str(location),
        "severity": severity,
        "is_suspicious": bool(is_suspicious),
        "evidence": evidence,
    }


def detect_vehicle_entries(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect road vehicles entering the property through a gate.

    Why: Logging every vehicle entry creates an audit trail for repeated-entry
    correlation without marking routine daytime deliveries as suspicious.
    """
    events: list[dict[str, Any]] = []
    if df.empty:
        return events

    for _, row in df.sort_values("timestamp").iterrows():
        if not _is_road_vehicle(row["object_type"]):
            continue
        if _is_security_entity(row["object_id"], row["object_description"]):
            continue

        activity_lower = str(row["activity"]).lower()
        location_lower = str(row["location"]).lower()
        is_entry = any(kw in activity_lower for kw in ENTRY_KEYWORDS) and (
            "gate" in location_lower or "gate" in activity_lower
        )
        if not is_entry:
            continue

        hour = pd.Timestamp(row["timestamp"]).hour
        is_off_hours = hour < 5 or hour >= 23
        severity = "MEDIUM" if is_off_hours else "INFO"

        evidence = (
            f"Frame {row['frame_id']}: {row['object_type']} ({row['object_description']}) "
            f"observed '{row['activity']}' at {row['location']} "
            f"(confidence {row['confidence_score']:.2f})."
        )
        events.append(
            _build_event(
                event_type="VEHICLE_ENTRY",
                timestamp=row["timestamp"],
                object_id=row["object_id"],
                location=row["location"],
                severity=severity,
                is_suspicious=is_off_hours,
                evidence=evidence,
            )
        )

    return events


def detect_repeated_vehicle_entries(
    df: pd.DataFrame,
    min_entries: int = 2,
) -> list[dict[str, Any]]:
    """Detect vehicles entering the property multiple times via object_id.

    Why: Identifies recurring vehicle visits (such as a delivery truck returning
    twice in one day) by grouping gate-entry frames by tracked object_id.
    """
    events: list[dict[str, Any]] = []
    if df.empty:
        return events

    entry_rows = []
    for _, row in df.sort_values("timestamp").iterrows():
        if not _is_road_vehicle(row["object_type"]):
            continue
        if _is_security_entity(row["object_id"], row["object_description"]):
            continue
        activity_lower = str(row["activity"]).lower()
        location_lower = str(row["location"]).lower()
        if any(kw in activity_lower for kw in ENTRY_KEYWORDS) and (
            "gate" in location_lower or "gate" in activity_lower
        ):
            entry_rows.append(row)

    if not entry_rows:
        return events

    entries_df = pd.DataFrame(entry_rows)
    for object_id, group in entries_df.groupby("object_id", sort=True):
        group = group.sort_values("timestamp")
        if len(group) < min_entries:
            continue

        first_row = group.iloc[0]
        last_row = group.iloc[-1]
        entry_times = [_format_timestamp(ts) for ts in group["timestamp"]]
        frame_ids = ", ".join(group["frame_id"].astype(str).tolist())

        # Off-hours repeats are treated as suspicious; daytime commercial repeats are LOW info.
        any_off_hours = any(
            pd.Timestamp(ts).hour < 5 or pd.Timestamp(ts).hour >= 23
            for ts in group["timestamp"]
        )
        severity = "MEDIUM" if any_off_hours else "LOW"

        evidence = (
            f"Vehicle {object_id} ({first_row['object_description']}) entered "
            f"{len(group)} times at [{'; '.join(entry_times)}] across frames [{frame_ids}]."
        )
        events.append(
            _build_event(
                event_type="REPEATED_VEHICLE_ENTRY",
                timestamp=first_row["timestamp"],
                end_timestamp=last_row["timestamp"],
                object_id=str(object_id),
                location=str(first_row["location"]),
                severity=severity,
                is_suspicious=any_off_hours,
                evidence=evidence,
            )
        )

    return events


def detect_gate_loitering(
    df: pd.DataFrame,
    min_duration_minutes: float = 8.0,
    max_gap_minutes: float = 10.0,
) -> list[dict[str, Any]]:
    """Detect a person loitering near the Main Gate for more than 8 minutes.

    Why: Groups sequential Main Gate frames per person into continuous presence
    sessions and measures dwell duration, avoiding false positives on employees
    walking through parking areas or guards conducting inspections.
    """
    events: list[dict[str, Any]] = []
    if df.empty:
        return events

    gate_people = df[
        (df["object_type"].str.lower() == "person")
        & (df["location"].str.lower().str.contains("main gate", na=False))
    ].sort_values(["object_id", "timestamp"])

    for object_id, group in gate_people.groupby("object_id", sort=True):
        first_desc = str(group.iloc[0]["object_description"])
        if _is_security_entity(str(object_id), first_desc):
            continue

        # Split observations into contiguous sessions if the time gap is too large.
        sessions: list[list[pd.Series]] = []
        current_session: list[pd.Series] = []
        for _, row in group.iterrows():
            if not current_session:
                current_session.append(row)
                continue
            gap_minutes = (
                pd.Timestamp(row["timestamp"])
                - pd.Timestamp(current_session[-1]["timestamp"])
            ).total_seconds() / 60.0
            if gap_minutes <= max_gap_minutes:
                current_session.append(row)
            else:
                sessions.append(current_session)
                current_session = [row]
        if current_session:
            sessions.append(current_session)

        for session in sessions:
            if len(session) < 2:
                continue

            start_ts = pd.Timestamp(session[0]["timestamp"])
            end_ts = pd.Timestamp(session[-1]["timestamp"])
            duration_minutes = (end_ts - start_ts).total_seconds() / 60.0

            activities = [str(r["activity"]) for r in session]
            has_loitering_behavior = any(
                any(kw in act.lower() for kw in LOITERING_KEYWORDS)
                for act in activities
            )
            if duration_minutes <= min_duration_minutes or not has_loitering_behavior:
                continue

            frame_ids = ", ".join(str(r["frame_id"]) for r in session)
            is_night = start_ts.hour < 5 or start_ts.hour >= 22
            severity = "HIGH" if is_night else "MEDIUM"

            evidence = (
                f"Person {object_id} ({first_desc}) remained near Main Gate for "
                f"{duration_minutes:.1f} minutes ({_format_timestamp(start_ts)} to "
                f"{_format_timestamp(end_ts)}) across {len(session)} frames [{frame_ids}]. "
                f"Observed behaviors: {'; '.join(activities)}."
            )
            events.append(
                _build_event(
                    event_type="GATE_LOITERING",
                    timestamp=start_ts,
                    end_timestamp=end_ts,
                    object_id=str(object_id),
                    location=str(session[0]["location"]),
                    severity=severity,
                    is_suspicious=True,
                    evidence=evidence,
                )
            )

    return events


def detect_restricted_area_entry(
    df: pd.DataFrame,
    max_gap_minutes: float = 15.0,
) -> list[dict[str, Any]]:
    """Detect unauthorized people entering a restricted area.

    Why: Consolidates consecutive restricted-zone frames per person into one
    clear incident and excludes authorized security officers responding to alerts.
    """
    events: list[dict[str, Any]] = []
    if df.empty:
        return events

    restricted_people = df[
        (df["object_type"].str.lower() == "person")
        & (df["is_restricted_area"] == True)  # noqa: E712
    ].sort_values(["object_id", "timestamp"])

    for object_id, group in restricted_people.groupby("object_id", sort=True):
        first_desc = str(group.iloc[0]["object_description"])
        if _is_security_entity(str(object_id), first_desc):
            continue

        sessions: list[list[pd.Series]] = []
        current_session: list[pd.Series] = []
        for _, row in group.iterrows():
            if not current_session:
                current_session.append(row)
                continue
            gap_minutes = (
                pd.Timestamp(row["timestamp"])
                - pd.Timestamp(current_session[-1]["timestamp"])
            ).total_seconds() / 60.0
            if gap_minutes <= max_gap_minutes and str(row["location"]) == str(
                current_session[-1]["location"]
            ):
                current_session.append(row)
            else:
                sessions.append(current_session)
                current_session = [row]
        if current_session:
            sessions.append(current_session)

        for session in sessions:
            start_ts = pd.Timestamp(session[0]["timestamp"])
            end_ts = pd.Timestamp(session[-1]["timestamp"])
            frame_ids = ", ".join(str(r["frame_id"]) for r in session)
            activities = "; ".join(str(r["activity"]) for r in session)
            avg_conf = sum(float(r["confidence_score"]) for r in session) / len(session)

            evidence = (
                f"Unauthorized person {object_id} ({first_desc}) detected inside "
                f"restricted zone '{session[0]['location']}' across {len(session)} "
                f"frames [{frame_ids}] (avg confidence {avg_conf:.2f}). "
                f"Activities: {activities}."
            )
            events.append(
                _build_event(
                    event_type="RESTRICTED_AREA_ENTRY",
                    timestamp=start_ts,
                    end_timestamp=end_ts,
                    object_id=str(object_id),
                    location=str(session[0]["location"]),
                    severity="CRITICAL",
                    is_suspicious=True,
                    evidence=evidence,
                )
            )

    return events


def detect_unusual_vehicle_stopping(
    df: pd.DataFrame,
    max_gap_minutes: float = 15.0,
) -> list[dict[str, Any]]:
    """Detect vehicles stopping in unusual or unauthorized non-parking zones.

    Why: Normal vehicles stop in Parking Area or Warehouse Loading Bay; this rule
    flags road vehicles stopping on perimeter roads/shoulders or exhibiting
    anomalous cues (e.g., stationary in non-parking zone, headlights off).
    """
    events: list[dict[str, Any]] = []
    if df.empty:
        return events

    candidates: list[pd.Series] = []
    for _, row in df.sort_values("timestamp").iterrows():
        if not _is_road_vehicle(row["object_type"]):
            continue
        if _is_security_entity(row["object_id"], row["object_description"]):
            continue

        loc_lower = str(row["location"]).strip().lower()
        act_lower = str(row["activity"]).strip().lower()

        is_moving = any(
            kw in act_lower for kw in ("exiting", "entering", "driving", "backing")
        )
        if is_moving:
            continue

        is_normal_zone = loc_lower in NORMAL_STOPPING_LOCATIONS
        has_stop_cue = any(kw in act_lower for kw in UNUSUAL_STOPPING_KEYWORDS)
        stopped_outside_zone = (not is_normal_zone) and (
            "stopped" in act_lower or "stationary" in act_lower or "parked" in act_lower
        )
        if has_stop_cue or stopped_outside_zone:
            candidates.append(row)

    if not candidates:
        return events

    cand_df = pd.DataFrame(candidates).sort_values(["object_id", "timestamp"])
    for object_id, group in cand_df.groupby("object_id", sort=True):
        sessions: list[list[pd.Series]] = []
        current_session: list[pd.Series] = []
        for _, row in group.iterrows():
            if not current_session:
                current_session.append(row)
                continue
            gap_minutes = (
                pd.Timestamp(row["timestamp"])
                - pd.Timestamp(current_session[-1]["timestamp"])
            ).total_seconds() / 60.0
            if gap_minutes <= max_gap_minutes and str(row["location"]) == str(
                current_session[-1]["location"]
            ):
                current_session.append(row)
            else:
                sessions.append(current_session)
                current_session = [row]
        if current_session:
            sessions.append(current_session)

        for session in sessions:
            start_ts = pd.Timestamp(session[0]["timestamp"])
            end_ts = pd.Timestamp(session[-1]["timestamp"])
            duration_minutes = (end_ts - start_ts).total_seconds() / 60.0
            frame_ids = ", ".join(str(r["frame_id"]) for r in session)
            activities = "; ".join(str(r["activity"]) for r in session)
            drone_statuses = sorted(
                {str(r["drone_status"]) for r in session if pd.notna(r.get("drone_status"))}
            )
            is_night = start_ts.hour < 5 or start_ts.hour >= 22
            severity = "HIGH" if is_night else "MEDIUM"

            evidence = (
                f"Vehicle {object_id} ({session[0]['object_description']}) stopped "
                f"in non-parking location '{session[0]['location']}' for at least "
                f"{duration_minutes:.1f} minutes across frames [{frame_ids}] "
                f"(drone status: {', '.join(drone_statuses) or 'N/A'}). "
                f"Activities: {activities}."
            )
            events.append(
                _build_event(
                    event_type="UNUSUAL_VEHICLE_STOP",
                    timestamp=start_ts,
                    end_timestamp=end_ts,
                    object_id=str(object_id),
                    location=str(session[0]["location"]),
                    severity=severity,
                    is_suspicious=True,
                    evidence=evidence,
                )
            )

    return events


def detect_all_events(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run all deterministic detectors and return chronologically sorted events.

    Why: Combines all rule-based checks into one sorted event stream with
    unique event_id identifiers ready for database storage and analyst review.
    """
    all_events: list[dict[str, Any]] = []
    all_events.extend(detect_vehicle_entries(df))
    all_events.extend(detect_repeated_vehicle_entries(df))
    all_events.extend(detect_gate_loitering(df))
    all_events.extend(detect_restricted_area_entry(df))
    all_events.extend(detect_unusual_vehicle_stopping(df))

    all_events.sort(key=lambda evt: (evt["timestamp"], evt["event_type"], evt["object_id"]))
    for index, event in enumerate(all_events, start=1):
        event["event_id"] = f"EVT-{index:04d}"

    return all_events

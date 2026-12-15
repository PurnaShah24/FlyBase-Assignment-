"""Drone Security Analyst - Data preprocessing, deterministic event detection, SQLite persistence, and AI reasoning."""

from .agent import (
    GeminiConfigError,
    analyze_uploaded_frame_image,
    answer_followup_question,
    find_relevant_frames,
    generate_one_sentence_summary,
    get_dashboard_metrics,
    get_recommended_action,
    query_events,
    query_observations,
)
from .database import init_database, save_events, save_observations
from .detectors import (
    detect_all_events,
    detect_gate_loitering,
    detect_repeated_vehicle_entries,
    detect_restricted_area_entry,
    detect_unusual_vehicle_stopping,
    detect_vehicle_entries,
)
from .pipeline import run_pipeline
from .preprocessing import (
    load_csv_files,
    merge_frames_and_telemetry,
    parse_timestamps,
    preprocess_datasets,
    validate_and_clean_telemetry,
    validate_and_clean_video_frames,
)

__all__ = [
    "load_csv_files",
    "parse_timestamps",
    "validate_and_clean_video_frames",
    "validate_and_clean_telemetry",
    "merge_frames_and_telemetry",
    "preprocess_datasets",
    "detect_vehicle_entries",
    "detect_repeated_vehicle_entries",
    "detect_gate_loitering",
    "detect_restricted_area_entry",
    "detect_unusual_vehicle_stopping",
    "detect_all_events",
    "init_database",
    "save_observations",
    "save_events",
    "run_pipeline",
    "GeminiConfigError",
    "get_recommended_action",
    "get_dashboard_metrics",
    "query_observations",
    "query_events",
    "find_relevant_frames",
    "generate_one_sentence_summary",
    "answer_followup_question",
    "analyze_uploaded_frame_image",
]

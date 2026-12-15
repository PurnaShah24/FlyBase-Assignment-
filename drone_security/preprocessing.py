"""Data loading, validation, cleaning, and merging for drone security logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_VIDEO_COLUMNS = {
    "frame_id",
    "timestamp",
    "location",
    "object_id",
    "object_type",
    "object_description",
    "activity",
    "confidence_score",
    "is_restricted_area",
}

REQUIRED_TELEMETRY_COLUMNS = {
    "timestamp",
    "latitude",
    "longitude",
    "altitude",
    "battery_percentage",
    "drone_status",
    "speed",
}


class DataValidationError(ValueError):
    """Raised when input CSV files fail schema or structural validation."""


def _validate_required_columns(
    df: pd.DataFrame,
    required_columns: set[str],
    dataset_name: str,
) -> None:
    """Verify that a DataFrame contains all expected schema columns."""
    actual_columns = {str(col).strip() for col in df.columns}
    missing = sorted(required_columns - actual_columns)
    if missing:
        raise DataValidationError(
            f"{dataset_name} is missing required columns: {', '.join(missing)}"
        )


def _normalize_boolean_series(series: pd.Series) -> pd.Series:
    """Convert mixed boolean representations ('True', 'false', 1, True) to bool."""
    truthy_values = {"true", "1", "yes", "y"}

    def _to_bool(value: Any) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in truthy_values

    return series.map(_to_bool)


def load_csv_files(
    video_frames_path: str | Path,
    telemetry_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load video_frames.csv and telemetry.csv into Pandas DataFrames.

    Why: Centralizes file-existence checks, CSV parsing error handling, and
    required-column validation before any downstream processing begins.
    """
    vf_path = Path(video_frames_path)
    tel_path = Path(telemetry_path)

    for label, path in [("video_frames", vf_path), ("telemetry", tel_path)]:
        if not path.exists():
            raise FileNotFoundError(f"Could not find {label} CSV file at: {path}")
        if not path.is_file():
            raise DataValidationError(f"Expected a file path for {label}, got: {path}")

    try:
        video_df = pd.read_csv(vf_path)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"video_frames CSV is empty: {vf_path}") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Failed to parse video_frames CSV: {exc}") from exc

    try:
        telemetry_df = pd.read_csv(tel_path)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"telemetry CSV is empty: {tel_path}") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Failed to parse telemetry CSV: {exc}") from exc

    video_df.columns = [str(col).strip() for col in video_df.columns]
    telemetry_df.columns = [str(col).strip() for col in telemetry_df.columns]

    _validate_required_columns(video_df, REQUIRED_VIDEO_COLUMNS, "video_frames.csv")
    _validate_required_columns(telemetry_df, REQUIRED_TELEMETRY_COLUMNS, "telemetry.csv")

    return video_df, telemetry_df


def parse_timestamps(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    dataset_name: str = "dataset",
) -> tuple[pd.DataFrame, int]:
    """Convert the timestamp column to pandas datetime and sort chronologically.

    Why: Time-based rules (such as 8-minute loitering windows) and timestamp
    merges require genuine datetime objects rather than raw strings, and sorting
    ensures sequential session tracking works reliably.
    """
    if timestamp_col not in df.columns:
        raise DataValidationError(
            f"{dataset_name} does not contain timestamp column '{timestamp_col}'."
        )

    cleaned = df.copy()
    cleaned[timestamp_col] = pd.to_datetime(cleaned[timestamp_col], errors="coerce")

    invalid_count = int(cleaned[timestamp_col].isna().sum())
    if invalid_count > 0:
        cleaned = cleaned.dropna(subset=[timestamp_col])

    if cleaned.empty:
        raise DataValidationError(
            f"{dataset_name} contains no valid timestamps after parsing."
        )

    cleaned = cleaned.sort_values(timestamp_col).reset_index(drop=True)
    return cleaned, invalid_count


def validate_and_clean_video_frames(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate missing values, types, and duplicate records in video_frames.

    Why: Prevents broken detections caused by missing IDs/locations, string
    booleans ('True'/'False'), invalid confidence scores, or duplicate frames
    that would inflate entry counts and dwell times.
    """
    cleaned = df.copy()

    string_cols = [
        "frame_id",
        "location",
        "object_id",
        "object_type",
        "object_description",
        "activity",
    ]
    for col in string_cols:
        cleaned[col] = cleaned[col].where(cleaned[col].notna(), None)
        cleaned[col] = cleaned[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )
        cleaned.loc[cleaned[col] == "", col] = None

    missing_before = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}

    cleaned, invalid_timestamps = parse_timestamps(
        cleaned, timestamp_col="timestamp", dataset_name="video_frames.csv"
    )

    critical_cols = ["frame_id", "timestamp", "location", "object_id", "object_type", "activity"]
    rows_before_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=critical_cols)
    dropped_missing_critical = rows_before_drop - len(cleaned)

    cleaned["object_description"] = cleaned["object_description"].fillna(
        "No description available"
    )
    cleaned["is_restricted_area"] = _normalize_boolean_series(
        cleaned["is_restricted_area"]
    )
    cleaned["confidence_score"] = pd.to_numeric(
        cleaned["confidence_score"], errors="coerce"
    )
    invalid_confidence = int(cleaned["confidence_score"].isna().sum())
    cleaned["confidence_score"] = cleaned["confidence_score"].fillna(0.0).clip(0.0, 1.0)

    before_exact_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_duplicates_removed = before_exact_dedup - len(cleaned)

    before_frame_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["frame_id"], keep="first")
    duplicate_frame_ids_removed = before_frame_dedup - len(cleaned)

    cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)

    report = {
        "input_rows": len(df),
        "output_rows": len(cleaned),
        "missing_values_detected": missing_before,
        "invalid_timestamps_removed": invalid_timestamps,
        "rows_dropped_missing_critical": dropped_missing_critical,
        "invalid_confidence_filled": invalid_confidence,
        "exact_duplicates_removed": exact_duplicates_removed,
        "duplicate_frame_ids_removed": duplicate_frame_ids_removed,
    }
    return cleaned, report


def validate_and_clean_telemetry(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate missing values, numeric ranges, and duplicates in telemetry.

    Why: Ensures GPS coordinates, altitude, battery, and speed are numeric,
    drops unusable rows, and deduplicates by timestamp so merging with video
    frames never creates duplicate observation rows.
    """
    cleaned = df.copy()
    cleaned["drone_status"] = cleaned["drone_status"].where(
        cleaned["drone_status"].notna(), None
    )
    cleaned["drone_status"] = cleaned["drone_status"].map(
        lambda x: x.strip() if isinstance(x, str) else x
    )
    cleaned.loc[cleaned["drone_status"] == "", "drone_status"] = None

    missing_before = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}

    cleaned, invalid_timestamps = parse_timestamps(
        cleaned, timestamp_col="timestamp", dataset_name="telemetry.csv"
    )

    numeric_cols = ["latitude", "longitude", "altitude", "battery_percentage", "speed"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    rows_before_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=["timestamp", "latitude", "longitude"])
    dropped_missing_coords = rows_before_drop - len(cleaned)

    cleaned["drone_status"] = cleaned["drone_status"].fillna("Unknown")
    cleaned["altitude"] = cleaned["altitude"].clip(lower=0.0)
    cleaned["battery_percentage"] = cleaned["battery_percentage"].clip(0.0, 100.0)
    cleaned["speed"] = cleaned["speed"].clip(lower=0.0)

    before_exact_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_duplicates_removed = before_exact_dedup - len(cleaned)

    before_ts_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["timestamp"], keep="first")
    duplicate_timestamps_removed = before_ts_dedup - len(cleaned)

    cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)

    report = {
        "input_rows": len(df),
        "output_rows": len(cleaned),
        "missing_values_detected": missing_before,
        "invalid_timestamps_removed": invalid_timestamps,
        "rows_dropped_missing_coords": dropped_missing_coords,
        "exact_duplicates_removed": exact_duplicates_removed,
        "duplicate_timestamps_removed": duplicate_timestamps_removed,
    }
    return cleaned, report


def merge_frames_and_telemetry(
    video_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Merge cleaned video frame observations with drone telemetry on timestamp.

    Why: Enriches each visual observation with the drone's GPS location,
    altitude, battery, status, and speed at that exact timestamp using a left
    join so no video observations are silently lost if telemetry has gaps.
    """
    merged = pd.merge(
        video_df,
        telemetry_df,
        on="timestamp",
        how="left",
        validate="many_to_one",
    )
    merged = merged.sort_values(["timestamp", "frame_id"]).reset_index(drop=True)
    unmatched_telemetry = int(merged["latitude"].isna().sum())
    return merged, unmatched_telemetry


def preprocess_datasets(
    video_frames_path: str | Path,
    telemetry_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full loading, validation, cleaning, and merging workflow.

    Why: Provides a single clean entry point returning both the analysis-ready
    merged DataFrame and a transparent data-quality audit dictionary.
    """
    raw_video, raw_telemetry = load_csv_files(video_frames_path, telemetry_path)
    clean_video, video_report = validate_and_clean_video_frames(raw_video)
    clean_telemetry, telemetry_report = validate_and_clean_telemetry(raw_telemetry)
    merged_df, unmatched_telemetry = merge_frames_and_telemetry(
        clean_video, clean_telemetry
    )

    quality_report = {
        "video_frames": video_report,
        "telemetry": telemetry_report,
        "merged_rows": len(merged_df),
        "unmatched_telemetry_rows": unmatched_telemetry,
    }
    return merged_df, quality_report

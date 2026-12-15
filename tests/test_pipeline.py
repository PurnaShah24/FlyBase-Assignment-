"""Unit tests for drone security preprocessing, event detection, and SQLite storage."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pandas as pd

from drone_security.agent import (
    GeminiConfigError,
    find_relevant_frames,
    generate_one_sentence_summary,
    get_dashboard_metrics,
    get_recommended_action,
    query_events,
    query_observations,
)

from drone_security.detectors import (
    detect_all_events,
    detect_gate_loitering,
    detect_repeated_vehicle_entries,
    detect_restricted_area_entry,
    detect_unusual_vehicle_stopping,
    detect_vehicle_entries,
)
from drone_security.database import (
    get_dashboard_metrics as database_dashboard_metrics,
    query_events as database_query_events,
    query_observations as database_query_observations,
)
from drone_security.pipeline import run_pipeline
from drone_security.preprocessing import (
    DataValidationError,
    load_csv_files,
    merge_frames_and_telemetry,
    validate_and_clean_telemetry,
    validate_and_clean_video_frames,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestPreprocessing(unittest.TestCase):
    """Tests for CSV loading, validation, cleaning, and timestamp merging."""

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_csv_files("nonexistent_frames.csv", DATA_DIR / "telemetry.csv")

    def test_missing_required_column_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_vf = Path(tmpdir) / "bad_vf.csv"
            bad_vf.write_text("frame_id,timestamp\nFRM-1,2026-12-13 00:00:00\n")
            with self.assertRaises(DataValidationError):
                load_csv_files(bad_vf, DATA_DIR / "telemetry.csv")

    def test_cleaning_handles_duplicates_and_missing_values(self) -> None:
        raw_vf = pd.DataFrame(
            [
                {
                    "frame_id": "FRM-1",
                    "timestamp": "2026-12-13 08:00:00",
                    "location": "Main Gate",
                    "object_id": "VEH-1",
                    "object_type": "Car",
                    "object_description": None,
                    "activity": "Entering main gate",
                    "confidence_score": "0.95",
                    "is_restricted_area": "False",
                },
                {
                    "frame_id": "FRM-1",  # duplicate frame_id
                    "timestamp": "2026-12-13 08:00:00",
                    "location": "Main Gate",
                    "object_id": "VEH-1",
                    "object_type": "Car",
                    "object_description": "Blue car",
                    "activity": "Entering main gate",
                    "confidence_score": "0.95",
                    "is_restricted_area": "False",
                },
                {
                    "frame_id": "FRM-2",
                    "timestamp": "not-a-timestamp",  # invalid timestamp
                    "location": "Main Gate",
                    "object_id": "VEH-2",
                    "object_type": "Car",
                    "object_description": "Red car",
                    "activity": "Entering main gate",
                    "confidence_score": "0.90",
                    "is_restricted_area": "False",
                },
            ]
        )
        cleaned, report = validate_and_clean_video_frames(raw_vf)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report["invalid_timestamps_removed"], 1)
        self.assertEqual(report["duplicate_frame_ids_removed"], 1)
        self.assertEqual(cleaned.iloc[0]["object_description"], "No description available")
        self.assertFalse(bool(cleaned.iloc[0]["is_restricted_area"]))

    def test_telemetry_deduplicates_timestamps_and_merges_cleanly(self) -> None:
        raw_tel = pd.DataFrame(
            [
                {
                    "timestamp": "2026-12-13 08:00:00",
                    "latitude": 37.4211,
                    "longitude": -122.0840,
                    "altitude": 25.0,
                    "battery_percentage": 105.0,  # out of bounds -> clipped to 100
                    "drone_status": "Patrolling",
                    "speed": 5.0,
                },
                {
                    "timestamp": "2026-12-13 08:00:00",  # duplicate timestamp
                    "latitude": 37.4212,
                    "longitude": -122.0841,
                    "altitude": 26.0,
                    "battery_percentage": 90.0,
                    "drone_status": "Patrolling",
                    "speed": 5.1,
                },
            ]
        )
        cleaned_tel, report = validate_and_clean_telemetry(raw_tel)
        self.assertEqual(len(cleaned_tel), 1)
        self.assertEqual(report["duplicate_timestamps_removed"], 1)
        self.assertEqual(float(cleaned_tel.iloc[0]["battery_percentage"]), 100.0)

        raw_vf = pd.DataFrame(
            [
                {
                    "frame_id": "FRM-10",
                    "timestamp": "2026-12-13 08:00:00",
                    "location": "Main Gate",
                    "object_id": "VEH-1",
                    "object_type": "Car",
                    "object_description": "Silver sedan",
                    "activity": "Entering main gate",
                    "confidence_score": 0.95,
                    "is_restricted_area": False,
                }
            ]
        )
        cleaned_vf, _ = validate_and_clean_video_frames(raw_vf)
        merged, unmatched = merge_frames_and_telemetry(cleaned_vf, cleaned_tel)
        self.assertEqual(len(merged), 1)
        self.assertEqual(unmatched, 0)
        self.assertEqual(float(merged.iloc[0]["latitude"]), 37.4211)


class TestDetectors(unittest.TestCase):
    """Tests for deterministic event detection rules and false-positive guards."""

    def _make_df(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def test_normal_person_walking_in_parking_is_not_flagged(self) -> None:
        df = self._make_df(
            [
                {
                    "frame_id": "FRM-1",
                    "timestamp": "2026-12-13 07:55:00",
                    "location": "Parking Area",
                    "object_id": "PER-EMP-001",
                    "object_type": "Person",
                    "object_description": "Employee in blue polo",
                    "activity": "Walking normally across parking area",
                    "confidence_score": 0.94,
                    "is_restricted_area": False,
                    "drone_status": "Patrolling",
                },
                {
                    "frame_id": "FRM-2",
                    "timestamp": "2026-12-13 08:10:00",
                    "location": "Parking Area",
                    "object_id": "PER-EMP-001",
                    "object_type": "Person",
                    "object_description": "Employee in blue polo",
                    "activity": "Walking normally to office",
                    "confidence_score": 0.94,
                    "is_restricted_area": False,
                    "drone_status": "Patrolling",
                },
            ]
        )
        events = detect_all_events(df)
        self.assertEqual(events, [])

    def test_security_officer_in_restricted_zone_is_excluded(self) -> None:
        df = self._make_df(
            [
                {
                    "frame_id": "FRM-1",
                    "timestamp": "2026-12-13 22:32:10",
                    "location": "Restricted Server Annex",
                    "object_id": "PER-SEC-001",
                    "object_type": "Person",
                    "object_description": "Security officer in reflective vest",
                    "activity": "Responding to restricted zone intrusion alert",
                    "confidence_score": 0.95,
                    "is_restricted_area": True,
                    "drone_status": "Returning to Dock",
                }
            ]
        )
        self.assertEqual(detect_restricted_area_entry(df), [])

    def test_gate_loitering_requires_more_than_8_minutes(self) -> None:
        df_short = self._make_df(
            [
                {
                    "frame_id": "FRM-1",
                    "timestamp": "2026-12-13 00:00:00",
                    "location": "Main Gate",
                    "object_id": "PER-UNK-1",
                    "object_type": "Person",
                    "object_description": "Person in dark jacket",
                    "activity": "Loitering near main gate",
                    "confidence_score": 0.90,
                    "is_restricted_area": False,
                    "drone_status": "Hovering",
                },
                {
                    "frame_id": "FRM-2",
                    "timestamp": "2026-12-13 00:06:00",
                    "location": "Main Gate",
                    "object_id": "PER-UNK-1",
                    "object_type": "Person",
                    "object_description": "Person in dark jacket",
                    "activity": "Loitering near main gate",
                    "confidence_score": 0.90,
                    "is_restricted_area": False,
                    "drone_status": "Hovering",
                },
            ]
        )
        self.assertEqual(detect_gate_loitering(df_short), [])

    def test_repeated_vehicle_entry_and_normal_parking_not_flagged_as_unusual(self) -> None:
        df = self._make_df(
            [
                {
                    "frame_id": "FRM-1",
                    "timestamp": "2026-12-13 08:30:00",
                    "location": "Main Gate",
                    "object_id": "VEH-TRK-001",
                    "object_type": "Truck",
                    "object_description": "Blue box truck",
                    "activity": "Entering main gate",
                    "confidence_score": 0.97,
                    "is_restricted_area": False,
                    "drone_status": "Patrolling",
                },
                {
                    "frame_id": "FRM-2",
                    "timestamp": "2026-12-13 08:35:00",
                    "location": "Warehouse Loading Bay",
                    "object_id": "VEH-TRK-001",
                    "object_type": "Truck",
                    "object_description": "Blue box truck",
                    "activity": "Parked at loading bay 2",
                    "confidence_score": 0.96,
                    "is_restricted_area": False,
                    "drone_status": "Patrolling",
                },
                {
                    "frame_id": "FRM-3",
                    "timestamp": "2026-12-13 14:10:00",
                    "location": "Main Gate",
                    "object_id": "VEH-TRK-001",
                    "object_type": "Truck",
                    "object_description": "Blue box truck",
                    "activity": "Entering main gate",
                    "confidence_score": 0.98,
                    "is_restricted_area": False,
                    "drone_status": "Patrolling",
                },
            ]
        )
        entries = detect_vehicle_entries(df)
        repeated = detect_repeated_vehicle_entries(df)
        unusual = detect_unusual_vehicle_stopping(df)
        self.assertEqual(len(entries), 2)
        self.assertFalse(entries[0]["is_suspicious"])
        self.assertEqual(len(repeated), 1)
        self.assertEqual(repeated[0]["object_id"], "VEH-TRK-001")
        self.assertEqual(unusual, [])

    def test_full_dataset_pipeline_and_sqlite_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_drone_security.db"
            result = run_pipeline(
                video_frames_path=DATA_DIR / "video_frames.csv",
                telemetry_path=DATA_DIR / "telemetry.csv",
                db_path=db_path,
            )

            self.assertEqual(result["observations_saved"], 67)
            self.assertEqual(result["quality_report"]["unmatched_telemetry_rows"], 0)

            events = result["events"]
            event_types = {e["event_type"] for e in events}
            self.assertIn("VEHICLE_ENTRY", event_types)
            self.assertIn("REPEATED_VEHICLE_ENTRY", event_types)
            self.assertIn("GATE_LOITERING", event_types)
            self.assertIn("RESTRICTED_AREA_ENTRY", event_types)
            self.assertIn("UNUSUAL_VEHICLE_STOP", event_types)

            # Exactly 3 suspicious incidents in the provided dataset:
            # PER-UNK-007 loitering, VEH-CAR-009 unusual stop, PER-UNK-008 intrusion
            suspicious = [e for e in events if e["is_suspicious"]]
            self.assertEqual(len(suspicious), 3)
            self.assertEqual(
                {e["object_id"] for e in suspicious},
                {"PER-UNK-007", "VEH-CAR-009", "PER-UNK-008"},
            )

            # Verify repeated entry detected for blue truck VEH-TRK-001
            repeated = [e for e in events if e["event_type"] == "REPEATED_VEHICLE_ENTRY"]
            self.assertEqual(len(repeated), 1)
            self.assertEqual(repeated[0]["object_id"], "VEH-TRK-001")

            # Verify SQLite persistence
            with closing(sqlite3.connect(db_path)) as conn:
                obs_count = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
                evt_count = conn.execute("SELECT COUNT(*) FROM security_events").fetchone()[0]
                self.assertEqual(obs_count, 67)
                self.assertEqual(evt_count, len(events))


class TestAgentQueries(unittest.TestCase):
    """Tests for SQLite query filters, recommendations, and Gemini key guards."""

    def test_query_observations_and_events_from_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "agent_test.db"
            run_pipeline(
                video_frames_path=DATA_DIR / "video_frames.csv",
                telemetry_path=DATA_DIR / "telemetry.csv",
                db_path=db_path,
            )

            metrics = get_dashboard_metrics(db_path)
            self.assertEqual(metrics["total_frames"], 67)
            self.assertEqual(metrics["suspicious_events"], 3)
            self.assertEqual(database_dashboard_metrics(db_path), metrics)

            truck_obs = query_observations(db_path, object_type="Truck")
            self.assertEqual(len(truck_obs), 10)
            self.assertTrue((truck_obs["object_type"] == "Truck").all())
            self.assertEqual(
                len(database_query_observations(db_path, object_type="Truck")),
                len(truck_obs),
            )

            suspicious_events = query_events(db_path, suspicious_only=True)
            self.assertEqual(len(suspicious_events), 3)
            self.assertTrue(all(len(a) > 10 for a in suspicious_events["recommended_action"]))
            self.assertEqual(
                len(database_query_events(db_path, suspicious_only=True)),
                len(suspicious_events),
            )

            relevant = find_relevant_frames("midnight main gate loitering", db_path)
            self.assertFalse(relevant.empty)
            self.assertIn("PER-UNK-007", set(relevant["object_id"]))

            self.assertIn("security", get_recommended_action("GATE_LOITERING", "HIGH").lower())

            prev_key = os.environ.pop("GEMINI_API_KEY", None)
            try:
                with self.assertRaises(GeminiConfigError):
                    generate_one_sentence_summary(db_path, api_key="")
            finally:
                if prev_key is not None:
                    os.environ["GEMINI_API_KEY"] = prev_key


if __name__ == "__main__":
    unittest.main()

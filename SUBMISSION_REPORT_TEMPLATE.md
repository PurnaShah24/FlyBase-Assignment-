# FlytBase Agentic AI Engineer Assignment — Engineering Report Template

> **Instructions**: Copy this content into Google Docs, add 2–3 screenshots of your deployed Streamlit dashboard + architecture diagram, export/share as **"Anyone with the link -> Viewer"**, and submit the Drive link.

---

## 1. Feature Spec

### Value to a Property Owner
Commercial warehouses and gated facilities generate hours of continuous drone video and telemetry each day, yet human operators only need timely answers to two questions: **"What happened today?"** and **"What requires immediate action?"** The Drone Security Analyst Agent automates 24/7 situational awareness by indexing every video frame with synchronized GPS/battery telemetry, surfacing high-precision security alerts in real time, and allowing operators to interrogate the day's patrol history in plain English.

### Key Requirements
1. **Multimodal Ingestion & Synchronization**: Ingest drone video-frame detections and flight telemetry, clean anomalies, and align both streams chronologically by timestamp.
2. **Frame-by-Frame Indexing & Deterministic Alerting**: Index every observation in SQLite for instant filtering by time/object/zone, and trigger structured, auditable alerts (loitering > 8 min, restricted-zone breach, unusual vehicle stopping, repeated vehicle entries) without flagging normal workers or patrols.
3. **Agentic Summarization & Investigation**: Generate a one-sentence daily briefing, provide actionable response recommendations, and answer follow-up investigator questions grounded in indexed frame IDs.

---

## 2. System Architecture

```text
  [video_frames.csv] + [telemetry.csv]   (or Live Custom Upload)
                  │
                  ▼
    1. Preprocessing & Validation (Pandas)
       - Datetime parsing & chronological sort
       - Missing-value & duplicate frame/timestamp guards
       - Many-to-one timestamp merge
                  │
                  ▼
    2. Deterministic Security Engine (Python)
       - Vehicle Entry & Repeated Entry (object_id)
       - Gate Loitering (> 8 min session window)
       - Restricted Zone Entry (excludes PER-SEC-* patrols)
       - Unusual Vehicle Stop (excludes Parking/Loading Bay)
                  │
                  ▼
    3. Frame-by-Frame Index (SQLite: drone_security.db)
       - Table: observations (indexed by timestamp, object_id)
       - Table: security_events (indexed by severity, event_type)
                  │
                  ▼
    4. Agentic Reasoning + Dashboard (Gemini + Streamlit)
       - One-sentence AI executive summary
       - Follow-up Q&A grounded in SQLite retrieval
       - Multimodal Frame Vision Inspector
       - GPS Map, Battery Chart & Live Replay Slider
```

---

## 3. Assumptions & Tool Choices

- **Hybrid Deterministic + LLM Design**: Deterministic Python rules handle safety-critical alerts (zero hallucination, predictable latency, easy unit testing), while the LLM (`gemini-4-hydrogen` via `google-genai`) handles synthesis, one-sentence summarization, follow-up Q&A, and ad-hoc image frame inspection.
- **SQLite Indexing**: Chosen for zero-configuration local/cloud deployment, ACID transactions, and indexed SQL filtering (`timestamp`, `object_id`, `severity`) before passing compact context to the LLM.
- **Simulated 24-Hour Dataset**: Created 67 aligned observations across 17 realistic drone battery sorties (`00:04:15` to `23:51:30`), balancing routine traffic (employees, forklift loading, security rounds, blue truck `VEH-TRK-001` entering twice) with 3 suspicious incidents.

---

## 4. Testing, Edge Cases & Bugs Caught

I built a 10-test `unittest` suite (`tests/test_pipeline.py`) covering schema validation, duplicate deduplication, false-positive guards, full-pipeline accuracy, and SQLite retrieval:

1. **False Positive on Moving Vehicle (`4 != 3` suspicious events)**: Initially, checking `"headlights off"` inside `object_description` caused `FRM-0013` (*"Exiting main gate at elevated speed"* for `VEH-CAR-009`) to trigger a second `UNUSUAL_VEHICLE_STOP` alert. Fixing the rule to inspect `activity` only and exclude moving actions (`exiting`, `entering`, `driving`, `backing`) resolved the bug.
2. **Authorized Personnel Exclusion**: `FRM-0065` records security officer `PER-SEC-001` entering `Restricted Server Annex` (`is_restricted_area=True`) while responding to the intrusion. Excluding `PER-SEC-*` / `VEH-SEC-*` identifiers prevented a false intrusion alert on the responder.
3. **Windows SQLite File-Lock Cleanup (`WinError 32`)**: Python's `with sqlite3.connect(...) as conn:` commits transactions but does not close file handles. Wrapping connections with `contextlib.closing(...)` fixed temporary database cleanup failures on Windows.

---

## 5. Results (24-Hour Monitoring Output)

- **Indexed Frames**: `67 / 67` aligned 1:1 with GPS & drone telemetry (`0` unmatched rows).
- **Suspicious Alerts Detected (3)**:
  1. `HIGH` — `GATE_LOITERING`: `PER-UNK-007` near `Main Gate` for `11.8` minutes (`00:04:15`–`00:16:05`, `FRM-0001`–`FRM-0005`).
  2. `HIGH` — `UNUSUAL_VEHICLE_STOP`: `VEH-CAR-009` stopped on `Service Road East` for `4.5` minutes (`03:15:40`–`03:20:10`, `FRM-0011`–`FRM-0012`).
  3. `CRITICAL` — `RESTRICTED_AREA_ENTRY`: `PER-UNK-008` inside `Restricted Server Annex` (`22:24:10`–`22:29:15`, `FRM-0062`–`FRM-0064`).
- **Routine Tracking**: `VEH-TRK-001` (`Blue Ford F-650 box truck`) logged entering twice (`08:32:10` and `14:12:05`, `REPEATED_VEHICLE_ENTRY`, severity `LOW`), while employees in the parking area and forklift operations triggered **0** false alerts.

---

## 6. How I Used AI Tools (Process)

- Used AI iteratively as an engineering partner—not as a one-shot generator:
  1. Defined the 8 property monitoring scenarios first and generated aligned `video_frames.csv` + `telemetry.csv` datasets, verifying battery physics across sorties.
  2. Inspected column names and semantic edge cases *before* writing detection code.
  3. Directed AI to build modular `preprocessing.py`, `detectors.py`, `database.py`, `agent.py`, and `app.py`, then ran `unittest` locally on Windows to catch and fix real logic and file-locking bugs.

---

## 7. Scalability & Next Steps

To scale from a single-drone CSV prototype to a multi-site production fleet:
1. **Live Ingestion**: Replace CSV ingestion with RTSP/WebRTC video streams + MQTT/MAVLink telemetry into Kafka or Redis Streams.
2. **Edge/Cloud VLM Pipeline**: Run lightweight object tracking (YOLO + ByteTrack) at the edge/dock to trigger VLM frame captioning only on motion/ROI changes, reducing token cost by >90%.
3. **Production Storage & Semantic Search**: Migrate SQLite to **PostgreSQL + TimescaleDB** for time-series telemetry and **pgvector** for embedding-based visual search across thousands of hours of footage.
4. **Multi-Drone Fleet Dispatch**: Connect `RESTRICTED_AREA_ENTRY` alerts to FlytBase autonomous drone dispatch APIs so nearby docked drones automatically launch and track intruders.

---

## 5–8 Minute Video Walkthrough Script (80% Demo / 20% Process)

- **0:00 – 0:45 (Intro + Live App Overview)**: Introduce the Drone Security Analyst Agent and open your **deployed public Streamlit URL**.
- **0:45 – 2:30 (Alerts & Summary Demo)**: Click **Generate AI Summary**, walk through the 3 suspicious alerts (`CRITICAL` restricted zone breach, `HIGH` midnight loitering, `HIGH` unusual stop) and contrast them with routine logs (`VEH-TRK-001` entering twice).
- **2:30 – 4:15 (Frame Index, Telemetry Map & Live Replay)**: Filter frames by `"Truck"` and `"Main Gate"`, show the GPS map and battery sortie chart, scrub the **Live Frame Replay** slider, and optionally upload a test image in **Live Frame Vision Inspector**.
- **4:15 – 5:30 (Follow-Up Q&A & Scalability)**: Ask *"What objects were in the video?"* and *"Why was the midnight loitering alert triggered?"*, showing frame citations; briefly explain how SQLite + deterministic rules + Gemini scale to live RTSP + TimescaleDB/pgvector.
- **5:30 – 7:00 (Your Process — 20%)**: Switch to your IDE/terminal, show your data design, explain the bugs caught during `python -m unittest discover -s tests -v` (`headlights off` false stop + Windows `WinError 32`), and wrap up.

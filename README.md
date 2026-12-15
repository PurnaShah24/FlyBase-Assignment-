# Drone Security Analyst Agent

A hybrid AI + deterministic prototype for autonomous docked-drone property monitoring, built for the **FlytBase Hiring Assignment (Agentic AI Engineer)**.

## Architecture

1. **Data Preprocessing (`drone_security/preprocessing.py`)**:
   - Loads `data/video_frames.csv` and `data/telemetry.csv` using Pandas.
   - Validates schemas, normalizes booleans/numeric ranges, removes invalid timestamps & duplicates, and merges visual frames with GPS/battery telemetry on `timestamp`.
2. **Deterministic Event Detection (`drone_security/detectors.py`)**:
   - **Vehicle Entry & Repeated Entries (`VEHICLE_ENTRY`, `REPEATED_VEHICLE_ENTRY`)**: Logs gate entries and detects recurring visits by `object_id` (e.g., blue truck `VEH-TRK-001` entering twice).
   - **Midnight Gate Loitering (`GATE_LOITERING`)**: Detects non-security individuals loitering at `Main Gate` for `> 8` minutes (`PER-UNK-007`).
   - **Restricted Area Intrusion (`RESTRICTED_AREA_ENTRY`)**: Flags unauthorized entries into `is_restricted_area = True` zones (`PER-UNK-008`) while excluding responding security officers (`PER-SEC-001`).
   - **Unusual Vehicle Stopping (`UNUSUAL_VEHICLE_STOP`)**: Flags vehicles stopping in non-parking perimeter zones (`VEH-CAR-009` on `Service Road East`).
3. **SQLite Frame & Event Index (`drone_security/database.py`)**:
   - Indexes all 67 merged frames and structured events in `data/drone_security.db` for fast querying by time, location, object ID, or keyword.
4. **AI Reasoning & Dashboard (`drone_security/agent.py`, `app.py`)**:
   - **One-Sentence Summary**: Synthesizes 24h patrol findings using Gemini (`gemini-4-hydrogen`).
   - **Follow-Up Q&A**: Answers natural-language analyst queries grounded directly in SQLite rows with frame citations.
   - **Live Frame Vision Inspector**: Captions uploaded camera frames and evaluates security risk.
   - **Telemetry Map, Battery Timeline & Replay Slider**: Visualizes property GPS coverage and steps frame-by-frame through the patrol.

## Local Setup & Run

```bash
pip install -r requirements.txt
python -m drone_security.pipeline
python -m unittest discover -s tests -v
streamlit run app.py
```

Set `GEMINI_API_KEY` in your environment (or Streamlit Cloud **Secrets**) to enable the AI summary, Q&A, and frame vision tabs:

```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-api-key"
streamlit run app.py
```
"# FlyBase-Assignment-" 

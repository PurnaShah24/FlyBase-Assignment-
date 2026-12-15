"""Streamlit dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from drone_security.agent import (
    GeminiConfigError,
    analyze_uploaded_frame_image,
    answer_followup_question,
    generate_one_sentence_summary,
    get_dashboard_metrics,
    query_events,
    query_observations,
)
from drone_security.pipeline import run_pipeline

DATA_DIR = Path("data")
DEFAULT_FRAMES_PATH = DATA_DIR / "video_frames.csv"
DEFAULT_TELEMETRY_PATH = DATA_DIR / "telemetry.csv"
DEFAULT_DB_PATH = DATA_DIR / "drone_security.db"


def _sync_streamlit_secrets() -> None:
    """Copy Streamlit Cloud Secrets into os.environ when available."""
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # Running locally without secrets.toml is valid; env vars are used directly.
        pass


def _ensure_database(db_path: Path) -> None:
    """Build the SQLite database on initial startup if it does not exist."""
    if not db_path.exists():
        summary = run_pipeline(DEFAULT_FRAMES_PATH, DEFAULT_TELEMETRY_PATH, db_path)
        st.session_state["last_quality_report"] = summary["quality_report"]


def _severity_badge(severity: str) -> str:
    badges = {
        "CRITICAL": "🔴 CRITICAL",
        "HIGH": "🟠 HIGH",
        "MEDIUM": "🟡 MEDIUM",
        "LOW": "🔵 LOW",
        "INFO": "⚪ INFO",
    }
    return badges.get(severity, severity)


def main() -> None:
    st.set_page_config(
        page_title="Drone Security Analyst Agent",
        page_icon="🛸",
        layout="wide",
    )
    _sync_streamlit_secrets()

    if "active_db_path" not in st.session_state:
        st.session_state["active_db_path"] = str(DEFAULT_DB_PATH)
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    if "ai_summary" not in st.session_state:
        st.session_state["ai_summary"] = ""

    active_db = Path(st.session_state["active_db_path"])
    if active_db == DEFAULT_DB_PATH:
        _ensure_database(active_db)

    # --- Sidebar: Data Source & Filters ---
    with st.sidebar:
        st.title("🛸 Control Center")
        st.caption("Hybrid Deterministic Rules + Gemini Analyst")

        if st.button("Re-run Default 24h Pipeline", use_container_width=True):
            summary = run_pipeline(
                DEFAULT_FRAMES_PATH, DEFAULT_TELEMETRY_PATH, DEFAULT_DB_PATH
            )
            st.session_state["active_db_path"] = str(DEFAULT_DB_PATH)
            st.session_state["last_quality_report"] = summary["quality_report"]
            st.session_state["ai_summary"] = ""
            st.success(
                f"Indexed {summary['observations_saved']} frames and "
                f"{summary['events_saved']} events."
            )
            active_db = DEFAULT_DB_PATH

        with st.expander("Upload Custom CSVs (Dynamic Test)"):
            uploaded_vf = st.file_uploader("video_frames.csv", type=["csv"], key="vf_up")
            uploaded_tel = st.file_uploader("telemetry.csv", type=["csv"], key="tel_up")
            if st.button("Process Uploaded Datasets", use_container_width=True):
                if uploaded_vf is None or uploaded_tel is None:
                    st.warning("Upload both video_frames.csv and telemetry.csv.")
                else:
                    try:
                        upload_dir = Path(tempfile.gettempdir()) / "drone_security_upload"
                        upload_dir.mkdir(parents=True, exist_ok=True)
                        vf_tmp = upload_dir / "video_frames.csv"
                        tel_tmp = upload_dir / "telemetry.csv"
                        db_tmp = upload_dir / "custom_security.db"
                        vf_tmp.write_bytes(uploaded_vf.getvalue())
                        tel_tmp.write_bytes(uploaded_tel.getvalue())

                        summary = run_pipeline(vf_tmp, tel_tmp, db_tmp)
                        st.session_state["active_db_path"] = str(db_tmp)
                        st.session_state["last_quality_report"] = summary["quality_report"]
                        st.session_state["ai_summary"] = ""
                        st.session_state["qa_history"] = []
                        active_db = db_tmp
                        st.success(
                            f"Loaded {summary['observations_saved']} frames "
                            f"({summary['suspicious_events_count']} suspicious alerts)."
                        )
                    except Exception as exc:
                        st.error(f"Validation failed: {exc}")

        st.divider()
        all_obs = query_observations(active_db)
        locations = ["All"] + sorted(all_obs["location"].unique().tolist()) if not all_obs.empty else ["All"]
        obj_types = ["All"] + sorted(all_obs["object_type"].unique().tolist()) if not all_obs.empty else ["All"]

        st.subheader("Frame Index Filters")
        search_text = st.text_input(
            "Search keyword / Object ID",
            placeholder="e.g. Truck, VEH-TRK-001, loitering",
        )
        selected_location = st.selectbox("Location", locations)
        selected_obj_type = st.selectbox("Object Type", obj_types)
        restricted_only = st.checkbox("Restricted Area Only", value=False)

        min_ts = str(all_obs["timestamp"].min()) if not all_obs.empty else ""
        max_ts = str(all_obs["timestamp"].max()) if not all_obs.empty else ""
        start_time = st.text_input("Start Timestamp", value=min_ts)
        end_time = st.text_input("End Timestamp", value=max_ts)

    # --- Header & KPIs ---
    st.title("Drone Security Analyst Agent")
    st.caption(
        "Autonomous docked-drone surveillance monitor indexing video observations, "
        "GPS telemetry, deterministic security alerts, and AI analyst insights."
    )

    metrics = get_dashboard_metrics(active_db)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Indexed Frames", metrics["total_frames"])
    col2.metric("Suspicious Alerts", metrics["suspicious_events"])
    col3.metric("Total Logged Events", metrics["total_events"])
    col4.metric("Unique Tracked Objects", metrics["unique_objects"])
    col5.metric(
        "Battery Range",
        f"{metrics['min_battery']:.0f}% – {metrics['max_battery']:.0f}%",
    )

    # --- One-Sentence AI Summary Banner ---
    summary_col, btn_col = st.columns([5, 1])
    with btn_col:
        st.write("")
        generate_summary_clicked = st.button(
            "Generate AI Summary", use_container_width=True
        )

    if generate_summary_clicked:
        with st.spinner("Generating one-sentence patrol summary..."):
            try:
                st.session_state["ai_summary"] = generate_one_sentence_summary(active_db)
            except GeminiConfigError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Gemini summary request failed: {exc}")

    with summary_col:
        if st.session_state["ai_summary"]:
            st.info(f"**AI One-Sentence Summary:** {st.session_state['ai_summary']}")
        else:
            st.info(
                "**AI One-Sentence Summary:** Click **Generate AI Summary** to synthesize "
                "all 24-hour patrol logs and alerts using Gemini."
            )

    # --- Main Navigation Tabs ---
    tab_alerts, tab_index, tab_telemetry, tab_qa = st.tabs(
        [
            "🚨 Alerts & Recommendations",
            "🗂️ Frame-by-Frame Index",
            "🛰️ Telemetry, Map & Replay",
            "🤖 AI Analyst Q&A & Vision",
        ]
    )

    # --- Tab 1: Alerts & Recommendations ---
    with tab_alerts:
        events_df = query_events(active_db)
        suspicious_df = events_df[events_df["is_suspicious"]] if not events_df.empty else events_df
        routine_df = events_df[~events_df["is_suspicious"]] if not events_df.empty else events_df

        st.subheader(f"Suspicious Security Incidents ({len(suspicious_df)})")
        if suspicious_df.empty:
            st.success("No suspicious security incidents detected in this dataset.")
        else:
            for _, evt in suspicious_df.iterrows():
                header = (
                    f"{_severity_badge(evt['severity'])} | {evt['event_type']} | "
                    f"{evt['object_id']} @ {evt['location']} ({evt['timestamp']})"
                )
                with st.expander(header, expanded=True):
                    c1, c2, c3 = st.columns(3)
                    c1.write(f"**Event ID:** `{evt['event_id']}`")
                    c2.write(f"**Window:** `{evt['timestamp']}` → `{evt['end_timestamp']}`")
                    c3.write(f"**Location:** {evt['location']}")
                    st.write(f"**Evidence:** {evt['evidence']}")
                    st.success(f"**Recommended Action:** {evt['recommended_action']}")

        st.divider()
        st.subheader(f"Routine Operational Logs ({len(routine_df)})")
        st.caption(
            "Normal daytime vehicle entries and recurring deliveries logged for auditability "
            "without triggering false security alarms."
        )
        if not routine_df.empty:
            st.dataframe(
                routine_df[
                    [
                        "event_id",
                        "severity",
                        "event_type",
                        "timestamp",
                        "object_id",
                        "location",
                        "evidence",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # --- Tab 2: Frame-by-Frame Index ---
    with tab_index:
        filtered_obs = query_observations(
            active_db,
            search_text=search_text,
            location=selected_location,
            object_type=selected_obj_type,
            restricted_only=restricted_only,
            start_time=start_time,
            end_time=end_time,
        )
        st.subheader(f"Indexed Video Frames ({len(filtered_obs)} matching records)")

        if not filtered_obs.empty:
            with st.expander("Formatted Activity Log Stream", expanded=False):
                log_lines = [
                    f"- `{r['frame_id']}` | **{r['object_description']}** — "
                    f"{r['activity']} at **{r['location']}**, `{r['timestamp']}` "
                    f"(Object: `{r['object_id']}`)"
                    for _, r in filtered_obs.iterrows()
                ]
                st.markdown("\n".join(log_lines))

            st.dataframe(
                filtered_obs,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download Filtered Index (CSV)",
                data=filtered_obs.to_csv(index=False).encode("utf-8"),
                file_name="filtered_observations.csv",
                mime="text/csv",
            )
        else:
            st.warning("No indexed frames match your current sidebar filters.")

        if "last_quality_report" in st.session_state:
            with st.expander("Data Quality & Validation Audit"):
                st.json(st.session_state["last_quality_report"])

    # --- Tab 3: Telemetry, Map & Live Replay ---
    with tab_telemetry:
        if all_obs.empty:
            st.info("No telemetry records available.")
        else:
            left, right = st.columns(2)
            with left:
                st.subheader("Property GPS Coverage Map")
                fig_map = px.scatter_mapbox(
                    all_obs,
                    lat="latitude",
                    lon="longitude",
                    color="location",
                    hover_name="frame_id",
                    hover_data=[
                        "timestamp",
                        "object_id",
                        "activity",
                        "drone_status",
                        "battery_percentage",
                    ],
                    zoom=16,
                    height=420,
                )
                fig_map.update_layout(
                    mapbox_style="open-street-map",
                    margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig_map, use_container_width=True)

            with right:
                st.subheader("24-Hour Drone Battery & Altitude")
                tel_plot_df = all_obs.copy()
                tel_plot_df["timestamp_dt"] = pd.to_datetime(tel_plot_df["timestamp"])
                fig_bat = px.line(
                    tel_plot_df,
                    x="timestamp_dt",
                    y=["battery_percentage", "altitude"],
                    markers=True,
                    labels={"timestamp_dt": "Time", "value": "Value", "variable": "Metric"},
                    height=420,
                )
                fig_bat.update_layout(margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig_bat, use_container_width=True)

            st.divider()
            st.subheader("Live Frame-by-Frame Replay Simulator")
            frame_idx = st.slider(
                "Step through patrol timeline",
                min_value=0,
                max_value=len(all_obs) - 1,
                value=0,
            )
            current = all_obs.iloc[frame_idx]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Frame", current["frame_id"])
            r2.metric("Drone Status", current["drone_status"])
            r3.metric("Altitude / Speed", f"{current['altitude']}m / {current['speed']} m/s")
            r4.metric("Battery", f"{current['battery_percentage']}%")
            st.write(
                f"**{current['timestamp']}** | **{current['location']}** "
                f"(Restricted: `{current['is_restricted_area']}`) — "
                f"`{current['object_id']}` ({current['object_type']}): "
                f"*{current['object_description']}* — **{current['activity']}**"
            )

    # --- Tab 4: AI Analyst Q&A & Multimodal Frame Vision ---
    with tab_qa:
        qa_col, vision_col = st.columns([3, 2])

        with qa_col:
            st.subheader("Ask Follow-Up Questions")
            st.caption(
                "Questions are grounded directly against the SQLite frame index and event table."
            )

            sample_questions = [
                "What objects were in the video?",
                "Show all truck events",
                "What happened near the main gate around midnight?",
                "Summarize all suspicious incidents and recommended actions.",
            ]
            btn_cols = st.columns(2)
            chosen_sample = ""
            for idx, q_text in enumerate(sample_questions):
                if btn_cols[idx % 2].button(q_text, key=f"sample_q_{idx}", use_container_width=True):
                    chosen_sample = q_text

            user_question = st.text_input(
                "Your question",
                value=chosen_sample,
                placeholder="Ask about times, vehicles, people, or alerts...",
            )
            if st.button("Ask Security Analyst", type="primary") or chosen_sample:
                active_q = chosen_sample or user_question
                if not active_q.strip():
                    st.warning("Please enter a question.")
                else:
                    with st.spinner("Analyzing indexed frames and events..."):
                        try:
                            answer, evidence_df = answer_followup_question(
                                active_q, active_db
                            )
                            st.session_state["qa_history"].insert(
                                0,
                                {
                                    "question": active_q,
                                    "answer": answer,
                                    "evidence": evidence_df,
                                },
                            )
                        except GeminiConfigError as exc:
                            st.warning(str(exc))
                        except Exception as exc:
                            st.error(f"Gemini Q&A request failed: {exc}")

            for item in st.session_state["qa_history"]:
                with st.container(border=True):
                    st.markdown(f"**Q:** {item['question']}")
                    st.markdown(item["answer"])
                    if not item["evidence"].empty:
                        with st.expander("Supporting Indexed Frames"):
                            st.dataframe(
                                item["evidence"][
                                    [
                                        "frame_id",
                                        "timestamp",
                                        "location",
                                        "object_id",
                                        "activity",
                                        "is_restricted_area",
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True,
                            )

        with vision_col:
            st.subheader("Live Frame Vision Inspector")
            st.caption("Upload any security/drone frame image for VLM analysis.")
            loc_hint = st.selectbox(
                "Camera Zone Context",
                ["Main Gate", "Parking Area", "Warehouse Loading Bay", "Restricted Server Annex", "Service Road East"],
            )
            uploaded_img = st.file_uploader(
                "Upload frame image (PNG/JPG)", type=["png", "jpg", "jpeg"]
            )
            if uploaded_img is not None:
                st.image(uploaded_img, caption=uploaded_img.name, use_container_width=True)
                if st.button("Analyze Frame with Gemini Vision", use_container_width=True):
                    with st.spinner("Inspecting frame..."):
                        try:
                            mime = uploaded_img.type or "image/jpeg"
                            analysis = analyze_uploaded_frame_image(
                                uploaded_img.getvalue(), mime, location_hint=loc_hint
                            )
                            st.markdown(analysis)
                        except GeminiConfigError as exc:
                            st.warning(str(exc))
                        except Exception as exc:
                            st.error(f"Vision analysis failed: {exc}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from anomaly_detector import build_anomaly_figure, generate_synthetic_sensor_data, run_isolation_forest
from library_store import (
    append_case_log,
    load_case_log,
    load_manual_library,
    manual_metadata_map,
    sync_manual_library,
)
from query_engine import DEFAULT_MANUALS_DIR, MedAssistEngine, discover_manuals, ingest_manual_files

st.set_page_config(
    page_title="MedAssist Edge",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_engine() -> MedAssistEngine:
    return MedAssistEngine()


def save_uploaded_manual(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> Path:
    destination = DEFAULT_MANUALS_DIR / uploaded_file.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(uploaded_file.getbuffer())
    return destination


def format_manual_label(record: dict[str, str]) -> str:
    title = record.get("title") or record.get("file_name") or "Untitled manual"
    details = [record.get("manufacturer"), record.get("model"), record.get("device_type")]
    detail_text = " | ".join(part for part in details if part)
    if detail_text:
        return f"{title} [{detail_text}]"
    return title


def ensure_library_synced() -> list[dict[str, str]]:
    manuals = discover_manuals(DEFAULT_MANUALS_DIR)
    records = load_manual_library()
    record_paths = {record["source_path"] for record in records}
    manual_paths = {str(path.resolve()) for path in manuals}

    if manual_paths != record_paths:
        sync_manual_library(manuals)
        records = load_manual_library()

    return records


def render_manual_ingestion() -> None:
    st.sidebar.subheader("Manual Ingestion")
    uploaded_files = st.sidebar.file_uploader(
        "Add manuals",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    manufacturer = st.sidebar.text_input("Manufacturer", placeholder="Siemens")
    model = st.sidebar.text_input("Model", placeholder="Multix Select DR")
    device_type = st.sidebar.text_input("Device type", placeholder="X-ray")
    notes = st.sidebar.text_area(
        "Notes",
        height=80,
        placeholder="Ward, donor, service bulletin, or maintenance notes",
    )
    reset_index = st.sidebar.checkbox("Reset knowledge base before ingest", value=False)
    ingest_clicked = st.sidebar.button("Index uploaded manuals", use_container_width=True)
    rebuild_clicked = st.sidebar.button("Rebuild index from saved manuals", use_container_width=True)

    shared_metadata = {
        "manufacturer": manufacturer.strip(),
        "model": model.strip(),
        "device_type": device_type.strip(),
        "notes": notes.strip(),
    }

    if ingest_clicked:
        if not uploaded_files:
            st.sidebar.warning("Select at least one manual first.")
            return

        saved_paths = [save_uploaded_manual(uploaded_file) for uploaded_file in uploaded_files]
        sync_manual_library(saved_paths, shared_metadata=shared_metadata)
        with st.sidebar:
            with st.spinner("Indexing manuals..."):
                result = ingest_manual_files(
                    saved_paths,
                    reset=reset_index,
                    metadata_by_path=manual_metadata_map(),
                )
        st.sidebar.success(
            f"Indexed {result['total_chunks']} chunks from {len(result['files'])} manual(s)."
        )
        st.cache_resource.clear()
        st.rerun()

    if rebuild_clicked:
        manuals = discover_manuals(DEFAULT_MANUALS_DIR)
        if not manuals:
            st.sidebar.warning("No saved manuals found yet.")
            return

        sync_manual_library(manuals)
        with st.sidebar:
            with st.spinner("Rebuilding local knowledge base..."):
                result = ingest_manual_files(
                    manuals,
                    reset=True,
                    metadata_by_path=manual_metadata_map(),
                )
        st.sidebar.success(
            f"Rebuilt the knowledge base with {result['total_chunks']} chunks from "
            f"{len(result['files'])} manual(s)."
        )
        st.cache_resource.clear()
        st.rerun()


def render_sidebar() -> None:
    st.sidebar.title("MedAssist Edge")
    st.sidebar.caption("Offline AI diagnostic assistant for medical device field maintenance.")

    manuals = discover_manuals(DEFAULT_MANUALS_DIR)
    manual_records = ensure_library_synced()
    recent_cases = load_case_log(limit=10)
    st.sidebar.subheader("System Status")

    try:
        status = get_engine().status()
        st.sidebar.metric("Indexed chunks", status["indexed_chunks"])
        st.sidebar.write(f"LLM: `{status['ollama_model']}`")
        st.sidebar.write(f"Embeddings: `{status['embedding_model']}`")
    except Exception as exc:
        st.sidebar.error(f"Engine unavailable: {exc}")

    st.sidebar.metric("Saved manuals", len(manual_records))
    st.sidebar.metric("Recent case logs", len(recent_cases))

    st.sidebar.subheader("Manuals Directory")
    st.sidebar.write(f"`{DEFAULT_MANUALS_DIR}`")
    if manuals:
        for manual in manuals[:8]:
            st.sidebar.write(f"- {manual.name}")
        if len(manuals) > 8:
            st.sidebar.write(f"- plus {len(manuals) - 8} more")
    else:
        st.sidebar.info("No manuals found yet.")

    render_manual_ingestion()

    st.sidebar.subheader("Startup")
    st.sidebar.code(
        "pip install -r requirements.txt\n"
        "python ingest.py --reset\n"
        "streamlit run app.py",
        language="bash",
    )


def render_chat_tab() -> None:
    st.title("MedAssist Edge")
    st.caption(
        "Ask troubleshooting questions grounded in locally indexed medical device manuals."
    )

    manual_records = ensure_library_synced()
    manual_options = {"All manuals": None}
    for record in manual_records:
        manual_options[format_manual_label(record)] = record

    selected_manual_label = st.selectbox(
        "Search scope",
        options=list(manual_options.keys()),
        help="Limit retrieval to one indexed manual when you want device-specific answers.",
    )
    selected_manual = manual_options[selected_manual_label]

    st.markdown(
        """
        Sample prompts:
        - `Siemens X-ray shows error E-47 and no image output`
        - `How do I troubleshoot repeated low-pressure alarms on an infusion pump?`
        - `Patient monitor displays intermittent power failure during startup`
        """
    )

    question = st.text_area(
        "Technician question",
        height=140,
        placeholder="Describe the device, symptom, and any error code shown on-screen.",
    )

    ask_col, help_col = st.columns([1, 2])
    with ask_col:
        ask = st.button("Ask MedAssist", type="primary", use_container_width=True)
    with help_col:
        st.info(
            "For the first run, place PDFs in `data/manuals`, run `python ingest.py --reset`, "
            "and make sure Ollama is serving your local model."
        )

    if ask:
        with st.spinner("Retrieving documentation and querying the local model..."):
            try:
                started_at = perf_counter()
                result = get_engine().answer_with_filters(
                    question,
                    filters={"manual_id": selected_manual["manual_id"]} if selected_manual else None,
                )
                elapsed = perf_counter() - started_at
            except Exception as exc:
                st.error(str(exc))
                return

        append_case_log(
            question=question,
            answer=result["answer"],
            sources=result["sources"],
            selected_manual_id=selected_manual["manual_id"] if selected_manual else None,
            selected_manual_label=selected_manual_label,
            duration_seconds=elapsed,
        )

        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(f"Response time: {elapsed:.1f}s")

        if result["sources"]:
            st.subheader("Retrieved Sources")
            for source in result["sources"]:
                st.write(f"- {source}")

        if result["matches"]:
            with st.expander("See retrieved context"):
                for index, match in enumerate(result["matches"], start=1):
                    metadata = match.get("metadata", {})
                    st.markdown(
                        f"**Match {index}: {metadata.get('source', 'unknown')} "
                        f"(page {metadata.get('page', '?')})**"
                    )
                    st.write(match.get("text", ""))


def render_library_tab() -> None:
    st.header("Manual Library")
    st.caption("Saved device manuals and metadata used to scope troubleshooting queries.")

    records = ensure_library_synced()
    if not records:
        st.info("No manuals registered yet. Upload one from the sidebar to start building the library.")
        return

    total_pages = sum(record.get("page_count") or 0 for record in records)
    manufacturers = len({record.get("manufacturer") for record in records if record.get("manufacturer")})
    left, middle, right = st.columns(3)
    left.metric("Manuals", len(records))
    middle.metric("Total pages", total_pages)
    right.metric("Manufacturers", manufacturers)

    frame = pd.DataFrame(records)
    display_columns = [
        "title",
        "manufacturer",
        "model",
        "device_type",
        "page_count",
        "file_name",
        "updated_at",
    ]
    st.dataframe(frame[display_columns], use_container_width=True, hide_index=True)

    with st.expander("Library details"):
        for record in records:
            st.markdown(f"**{format_manual_label(record)}**")
            st.write(f"File: `{record['file_name']}`")
            if record.get("notes"):
                st.write(record["notes"])


def render_case_log_tab() -> None:
    st.header("Case Log")
    st.caption("Recent troubleshooting sessions captured locally on this device.")

    entries = load_case_log(limit=50)
    if not entries:
        st.info("No troubleshooting sessions logged yet.")
        return

    summary_rows = [
        {
            "timestamp": entry.get("timestamp"),
            "scope": entry.get("selected_manual_label"),
            "question": entry.get("question"),
            "duration_seconds": entry.get("duration_seconds"),
        }
        for entry in entries
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    st.download_button(
        "Download case log JSON",
        data=json.dumps(entries, indent=2),
        file_name="medassist_case_log.json",
        mime="application/json",
    )

    with st.expander("Recent entries"):
        for index, entry in enumerate(entries[:10], start=1):
            st.markdown(f"**Case {index}: {entry.get('selected_manual_label', 'All manuals')}**")
            st.write(f"Timestamp: `{entry.get('timestamp', '')}`")
            st.write(f"Question: {entry.get('question', '')}")
            st.write(entry.get("answer", ""))
            for source in entry.get("sources", []):
                st.write(f"- {source}")


def render_dashboard_tab() -> None:
    st.header("Sensor Anomaly Dashboard")
    st.caption(
        "Phase 2 prototype for spotting suspicious temperature, voltage, and calibration patterns."
    )

    data_source = st.radio(
        "Data source",
        options=["Use built-in demo data", "Upload CSV"],
        horizontal=True,
    )

    if data_source == "Use built-in demo data":
        sensor_frame = generate_synthetic_sensor_data()
    else:
        uploaded = st.file_uploader("Upload a CSV", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV with timestamp, temperature_c, voltage_v, and calibration_score.")
            return
        sensor_frame = pd.read_csv(uploaded)

    try:
        analyzed = run_isolation_forest(sensor_frame)
    except Exception as exc:
        st.error(str(exc))
        return

    flagged = int(analyzed["is_anomaly"].sum())
    left, middle, right = st.columns(3)
    left.metric("Total readings", len(analyzed))
    middle.metric("Flagged anomalies", flagged)
    right.metric("Anomaly rate", f"{(flagged / max(len(analyzed), 1)) * 100:.1f}%")

    st.plotly_chart(build_anomaly_figure(analyzed), use_container_width=True)
    st.dataframe(analyzed[analyzed["is_anomaly"]].head(25), use_container_width=True)


def main() -> None:
    render_sidebar()
    chat_tab, library_tab, case_log_tab, dashboard_tab = st.tabs(
        ["Troubleshoot", "Manual Library", "Case Log", "Anomaly Dashboard"]
    )
    with chat_tab:
        render_chat_tab()
    with library_tab:
        render_library_tab()
    with case_log_tab:
        render_case_log_tab()
    with dashboard_tab:
        render_dashboard_tab()


if __name__ == "__main__":
    main()

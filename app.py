from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from anomaly_detector import build_anomaly_figure, generate_synthetic_sensor_data, run_isolation_forest
from config import SETTINGS
from library_store import (
    append_case_log,
    load_case_log,
    load_manual_library,
    manual_metadata_map,
    resolve_manual_path,
    sync_manual_library,
)
from medassist_logging import setup_logging
from query_engine import (
    DEFAULT_MANUALS_DIR,
    MedAssistEngine,
    discover_manuals,
    ingest_manual_files,
    lightweight_status,
)
from voice import (
    play_audio_file,
    speak_answer,
    speak_status_message,
    transcribe_audio,
    voice_dependencies_available,
)
from voice_capture import local_microphone_available, record_until_silence

setup_logging(SETTINGS.log_level)

st.set_page_config(
    page_title="MedAssist Edge",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_engine() -> MedAssistEngine:
    return MedAssistEngine()


def query_medassist(
    question: str,
    selected_manual: dict[str, str] | None,
    selected_manual_label: str,
    *,
    log_case: bool = True,
) -> dict[str, object] | None:
    question = question.strip()
    if not question:
        return None

    started_at = perf_counter()
    result = get_engine().answer_with_filters(
        question,
        filters={"manual_id": selected_manual["manual_id"]} if selected_manual else None,
        manual_scope=selected_manual_label,
    )
    elapsed = perf_counter() - started_at

    if log_case:
        append_case_log(
            question=question,
            answer=result["answer"],
            sources=result["sources"],
            selected_manual_id=selected_manual["manual_id"] if selected_manual else None,
            selected_manual_label=selected_manual_label,
            duration_seconds=elapsed,
        )
    result["elapsed"] = elapsed
    return result


def submit_question(
    question: str,
    selected_manual: dict[str, str] | None,
    selected_manual_label: str,
) -> dict[str, object] | None:
    question = question.strip()
    if not question:
        st.warning("Enter or transcribe a question first.")
        return None

    with st.spinner("Retrieving documentation and querying the local model..."):
        try:
            return query_medassist(question, selected_manual, selected_manual_label)
        except Exception as exc:
            st.error(str(exc))
            return None


def process_voice_turn(
    audio_bytes: bytes,
    audio_suffix: str,
    selected_manual: dict[str, str] | None,
    selected_manual_label: str,
) -> dict[str, object]:
    with st.status("Voice conversation in progress...", expanded=True) as status:
        st.write("Listening — transcribing your question...")
        transcription = transcribe_audio(audio_bytes, suffix=audio_suffix)
        st.write(f'You said: "{transcription.text}"')

        scope_label = selected_manual_label if selected_manual_label != "All manuals" else "the indexed manuals"
        st.write(f"Searching {scope_label}...")
        speak_status_message(f"Searching {scope_label}.")
        st.write("Searching manuals and generating answer...")
        result = query_medassist(
            transcription.text,
            selected_manual,
            selected_manual_label,
        )
        if result is None:
            status.update(label="Could not process voice turn", state="error")
            raise RuntimeError("Transcript was empty after transcription.")

        spoken = None
        if voice_dependencies_available()["tts"]:
            st.write("Speaking the answer...")
            spoken = speak_answer(str(result["answer"]))
            play_audio_file(spoken.audio_path)
        else:
            st.write("TTS unavailable — showing text answer only.")

        status.update(label="Voice turn complete", state="complete")

    turn = {
        "transcript": transcription.text,
        "raw_transcript": transcription.raw_text,
        "language": transcription.language,
        "stt_seconds": transcription.duration_seconds,
        "answer": result["answer"],
        "sources": result["sources"],
        "citations": result.get("citations", []),
        "matches": result["matches"],
        "answer_seconds": result["elapsed"],
        "evidence_ok": result.get("evidence_ok", True),
        "procedure_mode": result.get("procedure_mode", False),
        "audio_path": str(spoken.audio_path) if spoken else None,
        "spoken_text": spoken.spoken_text if spoken else None,
        "tts_backend": spoken.backend if spoken else None,
        "tts_seconds": spoken.duration_seconds if spoken else None,
    }
    return turn


def render_citations(citations: list[dict[str, object]] | None) -> None:
    if not citations:
        return
    st.subheader("Citations")
    for citation in citations:
        tier = citation.get("source_tier", "standard")
        tier_label = f" · {tier}" if tier and tier != "standard" else ""
        st.write(f"- {citation.get('label', citation.get('source', 'unknown'))}{tier_label}")


def render_query_result_meta(result: dict[str, object]) -> None:
    if result.get("procedure_mode"):
        st.caption("Procedure mode — answers prefer numbered steps from the manuals.")
    if result.get("evidence_ok") is False:
        st.warning("Low evidence match — answer withheld to avoid guessing.")
    elif result.get("evidence_ok") is True and SETTINGS.hybrid_search_enabled:
        st.caption("Hybrid retrieval (vector + keyword) with evidence check passed.")


def render_conversation_history(turns: list[dict[str, object]]) -> None:
    if not turns:
        return

    st.subheader("Conversation")
    for index, turn in enumerate(turns, start=1):
        st.markdown(f"**You ({index})**")
        st.info(turn["transcript"])
        st.markdown(f"**MedAssist ({index})**")
        st.write(turn["answer"])
        if turn.get("evidence_ok") is False:
            st.caption("Answer withheld — insufficient manual evidence.")
        if turn.get("citations"):
            with st.expander(f"Citations for turn {index}"):
                for citation in turn["citations"]:
                    st.write(f"- {citation.get('label', citation)}")
        elif turn.get("sources"):
            with st.expander(f"Sources for turn {index}"):
                for source in turn["sources"]:
                    st.write(f"- {source}")
        if turn.get("audio_path"):
            st.audio(turn["audio_path"], format="audio/wav", autoplay=(index == len(turns)))
            backend = turn.get("tts_backend", "unknown")
            st.caption(
                f"Spoken with {backend} · "
                f"{turn.get('stt_seconds', 0):.1f}s listen · "
                f"{turn.get('answer_seconds', 0):.1f}s answer · "
                f"{turn.get('tts_seconds', 0):.1f}s speech"
            )


def render_answer(
    result: dict[str, object],
    *,
    autoplay: bool = False,
    voice_turn: dict[str, object] | None = None,
) -> None:
    st.subheader("Answer")
    st.write(result["answer"])
    st.caption(f"Response time: {result['elapsed']:.1f}s")

    voice_status = voice_dependencies_available()
    if voice_turn and voice_turn.get("audio_path"):
        st.audio(voice_turn["audio_path"], format="audio/wav", autoplay=autoplay)
        st.caption(f"Spoken with {voice_turn.get('tts_backend', 'unknown')} TTS")
        if voice_turn.get("spoken_text"):
            with st.expander("Spoken summary"):
                st.write(voice_turn["spoken_text"])
    elif voice_status["tts"]:
        if st.button("Speak answer", use_container_width=False):
            with st.spinner("Generating speech..."):
                try:
                    spoken = speak_answer(str(result["answer"]))
                    st.session_state.last_spoken_text = spoken.spoken_text
                    st.session_state.last_audio_path = str(spoken.audio_path)
                    st.session_state.last_tts_backend = spoken.backend
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if st.session_state.get("last_audio_path"):
            backend_label = st.session_state.get("last_tts_backend", "unknown")
            st.audio(st.session_state["last_audio_path"], format="audio/wav")
            st.caption(f"Spoken with {backend_label} TTS")
            if st.session_state.get("last_spoken_text"):
                with st.expander("Spoken summary"):
                    st.write(st.session_state["last_spoken_text"])
    else:
        st.caption("Text-to-speech unavailable on this machine.")

    if result["sources"]:
        st.subheader("Retrieved Sources")
        for source in result["sources"]:
            st.write(f"- {source}")

    if result["matches"]:
        with st.expander("See retrieved context"):
            for index, match in enumerate(result["matches"], start=1):
                metadata = match.get("metadata", {})
                score_bits = []
                if match.get("reranker_score") is not None:
                    score_bits.append(f"reranker={match['reranker_score']:.2f}")
                if match.get("fusion_score") is not None:
                    score_bits.append(f"fusion={match['fusion_score']:.3f}")
                if match.get("distance") is not None:
                    score_bits.append(f"distance={match['distance']:.3f}")
                score_label = f" ({', '.join(score_bits)})" if score_bits else ""
                st.markdown(
                    f"**Match {index}: {metadata.get('source', 'unknown')} "
                    f"(page {metadata.get('page', '?')}){score_label}**"
                )
                st.write(match.get("text", ""))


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
    record_paths = {str(resolve_manual_path(record["source_path"])) for record in records}
    manual_paths = {str(path.resolve()) for path in manuals}

    if manual_paths != record_paths or any(
        "source_tier" not in record or "retrieval_enabled" not in record for record in records
    ):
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
        status = lightweight_status()
        st.sidebar.metric("Indexed chunks", status["indexed_chunks"])
        st.sidebar.write(f"LLM: `{status['ollama_model']}`")
        st.sidebar.write(f"Embeddings: `{status['embedding_model']}`")
        hybrid_label = "on" if status.get("hybrid_search", SETTINGS.hybrid_search_enabled) else "off"
        st.sidebar.write(f"Hybrid search: `{hybrid_label}`")
        reranker_label = "on" if status.get("reranker_enabled", SETTINGS.reranker_enabled) else "off"
        st.sidebar.write(f"Reranker: `{reranker_label}`")
    except Exception as exc:
        st.sidebar.error(f"Engine unavailable: {exc}")

    voice_status = voice_dependencies_available()
    st.sidebar.write(
        f"Voice STT: `{'ready' if voice_status['stt'] else 'install faster-whisper'}`"
    )
    if voice_status["tts"]:
        st.sidebar.write(f"Voice TTS: `{voice_status['tts_engine']}`")
    else:
        st.sidebar.write("Voice TTS: `unavailable`")
        if SETTINGS.tts_backend == "kokoro" and not voice_status["kokoro_models"]:
            st.sidebar.caption("Run `make download-kokoro`")
    st.sidebar.write(
        f"Local mic: `{'ready' if local_microphone_available() else 'unavailable'}`"
    )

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
        "make install\n"
        "make ingest\n"
        "make run",
        language="bash",
    )


def init_chat_session_state() -> None:
    defaults = {
        "conversation_turns": [],
        "conversation_active": False,
        "conversation_arm_listening": False,
        "last_processed_audio_hash": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def handle_conversation_listening(
    selected_manual: dict[str, str] | None,
    selected_manual_label: str,
) -> None:
    st.markdown(
        """
        <div style="padding: 0.75rem 1rem; border-radius: 0.75rem; background: #16324a; margin-bottom: 0.75rem;">
            <strong>Listening...</strong> Speak your question naturally. MedAssist stops when you pause.
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        if local_microphone_available():
            capture = record_until_silence()
            audio_bytes = capture.audio_bytes
            suffix = ".wav"
        else:
            st.warning("Local microphone capture unavailable. Use the browser mic below.")
            audio_clip = st.audio_input("Speak your question", key="conversation_browser_mic")
            if audio_clip is None:
                return
            audio_bytes = audio_clip.getvalue()
            suffix = Path(audio_clip.name or "recording.wav").suffix

        audio_hash = hashlib.sha256(audio_bytes).hexdigest()
        if audio_hash == st.session_state.last_processed_audio_hash:
            st.session_state.conversation_arm_listening = True
            st.rerun()
            return

        turn = process_voice_turn(
            audio_bytes,
            suffix,
            selected_manual,
            selected_manual_label,
        )
        st.session_state.conversation_turns.append(turn)
        st.session_state.last_processed_audio_hash = audio_hash
        st.session_state.conversation_arm_listening = True
        st.rerun()
    except Exception as exc:
        st.error(str(exc))
        st.session_state.conversation_arm_listening = False


def render_chat_tab() -> None:
    st.title("MedAssist Edge")
    st.caption("Chat with your local maintenance assistant — type or use the conversation button.")

    init_chat_session_state()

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

    voice_status = voice_dependencies_available()
    mic_ready = voice_status["stt"] and voice_status["tts"]

    header_left, header_right = st.columns([3, 1])
    with header_left:
        if st.session_state.conversation_active:
            st.success("Voice conversation is active — speak whenever you're ready.")
        else:
            st.markdown(
                "Sample prompts: `Siemens X-ray error E-47 no image output` · "
                "`WHO tube warm-up procedure` · `Calibration check after maintenance`"
            )
    with header_right:
        if st.session_state.conversation_turns:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.conversation_turns = []
                st.session_state.last_processed_audio_hash = None
                st.session_state.conversation_arm_listening = False
                st.rerun()

    render_conversation_history(st.session_state.conversation_turns)

    if st.session_state.conversation_active and st.session_state.conversation_arm_listening:
        handle_conversation_listening(selected_manual, selected_manual_label)

    st.markdown("##### Message")
    question = st.text_area(
        "Message MedAssist",
        height=96,
        placeholder="Type a troubleshooting question, or start a voice conversation with the button below.",
        key="chat_message_input",
        label_visibility="collapsed",
    )

    action_left, action_mid, action_right = st.columns([1.2, 1.2, 2.6])
    start_conversation = False
    stop_conversation = False
    with action_left:
        send = st.button("Send", type="primary", use_container_width=True)
    with action_mid:
        if st.session_state.conversation_active:
            stop_conversation = st.button("Stop conversation", use_container_width=True)
        else:
            start_conversation = st.button(
                "Conversation",
                use_container_width=True,
                disabled=not mic_ready,
                help="One tap hands-free mode: speak, pause, and hear the answer. Keeps listening for follow-ups.",
            )
    with action_right:
        if not mic_ready:
            st.caption("Install voice deps and Kokoro models to enable Conversation.")
        elif st.session_state.conversation_active:
            st.caption("Pause speaking when finished — MedAssist detects silence automatically.")
        else:
            st.caption("Conversation uses your Mac microphone with auto stop-on-pause.")

    if stop_conversation:
        st.session_state.conversation_active = False
        st.session_state.conversation_arm_listening = False
        st.rerun()

    if not st.session_state.conversation_active and start_conversation:
        st.session_state.conversation_active = True
        st.session_state.conversation_arm_listening = True
        st.rerun()

    if send and question.strip():
        with st.spinner("Retrieving documentation and querying the local model..."):
            try:
                result = query_medassist(question, selected_manual, selected_manual_label)
            except Exception as exc:
                st.error(str(exc))
                return
        if result:
            turn = {
                "transcript": question.strip(),
                "answer": result["answer"],
                "sources": result["sources"],
                "citations": result.get("citations", []),
                "matches": result["matches"],
                "answer_seconds": result["elapsed"],
                "evidence_ok": result.get("evidence_ok", True),
                "procedure_mode": result.get("procedure_mode", False),
                "audio_path": None,
                "spoken_text": None,
                "tts_backend": None,
                "stt_seconds": None,
                "tts_seconds": None,
            }
            if voice_status["tts"]:
                try:
                    spoken = speak_answer(str(result["answer"]))
                    turn.update(
                        {
                            "audio_path": str(spoken.audio_path),
                            "spoken_text": spoken.spoken_text,
                            "tts_backend": spoken.backend,
                            "tts_seconds": spoken.duration_seconds,
                        }
                    )
                except Exception as exc:
                    st.error(str(exc))
            st.session_state.conversation_turns.append(turn)
            st.rerun()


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
        "source_tier",
        "retrieval_enabled",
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

from __future__ import annotations

from pathlib import Path

import streamlit as st

from moss_backend import MossTranscriber
from voice_backend import (
    VoiceBackend,
    VoiceServiceError,
    temporary_audio_files,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "data" / "speakers.sqlite3"
SPEAKER_MODEL_CACHE = PROJECT_ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"
UPLOAD_TYPES = ["wav", "flac", "mp3", "m4a", "ogg"]


@st.cache_resource(show_spinner="Preparing speaker recognition...")
def get_backend(database_path: str) -> VoiceBackend:
    return VoiceBackend(
        database_path=Path(database_path),
        model_cache_path=SPEAKER_MODEL_CACHE,
    )


@st.cache_resource(show_spinner="Loading MOSS transcription model...")
def get_moss_transcriber(database_path: str) -> MossTranscriber:
    return MossTranscriber(get_backend(database_path))


def main() -> None:
    st.set_page_config(
        page_title="Voice Desk",
        page_icon="🎙️",
        layout="wide",
    )
    st.title("Voice Desk")
    st.caption("Enroll voices, identify a speaker, or transcribe a conversation.")
    st.info(
        "Speaker embeddings are stored locally in SQLite. Uploaded audio is "
        "processed from temporary files and is not retained by this app."
    )

    backend = get_backend(str(DATABASE_PATH))
    profiles = backend.list_speakers()
    st.sidebar.metric("Enrolled speakers", len(profiles))
    st.sidebar.caption("Models load only when you use the corresponding feature.")

    enroll_tab, identify_tab, transcript_tab, manage_tab = st.tabs(
        ["Enroll speaker", "Identify speaker", "Transcribe conversation", "Manage speakers"]
    )

    with enroll_tab:
        st.subheader("Enroll or add voice samples")
        st.write(
            "Use recordings with one speaker talking clearly. Adding more samples "
            "to an existing name updates that speaker's voice profile."
        )
        with st.form("enrollment_form", clear_on_submit=True):
            speaker_name = st.text_input("Speaker name", max_chars=100)
            enrollment_files = st.file_uploader(
                "Enrollment recordings",
                type=UPLOAD_TYPES,
                accept_multiple_files=True,
                key="enrollment_audio",
            )
            enroll_submitted = st.form_submit_button(
                "Save enrollment", type="primary"
            )

        if enroll_submitted:
            if not speaker_name.strip():
                st.error("Enter a speaker name.")
            elif not enrollment_files:
                st.error("Choose at least one audio recording.")
            else:
                uploads = [
                    (uploaded.name, uploaded.getvalue())
                    for uploaded in enrollment_files
                ]
                try:
                    with st.spinner("Extracting speaker embeddings..."):
                        with temporary_audio_files(uploads) as audio_paths:
                            added_count = backend.enroll_speaker(
                                speaker_name, audio_paths
                            )
                    st.success(
                        f"Saved {added_count} recording(s) for "
                        f"'{speaker_name.strip()}'."
                    )
                except (VoiceServiceError, OSError) as exc:
                    st.error(str(exc))

    with identify_tab:
        st.subheader("Identify one speaker")
        identify_file = st.file_uploader(
            "Audio clip",
            type=UPLOAD_TYPES,
            key="identify_audio",
        )
        identify_threshold = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.72,
            step=0.01,
            help="Raise this to reduce uncertain matches. Calibrate with your own recordings.",
        )
        if st.button("Identify speaker", type="primary", key="identify_button"):
            if identify_file is None:
                st.error("Choose an audio clip first.")
            else:
                upload = [(identify_file.name, identify_file.getvalue())]
                try:
                    with st.spinner("Comparing the clip with enrolled speakers..."):
                        with temporary_audio_files(upload) as audio_paths:
                            match = backend.identify_file(
                                audio_paths[0], identify_threshold
                            )
                    if match.name == "Unknown":
                        if match.score is None:
                            st.warning(
                                "The clip is too short to produce a speaker score."
                            )
                        else:
                            st.warning(
                                f"No speaker passed the threshold. Best similarity: "
                                f"{match.score:.3f}."
                            )
                    else:
                        st.success(f"Identified: {match.name}")
                        if match.score is not None:
                            st.metric("Similarity", f"{match.score:.3f}")
                except (VoiceServiceError, OSError) as exc:
                    st.error(str(exc))

    with transcript_tab:
        st.subheader("Transcribe and identify conversation speakers")
        st.write(
            "MOSS creates timestamped speaker turns. SpeechBrain then compares "
            "each turn with the enrolled voice profiles."
        )
        conversation_file = st.file_uploader(
            "Conversation audio",
            type=UPLOAD_TYPES,
            key="conversation_audio",
        )
        diarization_threshold = st.slider(
            "Minimum speaker similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.55,
            step=0.01,
            key="diarization_threshold",
            help="Speaker turns below this similarity are labeled Unknown.",
        )
        if st.button(
            "Transcribe conversation",
            type="primary",
            key="transcribe_button",
        ):
            if conversation_file is None:
                st.error("Choose a conversation recording first.")
            else:
                upload = [(conversation_file.name, conversation_file.getvalue())]
                try:
                    with st.spinner(
                        "Transcribing audio. The first run may download model files..."
                    ):
                        with temporary_audio_files(upload) as audio_paths:
                            _, transcript_lines = get_moss_transcriber(
                                str(DATABASE_PATH)
                            ).transcribe_file(
                                audio_paths[0],
                                threshold=diarization_threshold,
                            )
                    rows = [
                        {
                            "Start": f"{line.start:.2f}s",
                            "End": f"{line.end:.2f}s",
                            "Speaker": line.speaker_name,
                            "Diarization ID": line.diarization_id,
                            "Similarity": (
                                f"{line.similarity:.3f}"
                                if line.similarity is not None
                                else "Not scored (short segment)"
                            ),
                            "Transcript": line.text,
                        }
                        for line in transcript_lines
                    ]
                    st.dataframe(rows, use_container_width=True, hide_index=True)
                    transcript_text = "\n".join(
                        f"[{line.start:.2f}s - {line.end:.2f}s] "
                        f"{line.speaker_name}: {line.text}"
                        for line in transcript_lines
                    )
                    st.download_button(
                        "Download transcript",
                        data=transcript_text,
                        file_name="voice-transcript.txt",
                        mime="text/plain",
                    )
                except (VoiceServiceError, OSError) as exc:
                    st.error(str(exc))

    with manage_tab:
        st.subheader("Enrolled speakers")
        profiles = backend.list_speakers()
        if not profiles:
            st.caption("No speaker profiles yet. Add one in the Enroll speaker tab.")
        else:
            st.dataframe(
                [
                    {"Speaker": profile.name, "Enrollment samples": profile.sample_count}
                    for profile in profiles
                ],
                use_container_width=True,
                hide_index=True,
            )
            selected_name = st.selectbox(
                "Speaker profile to remove",
                [profile.name for profile in profiles],
            )
            confirm_delete = st.checkbox(
                f"Confirm deletion of '{selected_name}' and its stored embeddings"
            )
            if st.button(
                "Delete speaker",
                disabled=not confirm_delete,
                key="delete_speaker_button",
            ):
                try:
                    backend.delete_speaker(selected_name)
                    st.success(f"Deleted '{selected_name}'.")
                    st.rerun()
                except VoiceServiceError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from voice_backend import (
    MIN_AUDIO_SECONDS,
    SAMPLE_RATE,
    ModelInitializationError,
    NoSpeakersError,
    SpeakerMatch,
    VoiceBackend,
    VoiceServiceError,
)


MOSS_MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"


class TranscriptionError(VoiceServiceError):
    """Raised when conversation transcription or parsing fails."""


@dataclass(frozen=True)
class TranscriptLine:
    start: float
    end: float
    diarization_id: str
    speaker_name: str
    text: str
    similarity: float | None


class MossTranscriber:
    """Lazy-loaded MOSS transcription with SpeechBrain speaker matching."""

    def __init__(self, backend: VoiceBackend) -> None:
        self.backend = backend
        self._model = None
        self._processor = None
        self._device = None
        self._dtype = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        try:
            from moss_transcribe_diarize.inference_utils import resolve_device
            from transformers import AutoModelForCausalLM, AutoProcessor

            self._device = resolve_device("auto")
            self._dtype = (
                torch.bfloat16
                if self._device.type == "cuda"
                else torch.float32
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                MOSS_MODEL_ID,
                trust_remote_code=True,
                dtype="auto",
                attn_implementation="sdpa",
            ).to(dtype=self._dtype).to(self._device).eval()
            self._processor = AutoProcessor.from_pretrained(
                MOSS_MODEL_ID,
                trust_remote_code=True,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self._model = None
            self._processor = None
            self._device = None
            self._dtype = None
            raise ModelInitializationError(
                f"Could not load the MOSS transcription model: {exc}"
            ) from exc

    def transcribe_file(
        self,
        audio_path: Path,
        threshold: float = 0.55,
    ) -> tuple[str, list[TranscriptLine]]:
        if not self.backend.list_speakers():
            raise NoSpeakersError("Enroll at least one speaker before diarization.")

        waveform, _ = self.backend.load_audio_file(audio_path)
        self._load_model()

        try:
            from moss_transcribe_diarize.inference_utils import (
                build_transcription_messages,
                generate_transcription,
            )
            from moss_transcribe_diarize.transcript_parser import parse_transcript

            messages = build_transcription_messages(str(audio_path))
            result = generate_transcription(
                self._model,
                self._processor,
                messages,
                max_new_tokens=2048,
                do_sample=False,
                device=self._device,
                dtype=self._dtype,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise TranscriptionError(f"MOSS transcription failed: {exc}") from exc

        raw_text = result.get("text") if isinstance(result, dict) else None
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise TranscriptionError("MOSS returned an empty transcript.")

        try:
            segments = parse_transcript(raw_text)
        except ValueError as exc:
            raise TranscriptionError(f"Could not parse the MOSS transcript: {exc}") from exc
        if not segments:
            raise TranscriptionError("MOSS returned no timestamped speech segments.")

        speaker_matches: dict[str, SpeakerMatch] = {}
        lines: list[TranscriptLine] = []
        total_samples = waveform.shape[1]
        for segment in segments:
            if (
                not math.isfinite(segment.start)
                or not math.isfinite(segment.end)
                or segment.start < 0
                or segment.end <= segment.start
            ):
                raise TranscriptionError("MOSS returned an invalid segment timestamp.")

            start_sample = max(0, int(segment.start * SAMPLE_RATE))
            end_sample = min(total_samples, int(segment.end * SAMPLE_RATE))
            if start_sample >= total_samples or end_sample <= start_sample:
                raise TranscriptionError(
                    "A transcript segment falls outside the uploaded audio."
                )

            match = speaker_matches.get(segment.speaker)
            if match is None or match.name == "Unknown":
                chunk = waveform[:, start_sample:end_sample]
                if chunk.shape[1] / SAMPLE_RATE < MIN_AUDIO_SECONDS:
                    match = SpeakerMatch(name="Unknown", score=None)
                else:
                    match = self.backend.identify_signal(chunk, threshold)
                speaker_matches[segment.speaker] = match

            lines.append(
                TranscriptLine(
                    start=segment.start,
                    end=segment.end,
                    diarization_id=segment.speaker,
                    speaker_name=match.name,
                    text=segment.text.strip(),
                    similarity=match.score,
                )
            )

        return raw_text, lines

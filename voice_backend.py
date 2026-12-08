from __future__ import annotations

import math
import sqlite3
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Sequence, TYPE_CHECKING

import torch
import torchaudio
import torch.nn.functional as functional

if TYPE_CHECKING:
    from speechbrain.inference.speaker import EncoderClassifier


SAMPLE_RATE = 16_000
MIN_AUDIO_SECONDS = 0.4
MAX_AUDIO_SECONDS = 30 * 60
MAX_AUDIO_BYTES = 100 * 1024 * 1024
SUPPORTED_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
SPEAKER_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"


class VoiceServiceError(Exception):
    """Base exception for user-facing voice application errors."""


class InvalidAudioError(VoiceServiceError):
    """Raised when an audio file cannot be used by the models."""


class ModelInitializationError(VoiceServiceError):
    """Raised when a required pretrained model cannot be loaded."""


class NoSpeakersError(VoiceServiceError):
    """Raised when identification is requested without enrolled speakers."""


class SpeakerNotFoundError(VoiceServiceError):
    """Raised when a requested speaker does not exist."""


class StorageError(VoiceServiceError):
    """Raised when the local speaker database cannot be read or changed."""


@dataclass(frozen=True)
class SpeakerProfile:
    name: str
    sample_count: int


@dataclass(frozen=True)
class SpeakerMatch:
    name: str
    score: float | None


@dataclass(frozen=True)
class _StoredProfile:
    name: str
    sample_count: int
    embedding: torch.Tensor


def _normalized_embedding(embedding: torch.Tensor) -> torch.Tensor:
    vector = torch.as_tensor(embedding, dtype=torch.float32).detach().cpu().reshape(-1)
    if vector.numel() == 0 or not bool(torch.isfinite(vector).all()):
        raise VoiceServiceError("The speaker model returned an invalid embedding.")
    norm = torch.linalg.vector_norm(vector)
    if norm.item() <= torch.finfo(vector.dtype).eps:
        raise VoiceServiceError("The speaker model returned an empty embedding.")
    return functional.normalize(vector, p=2, dim=0)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SpeakerStore:
    """SQLite storage for speaker names and voice embeddings."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS speakers (
                        id INTEGER PRIMARY KEY,
                        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS speaker_embeddings (
                        id INTEGER PRIMARY KEY,
                        speaker_id INTEGER NOT NULL REFERENCES speakers(id)
                            ON DELETE CASCADE,
                        dimension INTEGER NOT NULL,
                        vector BLOB NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_speaker_embeddings_speaker
                        ON speaker_embeddings(speaker_id);
                    """
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Could not initialize speaker database: {exc}") from exc
        except OSError as exc:
            raise StorageError(f"Could not create speaker database directory: {exc}") from exc

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _pack_embedding(embedding: torch.Tensor) -> tuple[int, bytes]:
        vector = _normalized_embedding(embedding)
        values = vector.tolist()
        return len(values), struct.pack(f"<{len(values)}f", *values)

    @staticmethod
    def _unpack_embedding(dimension: int, vector: bytes) -> torch.Tensor:
        if dimension <= 0 or len(vector) != dimension * 4:
            raise StorageError("A stored speaker embedding has invalid dimensions.")
        values = struct.unpack(f"<{dimension}f", vector)
        return _normalized_embedding(torch.tensor(values, dtype=torch.float32))

    def add_embeddings(self, name: str, embeddings: Sequence[torch.Tensor]) -> None:
        clean_name = name.strip()
        if not clean_name:
            raise VoiceServiceError("Enter a speaker name.")
        if len(clean_name) > 100:
            raise VoiceServiceError("Speaker names must be 100 characters or fewer.")
        if not embeddings:
            raise VoiceServiceError("Add at least one enrollment recording.")

        packed = [self._pack_embedding(embedding) for embedding in embeddings]
        dimensions = {dimension for dimension, _ in packed}
        if len(dimensions) != 1:
            raise VoiceServiceError("Speaker embeddings have inconsistent dimensions.")

        now = _utc_now()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO speakers(name, created_at, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET updated_at = excluded.updated_at
                    """,
                    (clean_name, now, now),
                )
                speaker_id = connection.execute(
                    "SELECT id FROM speakers WHERE name = ? COLLATE NOCASE",
                    (clean_name,),
                ).fetchone()[0]
                connection.executemany(
                    """
                    INSERT INTO speaker_embeddings(speaker_id, dimension, vector, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (speaker_id, dimension, vector, now)
                        for dimension, vector in packed
                    ],
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Could not save speaker enrollment: {exc}") from exc

    def _stored_profiles(self) -> list[_StoredProfile]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT speakers.name, speaker_embeddings.dimension,
                           speaker_embeddings.vector
                    FROM speakers
                    JOIN speaker_embeddings ON speakers.id = speaker_embeddings.speaker_id
                    ORDER BY speakers.name COLLATE NOCASE, speaker_embeddings.id
                    """
                ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Could not read speaker database: {exc}") from exc

        grouped: dict[str, list[torch.Tensor]] = {}
        for name, dimension, vector in rows:
            grouped.setdefault(name, []).append(
                self._unpack_embedding(dimension, vector)
            )

        profiles: list[_StoredProfile] = []
        for name, embeddings in grouped.items():
            dimensions = {embedding.numel() for embedding in embeddings}
            if len(dimensions) != 1:
                raise StorageError(f"Speaker '{name}' has inconsistent embeddings.")
            mean_embedding = torch.stack(embeddings).mean(dim=0)
            profiles.append(
                _StoredProfile(
                    name=name,
                    sample_count=len(embeddings),
                    embedding=_normalized_embedding(mean_embedding),
                )
            )
        return profiles

    def list_speakers(self) -> list[SpeakerProfile]:
        return [
            SpeakerProfile(name=profile.name, sample_count=profile.sample_count)
            for profile in self._stored_profiles()
        ]

    def delete_speaker(self, name: str) -> None:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM speakers WHERE name = ? COLLATE NOCASE",
                    (name.strip(),),
                )
                if cursor.rowcount == 0:
                    raise SpeakerNotFoundError(f"Speaker '{name}' was not found.")
        except sqlite3.Error as exc:
            raise StorageError(f"Could not delete speaker: {exc}") from exc

    def identify(self, embedding: torch.Tensor, threshold: float) -> SpeakerMatch:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise VoiceServiceError("The similarity threshold must be between 0 and 1.")
        profiles = self._stored_profiles()
        if not profiles:
            raise NoSpeakersError("Enroll at least one speaker before identifying audio.")

        query = _normalized_embedding(embedding)
        best_name = "Unknown"
        best_score = -1.0
        for profile in profiles:
            if query.shape != profile.embedding.shape:
                raise StorageError(
                    "The stored speaker embeddings do not match the current model."
                )
            score = torch.dot(query, profile.embedding).item()
            if score > best_score:
                best_name, best_score = profile.name, score
        if best_score < threshold:
            best_name = "Unknown"
        return SpeakerMatch(name=best_name, score=best_score)


class VoiceBackend:
    """Speaker enrollment and identification service."""

    def __init__(
        self,
        database_path: Path,
        model_cache_path: Path,
    ) -> None:
        self.store = SpeakerStore(database_path)
        self.model_cache_path = Path(model_cache_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._speaker_model: EncoderClassifier | None = None

    def _get_speaker_model(self) -> EncoderClassifier:
        if self._speaker_model is None:
            try:
                from speechbrain.inference.speaker import EncoderClassifier

                self.model_cache_path.mkdir(parents=True, exist_ok=True)
                self._speaker_model = EncoderClassifier.from_hparams(
                    source=SPEAKER_MODEL_ID,
                    savedir=str(self.model_cache_path),
                    run_opts={"device": str(self.device)},
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise ModelInitializationError(
                    f"Could not load the SpeechBrain speaker model: {exc}"
                ) from exc
        if self._speaker_model is None:
            raise ModelInitializationError(
                "The SpeechBrain speaker model did not initialize."
            )
        return self._speaker_model

    @staticmethod
    def load_audio_file(audio_path: Path) -> tuple[torch.Tensor, float]:
        path = Path(audio_path)
        if not path.is_file():
            raise InvalidAudioError(f"Audio file does not exist: {path.name}")
        if path.stat().st_size == 0:
            raise InvalidAudioError(f"Audio file is empty: {path.name}")
        if path.stat().st_size > MAX_AUDIO_BYTES:
            raise InvalidAudioError("Audio files must be 100 MB or smaller.")
        if path.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
            raise InvalidAudioError(
                "Use a WAV, FLAC, MP3, M4A, or OGG audio file."
            )

        try:
            signal, sample_rate = torchaudio.load(str(path))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise InvalidAudioError(
                f"Could not decode '{path.name}'. Check that it is a valid audio file "
                "and that TorchCodec is installed."
            ) from exc

        if signal.ndim != 2 or signal.shape[0] == 0 or signal.shape[1] == 0:
            raise InvalidAudioError("The audio file contains no usable samples.")
        if sample_rate <= 0:
            raise InvalidAudioError("The audio file has an invalid sample rate.")
        if not bool(torch.isfinite(signal).all()):
            raise InvalidAudioError("The audio contains invalid numeric samples.")

        duration = signal.shape[1] / sample_rate
        if duration < MIN_AUDIO_SECONDS:
            raise InvalidAudioError(
                f"Audio must be at least {MIN_AUDIO_SECONDS:.1f} seconds long."
            )
        if duration > MAX_AUDIO_SECONDS:
            raise InvalidAudioError("Audio must be 30 minutes or shorter.")

        if signal.shape[0] > 1:
            signal = signal.mean(dim=0, keepdim=True)
        if sample_rate != SAMPLE_RATE:
            signal = torchaudio.functional.resample(
                signal, orig_freq=sample_rate, new_freq=SAMPLE_RATE
            )
        return signal.to(dtype=torch.float32), duration

    def _embedding_from_signal(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.ndim != 2 or signal.shape[0] != 1 or signal.shape[1] == 0:
            raise InvalidAudioError("Expected non-empty mono audio.")
        if signal.shape[1] / SAMPLE_RATE < MIN_AUDIO_SECONDS:
            raise InvalidAudioError(
                f"Audio segments must be at least {MIN_AUDIO_SECONDS:.1f} seconds long."
            )

        model = self._get_speaker_model()
        try:
            with torch.inference_mode():
                embedding = model.encode_batch(signal.to(self.device))
        except (RuntimeError, ValueError) as exc:
            raise VoiceServiceError(f"Could not create a speaker embedding: {exc}") from exc
        return _normalized_embedding(embedding)

    def enroll_speaker(self, name: str, audio_paths: Sequence[Path]) -> int:
        clean_name = name.strip()
        if not clean_name:
            raise VoiceServiceError("Enter a speaker name.")
        if len(clean_name) > 100:
            raise VoiceServiceError("Speaker names must be 100 characters or fewer.")
        if not audio_paths:
            raise VoiceServiceError("Add at least one enrollment recording.")
        embeddings = []
        for audio_path in audio_paths:
            signal, _ = self.load_audio_file(audio_path)
            embeddings.append(self._embedding_from_signal(signal))
        self.store.add_embeddings(name, embeddings)
        return len(embeddings)

    def identify_signal(self, signal: torch.Tensor, threshold: float) -> SpeakerMatch:
        return self.store.identify(self._embedding_from_signal(signal), threshold)

    def identify_file(self, audio_path: Path, threshold: float) -> SpeakerMatch:
        signal, _ = self.load_audio_file(audio_path)
        return self.identify_signal(signal, threshold)

    def list_speakers(self) -> list[SpeakerProfile]:
        return self.store.list_speakers()

    def delete_speaker(self, name: str) -> None:
        self.store.delete_speaker(name)


@contextmanager
def temporary_audio_files(
    files: Sequence[tuple[str, bytes]],
) -> Generator[list[Path], None, None]:
    """Write validated uploads to a temporary directory and remove them on exit."""
    if not files:
        raise InvalidAudioError("Select at least one audio file.")

    with tempfile.TemporaryDirectory(prefix="voice-app-") as temporary_directory:
        directory = Path(temporary_directory)
        paths: list[Path] = []
        total_size = 0
        for index, (filename, contents) in enumerate(files):
            suffix = Path(filename).suffix.lower()
            if suffix not in SUPPORTED_AUDIO_SUFFIXES:
                raise InvalidAudioError(
                    f"Unsupported file type for '{filename}'. "
                    "Use WAV, FLAC, MP3, M4A, or OGG."
                )
            if not contents:
                raise InvalidAudioError(f"Audio file is empty: {filename}")
            total_size += len(contents)
            if len(contents) > MAX_AUDIO_BYTES or total_size > MAX_AUDIO_BYTES:
                raise InvalidAudioError("The total upload size must be 100 MB or smaller.")
            path = directory / f"upload-{index}{suffix}"
            path.write_bytes(contents)
            paths.append(path)
        yield paths

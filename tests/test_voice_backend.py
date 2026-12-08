from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import torch

from moss_backend import MossTranscriber
from voice_backend import (
    InvalidAudioError,
    SpeakerMatch,
    SpeakerStore,
    VoiceBackend,
    VoiceServiceError,
    temporary_audio_files,
)


class SpeakerStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "speakers.sqlite3"
        self.store = SpeakerStore(self.database_path)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_enrollment_persists_multiple_samples_and_updates_profile(self) -> None:
        self.store.add_embeddings(
            "Alice",
            [torch.tensor([1.0, 0.0]), torch.tensor([0.8, 0.2])],
        )
        self.store.add_embeddings("alice", [torch.tensor([0.9, 0.1])])

        profile = self.store.list_speakers()[0]
        self.assertEqual(profile.name, "Alice")
        self.assertEqual(profile.sample_count, 3)

        reopened_store = SpeakerStore(self.database_path)
        self.assertEqual(reopened_store.list_speakers(), [profile])

    def test_identification_uses_threshold_and_best_match(self) -> None:
        self.store.add_embeddings("Alice", [torch.tensor([1.0, 0.0])])
        self.store.add_embeddings("Bob", [torch.tensor([0.0, 1.0])])
        query = torch.tensor([0.99, 0.01])

        accepted = self.store.identify(query, threshold=0.9)
        rejected = self.store.identify(query, threshold=1.0)

        self.assertEqual(accepted.name, "Alice")
        self.assertGreaterEqual(accepted.score, 0.9)
        self.assertEqual(rejected.name, "Unknown")
        self.assertAlmostEqual(rejected.score, accepted.score)

    def test_delete_removes_speaker_and_embeddings(self) -> None:
        self.store.add_embeddings("Alice", [torch.tensor([1.0, 0.0])])

        self.store.delete_speaker("alice")

        self.assertEqual(self.store.list_speakers(), [])

    def test_identification_requires_enrollment_and_valid_threshold(self) -> None:
        with self.assertRaisesRegex(VoiceServiceError, "Enroll at least one"):
            self.store.identify(torch.tensor([1.0, 0.0]), threshold=0.5)
        with self.assertRaisesRegex(VoiceServiceError, "between 0 and 1"):
            self.store.identify(torch.tensor([1.0, 0.0]), threshold=1.1)

    def test_invalid_embedding_is_rejected(self) -> None:
        with self.assertRaisesRegex(VoiceServiceError, "empty embedding"):
            self.store.add_embeddings("Alice", [torch.zeros(2)])


class AudioUploadTests(unittest.TestCase):
    def test_temporary_audio_files_are_removed_after_use(self) -> None:
        with temporary_audio_files([("sample.wav", b"audio")]) as paths:
            path = paths[0]
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_bytes(), b"audio")

        self.assertFalse(path.exists())

    def test_temporary_audio_files_reject_empty_and_unsupported_uploads(self) -> None:
        with self.assertRaisesRegex(InvalidAudioError, "empty"):
            with temporary_audio_files([("empty.wav", b"")]):
                self.fail("Empty uploads must be rejected.")

        with self.assertRaisesRegex(InvalidAudioError, "Unsupported"):
            with temporary_audio_files([("voice.txt", b"not audio")]):
                self.fail("Unsupported extensions must be rejected.")


class MossTranscriberTests(unittest.TestCase):
    def test_transcript_segments_are_mapped_to_enrolled_speakers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            audio_path = root / "conversation.wav"
            with wave.open(str(audio_path), "wb") as audio_file:
                audio_file.setnchannels(1)
                audio_file.setsampwidth(2)
                audio_file.setframerate(16_000)
                audio_file.writeframes(b"\x00\x00" * 16_000)

            backend = VoiceBackend(root / "speakers.sqlite3", root / "models")
            backend.store.add_embeddings("Alice", [torch.tensor([1.0, 0.0])])
            transcriber = MossTranscriber(backend)
            transcriber._model = object()
            transcriber._processor = object()
            transcriber._device = torch.device("cpu")
            transcriber._dtype = torch.float32

            with (
                patch(
                    "moss_transcribe_diarize.inference_utils.generate_transcription",
                    return_value={"text": "[0.0][S01] Hello there.[1.0]"},
                ),
                patch.object(
                    backend,
                    "identify_signal",
                    return_value=SpeakerMatch("Alice", 0.95),
                ) as identify_signal,
            ):
                raw_text, lines = transcriber.transcribe_file(audio_path)

        self.assertIn("Hello there.", raw_text)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].diarization_id, "S01")
        self.assertEqual(lines[0].speaker_name, "Alice")
        self.assertEqual(lines[0].similarity, 0.95)
        identify_signal.assert_called_once()


if __name__ == "__main__":
    unittest.main()

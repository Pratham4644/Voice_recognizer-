from __future__ import annotations

import argparse
import sys
from pathlib import Path

from moss_backend import MossTranscriber
from voice_backend import VoiceBackend, VoiceServiceError


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "speakers.sqlite3"
DEFAULT_SPEAKER_MODEL_CACHE = (
    PROJECT_ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe a conversation and identify enrolled speakers."
    )
    parser.add_argument("audio", type=Path, help="Conversation audio file")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="Minimum speaker similarity from 0 to 1 (default: 0.55)",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE,
        help=f"SQLite speaker database (default: {DEFAULT_DATABASE})",
    )
    arguments = parser.parse_args()

    backend = VoiceBackend(
        database_path=arguments.database,
        model_cache_path=DEFAULT_SPEAKER_MODEL_CACHE,
    )
    try:
        _, lines = MossTranscriber(backend).transcribe_file(
            arguments.audio,
            threshold=arguments.threshold,
        )
    except (VoiceServiceError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for line in lines:
        print(
            f"[{line.start:.2f}s - {line.end:.2f}s] "
            f"{line.speaker_name}: {line.text}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

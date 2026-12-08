from __future__ import annotations

import argparse
import sys
from pathlib import Path

from voice_backend import VoiceBackend, VoiceServiceError


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "speakers.sqlite3"
DEFAULT_MODEL_CACHE = PROJECT_ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enroll speakers and identify audio clips."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE,
        help=f"SQLite speaker database (default: {DEFAULT_DATABASE})",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    enroll = commands.add_parser("enroll", help="Enroll or add samples for a speaker")
    enroll.add_argument("name", help="Speaker display name")
    enroll.add_argument("audio", nargs="+", type=Path, help="Enrollment audio files")

    identify = commands.add_parser("identify", help="Identify a speaker in an audio clip")
    identify.add_argument("audio", type=Path, help="Audio file to identify")
    identify.add_argument(
        "--threshold",
        type=float,
        default=0.72,
        help="Minimum cosine similarity from 0 to 1 (default: 0.72)",
    )

    commands.add_parser("speakers", help="List enrolled speakers")
    delete = commands.add_parser("delete", help="Delete a speaker and their embeddings")
    delete.add_argument("name", help="Speaker display name")
    return parser


def main() -> int:
    parser = build_parser()
    arguments = parser.parse_args()
    backend = VoiceBackend(
        database_path=arguments.database,
        model_cache_path=DEFAULT_MODEL_CACHE,
    )

    try:
        if arguments.command == "enroll":
            count = backend.enroll_speaker(arguments.name, arguments.audio)
            print(f"Added {count} enrollment recording(s) for '{arguments.name}'.")
        elif arguments.command == "identify":
            match = backend.identify_file(arguments.audio, arguments.threshold)
            print(f"Identified: {match.name} (Score: {match.score:.3f})")
        elif arguments.command == "speakers":
            profiles = backend.list_speakers()
            if not profiles:
                print("No speakers enrolled.")
            for profile in profiles:
                print(f"{profile.name}\t{profile.sample_count} sample(s)")
        elif arguments.command == "delete":
            backend.delete_speaker(arguments.name)
            print(f"Deleted speaker '{arguments.name}'.")
    except (VoiceServiceError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

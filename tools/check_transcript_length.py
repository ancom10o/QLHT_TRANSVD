import argparse
import json
import sys
from pathlib import Path


def classify_wps(wps: float) -> str:
    if wps <= 2.5:
        return "OK"
    if wps <= 3.0:
        return "WARNING"
    if wps <= 3.6:
        return "LONG"
    return "TOO_LONG"


def count_words(text: str) -> int:
    return len([part for part in text.strip().split() if part])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Check transcript_vi.json text density.")
    parser.add_argument(
        "transcript",
        nargs="?",
        default="transcript_vi.json",
        help="Path to transcript_vi.json",
    )
    args = parser.parse_args()

    transcript_path = Path(args.transcript)
    segments = json.loads(transcript_path.read_text(encoding="utf-8"))

    for segment in segments:
        duration = float(segment.get("duration", 0.0) or 0.0)
        text_vi = str(segment.get("text_vi", "") or "")
        word_count = count_words(text_vi)
        wps = (word_count / duration) if duration > 0 else float("inf")
        status = classify_wps(wps)

        print(f"[{segment.get('id')}]")
        print(f"duration={duration}")
        print(f"words={word_count}")
        print(f"wps={wps:.2f}")
        print(f"status={status}")
        print(f'text="{text_vi}"')
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

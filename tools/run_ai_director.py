import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai_director import run_ai_director


def _clip(text: str, limit: int = 52) -> str:
    text = str(text or "").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Enrich transcript_vi.json with text_tts/style/energy")
    parser.add_argument("work_dir", help="Work directory that contains transcript_vi.json")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    transcript_path = work_dir / "transcript_vi.json"
    if not transcript_path.exists():
        raise FileNotFoundError(f"Missing file: {transcript_path}")

    directed, output_path = run_ai_director(transcript_path)

    header = f"{'id':>4} | {'duration':>8} | {'text_vi':<52} | {'text_tts':<52} | {'style':<11} | {'energy':>6} | note"
    print(header)
    print("-" * len(header))
    for seg in directed:
        print(
            f"{str(seg.get('id')):>4} | "
            f"{float(seg.get('duration', 0.0) or 0.0):>8.2f} | "
            f"{_clip(seg.get('text_vi', '')):<52} | "
            f"{_clip(seg.get('text_tts', '')):<52} | "
            f"{str(seg.get('style', '')):<11} | "
            f"{float(seg.get('energy', 0.0) or 0.0):>6.2f} | "
            f"{seg.get('note', '')}"
        )

    print()
    print(f"Updated: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

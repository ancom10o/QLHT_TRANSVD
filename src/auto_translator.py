"""Automatic transcript translation with Google Gemini.

This module automates the manual step where ``transcript_original.json`` is
translated into ``transcript_vi.json`` inside a pipeline work directory.

Key behaviors:
- Loads ``GOOGLE_API_KEY`` from ``.env`` using ``python-dotenv``.
- Uses the modern ``google.genai`` SDK.
- Defaults to ``TRANSLATION_MODEL_ID`` from ``.env`` or ``gemini-1.5-flash``.
- Enforces JSON output with ``response_mime_type="application/json"``.
- Retries quota/rate-limit failures with exponential backoff.
- Fails gracefully and returns ``False`` instead of crashing the whole process.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types


logger = logging.getLogger("auto_translator")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)


SOURCE_FILENAME = "transcript_original.json"
OUTPUT_FILENAME = "transcript_vi.json"
MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 18
BACKOFF_MULTIPLIER = 2

TRANSLATION_PROMPT = """You are a professional Vietnamese translator for a video dubbing pipeline.

Task:
- Translate the value of each "text" field into natural Vietnamese.
- Preserve the exact JSON structure, exact key names, exact ordering, and exact numeric values.
- Do not remove keys.
- Do not add keys.
- Do not change ids, start, end, or duration.
- Return valid JSON only.
- No markdown.
- No explanations.
- No comments.
- No code fences.

Important:
- The output must remain a JSON array with the same objects and same keys.
- Only the "text" values should become Vietnamese.
"""


def _load_api_key() -> str:
    """Load ``GOOGLE_API_KEY`` from the local ``.env`` file."""
    load_dotenv()
    return os.getenv("GOOGLE_API_KEY", "").strip()


def _load_model_name() -> str:
    """Load the Gemini model ID from ``.env`` with a safe default."""
    load_dotenv()
    return (
        os.getenv("TRANSLATION_MODEL_ID", "").strip()
        or os.getenv("translation_model_id", "").strip()
        or "gemini-1.5-flash"
    )


def _is_resource_exhausted(exc: Exception) -> bool:
    """Return True when the exception looks like a Gemini quota/rate-limit error."""
    message = str(exc).upper()
    return (
        "RESOURCE_EXHAUSTED" in message
        or "QUOTA EXCEEDED" in message
        or "TOO MANY REQUESTS" in message
        or "429" in message
    )


def _read_transcript(path: Path) -> list[dict[str, Any]]:
    """Read and validate ``transcript_original.json``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path.name} must contain a JSON array")

    for index, segment in enumerate(data):
        if not isinstance(segment, dict):
            raise ValueError(f"Segment at index {index} is not a JSON object")
        if "text" not in segment:
            raise ValueError(f"Segment at index {index} is missing required key 'text'")

    return data


def _build_prompt(segments: list[dict[str, Any]]) -> str:
    """Build the final Gemini prompt with the transcript payload appended."""
    return (
        f"{TRANSLATION_PROMPT}\n\n"
        "Translate the following JSON array:\n\n"
        f"{json.dumps(segments, ensure_ascii=False, indent=2)}"
    )


def _strip_json_wrappers(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _call_gemini_with_backoff(
    prompt: str,
    *,
    api_key: str,
    model_name: str,
    max_retries: int = MAX_RETRIES,
    initial_backoff_seconds: int = INITIAL_BACKOFF_SECONDS,
) -> str:
    """Call Gemini with exponential backoff for free-tier 429 errors."""
    client = genai.Client(api_key=api_key)
    wait_seconds = initial_backoff_seconds
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Calling Gemini model %s for transcript translation (attempt %s/%s)",
                model_name,
                attempt,
                max_retries,
            )
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=16384,
                    response_mime_type="application/json",
                ),
            )
            response_text = getattr(response, "text", "") or ""
            if not response_text.strip():
                raise RuntimeError("Gemini returned an empty response")
            return _strip_json_wrappers(response_text)
        except Exception as exc:  # noqa: BLE001 - centralized graceful handling
            last_error = exc
            if _is_resource_exhausted(exc) and attempt < max_retries:
                logger.warning(
                    "Gemini quota/rate limit hit (attempt %s/%s). Waiting %ss before retry. Error: %s",
                    attempt,
                    max_retries,
                    wait_seconds,
                    exc,
                )
                time.sleep(wait_seconds)
                wait_seconds *= BACKOFF_MULTIPLIER
                continue
            raise

    assert last_error is not None
    raise last_error


def _validate_translated_json(
    original_segments: list[dict[str, Any]],
    translated_payload: str,
) -> list[dict[str, Any]]:
    """Validate that Gemini returned a JSON array with the same structure."""
    translated = json.loads(translated_payload)
    if not isinstance(translated, list):
        raise ValueError("Gemini response is not a JSON array")
    if len(translated) != len(original_segments):
        raise ValueError(
            f"Gemini returned {len(translated)} segments, expected {len(original_segments)}"
        )

    for index, (original, translated_segment) in enumerate(zip(original_segments, translated)):
        if not isinstance(translated_segment, dict):
            raise ValueError(f"Translated segment at index {index} is not a JSON object")
        if list(translated_segment.keys()) != list(original.keys()):
            raise ValueError(
                f"Translated segment at index {index} does not preserve the original key structure"
            )

    return translated


def translate_work_dir(
    work_dir: str | Path,
    *,
    model_name: str | None = None,
    max_retries: int = MAX_RETRIES,
    initial_backoff_seconds: int = INITIAL_BACKOFF_SECONDS,
) -> bool:
    """Translate ``transcript_original.json`` into ``transcript_vi.json``.

    Returns:
    - ``True`` when translation succeeds and the output file is written.
    - ``False`` when translation fails after retries or validation errors occur.
    """
    work_dir_path = Path(work_dir)
    source_path = work_dir_path / SOURCE_FILENAME
    output_path = work_dir_path / OUTPUT_FILENAME

    try:
        api_key = _load_api_key()
        if not api_key:
            logger.error("GOOGLE_API_KEY is not configured in .env")
            return False
        resolved_model_name = model_name or _load_model_name()

        if not source_path.exists():
            logger.error("Input transcript not found: %s", source_path)
            return False

        original_segments = _read_transcript(source_path)
        prompt = _build_prompt(original_segments)

        translated_payload = _call_gemini_with_backoff(
            prompt,
            api_key=api_key,
            model_name=resolved_model_name,
            max_retries=max_retries,
            initial_backoff_seconds=initial_backoff_seconds,
        )
        translated_segments = _validate_translated_json(original_segments, translated_payload)

        output_path.write_text(
            json.dumps(translated_segments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Translated transcript saved: %s", output_path)
        return True
    except Exception as exc:  # noqa: BLE001 - graceful fallback behavior
        logger.exception("Automatic Gemini translation failed: %s", exc)
        return False


def main() -> int:
    """CLI entry point for manual testing."""
    import argparse

    parser = argparse.ArgumentParser(description="Auto-translate transcript_original.json with Gemini")
    parser.add_argument("work_dir", help="Pipeline working directory")
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model (default: TRANSLATION_MODEL_ID from .env or gemini-1.5-flash)",
    )
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help=f"Max retries (default: {MAX_RETRIES})")
    parser.add_argument(
        "--initial-backoff",
        type=int,
        default=INITIAL_BACKOFF_SECONDS,
        help=f"Initial backoff in seconds (default: {INITIAL_BACKOFF_SECONDS})",
    )
    args = parser.parse_args()

    ok = translate_work_dir(
        args.work_dir,
        model_name=args.model,
        max_retries=args.retries,
        initial_backoff_seconds=args.initial_backoff,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Vietnamese TTS Synthesizer using LucyLab API.

Flow:
    1. POST ttsLongText -> get projectExportId
    2. Poll getExportStatus until state == "completed"
    3. Download audio from returned URL
"""
import os
import time

import requests
from pydub import AudioSegment

import config
from src.utils import setup_logging

logger = setup_logging("synthesizer_vi")

POLL_INTERVAL = 2
POLL_TIMEOUT = int(os.getenv("LUCYLAB_POLL_TIMEOUT", "300"))
STYLE_SPEED_MAP = {
    "hook": 1.05,
    "narration": 1.00,
    "explanation": 0.98,
    "question": 0.95,
    "warning": 0.92,
    "punchline": 0.90,
}


def _count_words(text: str) -> int:
    return len([part for part in text.strip().split() if part])


def _classify_tts_duration(actual_duration: float, target_duration: float | None) -> str:
    if not target_duration or target_duration <= 0:
        return "OK"
    if actual_duration <= target_duration:
        return "OK"
    if actual_duration <= target_duration * 1.15:
        return "WARNING"
    if actual_duration <= target_duration * 1.30:
        return "LONG"
    return "TOO_LONG"


def get_style_speed(style: str | None) -> float:
    normalized = str(style or "narration").strip().lower() or "narration"
    return STYLE_SPEED_MAP.get(normalized, 1.0)


def _call_lucylab(method: str, input_data: dict) -> dict:
    """Call LucyLab JSON-RPC API."""
    response = requests.post(
        config.LUCYLAB_API_URL,
        headers={
            "Authorization": f"Bearer {config.VIETNAMESE_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "method": method,
            "input": input_data,
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()

    if "error" in data:
        raise RuntimeError(f"LucyLab API error: {data['error']}")

    return data.get("result", {})


def _wait_for_audio(export_id: str) -> str:
    """Poll getExportStatus until completed, return audio URL."""
    start = time.time()

    while time.time() - start < POLL_TIMEOUT:
        result = _call_lucylab("getExportStatus", {"projectExportId": export_id})
        state = result.get("state", "")

        if state == "completed":
            url = result.get("url", "")
            if not url:
                raise RuntimeError("TTS completed but no audio URL returned")
            return url

        if state == "failed":
            raise RuntimeError(f"TTS job failed: {result}")

        time.sleep(POLL_INTERVAL)

    raise TimeoutError(f"TTS polling timed out after {POLL_TIMEOUT}s for export {export_id}")


def _download_audio(url: str, output_path: str) -> str:
    """Download audio file from URL."""
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    with open(output_path, "wb") as f:
        f.write(response.content)

    return output_path


def synthesize_segment_vi(
    text_vi: str,
    output_path: str,
    target_duration: float | None = None,
    voice_id: str | None = None,
    segment_id: int | None = None,
    style: str | None = None,
) -> dict:
    """Synthesize Vietnamese text to audio using LucyLab API."""
    if not voice_id:
        raise ValueError(
            "voice_id is required. Use --voice male/female or set "
            "VIETNAMESE_VOICEID_MALE/FEMALE in .env"
        )
    if not config.VIETNAMESE_API_KEY:
        raise ValueError("VIETNAMESE_API_KEY not set in .env")

    allowed_overflow = config.VIETNAMESE_TIMELINE_MAX_OVERFLOW
    segment_label = f"[{segment_id}]" if segment_id is not None else "[?]"
    style_name = str(style or "narration").strip().lower() or "narration"

    char_count = len(text_vi)
    word_count = _count_words(text_vi)
    words_per_second = (
        word_count / target_duration if target_duration and target_duration > 0 else 0.0
    )

    speed = get_style_speed(style_name)

    logger.info(
        f"{segment_label} TTS request: chars={char_count}, words={word_count}, speed={speed}, "
        f"target={target_duration:.2f}s, wps={words_per_second:.2f}"
        if target_duration
        else f"{segment_label} TTS request: {char_count} chars, speed={speed}"
    )

    result = _call_lucylab("ttsLongText", {
        "text": text_vi,
        "userVoiceId": voice_id,
        "speed": speed,
    })

    export_id = result.get("projectExportId")
    if not export_id:
        raise RuntimeError(f"No projectExportId in response: {result}")

    logger.info(
        f"{segment_label} TTS job created: {export_id} "
        f"(chars={result.get('characterCount', '?')}, blocks={result.get('blockCount', '?')})"
    )

    audio_url = _wait_for_audio(export_id)
    logger.info(f"{segment_label} TTS completed, downloading audio...")

    temp_path = output_path + ".tmp"
    _download_audio(audio_url, temp_path)

    audio = AudioSegment.from_file(temp_path)
    audio.export(output_path, format="wav")
    os.remove(temp_path)

    actual_duration = len(audio) / 1000.0
    speed_adjusted = speed != 1.0
    overflow_seconds = (
        round(max(0.0, actual_duration - target_duration), 3) if target_duration else 0.0
    )
    duration_status = _classify_tts_duration(actual_duration, target_duration)
    if target_duration and actual_duration > target_duration + allowed_overflow:
        logger.warning(
            f"{segment_label} Segment remains long ({actual_duration:.1f}s vs "
            f"{target_duration:.1f}s target, +{overflow_seconds:.2f}s overflow). "
            f"Style-based speed {speed}x was kept - consider shortening the translation."
        )

    if duration_status == "TOO_LONG":
        logger.error(
            "%s TOO_LONG_SEGMENT original=%.2fs tts=%.2fs wps=%.2f text=%r",
            segment_label,
            target_duration or 0.0,
            actual_duration,
            words_per_second,
            text_vi,
        )
    elif duration_status in {"WARNING", "LONG"}:
        logger.warning(
            "%s duration status=%s original=%.2fs tts=%.2fs wps=%.2f",
            segment_label,
            duration_status,
            target_duration or 0.0,
            actual_duration,
            words_per_second,
        )

    return {
        "path": output_path,
        "actual_duration": round(actual_duration, 3),
        "speed_adjusted": speed_adjusted,
        "rate_applied": f"{speed}x",
        "speed_ratio": round(speed, 3),
        "overflow_seconds": overflow_seconds,
        "original_duration": round(target_duration, 3) if target_duration else None,
        "char_count": char_count,
        "word_count": word_count,
        "words_per_second": round(words_per_second, 2) if words_per_second else 0.0,
        "duration_status": duration_status,
        "style": style_name,
    }

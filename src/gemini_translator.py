"""Automatic transcript translation with Gemini for Vietnamese dubbing."""

from __future__ import annotations

import json
import re
from typing import Any

from google import genai
from google.genai import types

from src.utils import setup_logging

logger = setup_logging("gemini_translator")

STYLE_ENERGY_MAP = {
    "hook": 0.75,
    "question": 0.70,
    "warning": 0.75,
    "punchline": 0.80,
    "explanation": 0.55,
    "narration": 0.55,
}

ALLOWED_STYLES = set(STYLE_ENERGY_MAP)

TRANSLATION_PROMPT = """You are an expert Vietnamese dubbing translator and AI Director for short-form videos (TikTok, Reels, Shorts, YouTube).
Your task is NOT only translation.
You must:
1. Understand the entire video first.
2. Translate accurately.
3. Rewrite naturally for spoken Vietnamese.
4. Optimize for TTS.
5. Keep timing constraints.
6. Improve listening experience.

INPUT
You will receive a JSON array of transcript segments.
Each segment contains:
* id
* text
* start
* end
* duration

The source language is usually Chinese (zh), but may also be English, Japanese, Korean, or other languages.

## PHASE 1 — UNDERSTAND THE WHOLE VIDEO
Before translating individual segments:
Analyze the ENTIRE transcript.
Determine:
* video topic
* video category
* food review
* travel
* storytelling
* educational
* documentary
* reaction
* product review
* life tips
* other

Determine:
* overall tone
* energy level
* target audience

Maintain consistency throughout the video.
Do NOT translate each segment independently without understanding context.

## PHASE 2 — TRANSLATE
Translate source text into natural Vietnamese.
Requirements:
* Use:
* mình
* bạn
* các bạn
Never use:
* mày
* tao
* ông
* bà
unless clearly required by context.

Keep:
* names
* brands
* places
* recurring terminology
consistent throughout the transcript.

Chinese names:
* use pinyin.
Korean names:
* use common VN romanization.
Brands:
* keep original.
Remove unnecessary Chinese filler words:
* 啊
* 呢
* 嘛
* 吧
Do not translate literally if a natural Vietnamese expression exists.

## PHASE 3 — AI DIRECTOR
Create TWO Vietnamese versions:
1. text_vi
2. text_tts

text_vi:
* faithful translation
* natural Vietnamese

text_tts:
* optimized for spoken delivery
* may be shorter
* may be rewritten
* must preserve meaning

Goals:
* easier to listen to
* more natural
* less robotic
* better for TTS

Do NOT add new information.
Do NOT change facts.

## PHASE 4 — TIMING OPTIMIZATION
Each segment contains duration.
The generated speech must fit naturally.

Guidelines:
duration < 1.5s
→ extremely short
duration 1.5–3s
→ short sentence
duration 3–6s
→ natural conversational sentence
duration > 6s
→ more freedom

When uncertain:
ALWAYS choose the shorter wording.

Prefer:
"Người Mỹ đúng là khác mình thật."
instead of:
"Người Mỹ quả thực có rất nhiều điểm khác biệt so với chúng ta."

## PHASE 5 — STYLE DETECTION
For every segment determine:
style

Allowed values:
* hook
* narration
* explanation
* question
* warning
* punchline

Examples:
Opening segment:
→ hook
Question:
→ question
Tutorial step:
→ explanation
Important warning:
→ warning
Funny ending:
→ punchline
Otherwise:
→ narration

## PHASE 6 — ENERGY
Assign energy:
hook:
0.75
question:
0.70
warning:
0.75
punchline:
0.80
explanation:
0.55
narration:
0.55

## OUTPUT FORMAT (STRICT)
Return ONE JSON array.
Keep all original fields:
* id
* text
* start
* end
* duration
Add:
* text_vi
* text_tts
* style
* energy

Return valid JSON only.
No markdown.
No explanations.
No comments.
No code fences.
"""


def _strip_json_wrappers(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sanitize_segments(original_segments: list[dict], translated_segments: list[dict]) -> list[dict]:
    if len(original_segments) != len(translated_segments):
        raise ValueError(
            f"Gemini returned {len(translated_segments)} segments, expected {len(original_segments)}"
        )

    sanitized = []
    for original, translated in zip(original_segments, translated_segments):
        style = str(translated.get("style", "narration") or "narration").strip().lower()
        if style not in ALLOWED_STYLES:
            style = "narration"

        text_vi = str(translated.get("text_vi", "") or "").strip()
        text_tts = str(translated.get("text_tts", "") or "").strip()
        if not text_vi and not text_tts:
            raise ValueError(f"Segment {original.get('id', '?')} is missing both text_vi and text_tts")
        if not text_vi:
            text_vi = text_tts
        if not text_tts:
            text_tts = text_vi

        energy = _coerce_float(translated.get("energy"), STYLE_ENERGY_MAP[style])

        sanitized.append(
            {
                "id": original.get("id"),
                "text": original.get("text"),
                "start": original.get("start"),
                "end": original.get("end"),
                "duration": original.get("duration"),
                "text_vi": text_vi,
                "text_tts": text_tts,
                "style": style,
                "energy": round(energy, 2),
            }
        )
    return sanitized


def translate_transcript_with_gemini(
    segments: list[dict],
    api_key: str,
    model_id: str,
    source_lang: str,
) -> list[dict]:
    """Translate transcript segments into Vietnamese dubbing JSON."""
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is required for Gemini transcript translation")

    prompt = (
        f"{TRANSLATION_PROMPT}\n\n"
        f"Source language hint: {source_lang}\n\n"
        "Now translate this JSON array and return only the translated JSON array:\n\n"
        f"{json.dumps(segments, ensure_ascii=False, indent=2)}"
    )

    client = genai.Client(api_key=api_key)
    logger.info("Sending transcript to Gemini for automatic Vietnamese dubbing translation...")
    response = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=16384,
            response_mime_type="application/json",
        ),
    )

    response_text = getattr(response, "text", "") or ""
    if not response_text.strip():
        raise RuntimeError("Gemini returned an empty response for transcript translation")

    cleaned = _strip_json_wrappers(response_text)
    translated_segments = json.loads(cleaned)
    if not isinstance(translated_segments, list):
        raise ValueError("Gemini transcript translation response is not a JSON array")

    sanitized = _sanitize_segments(segments, translated_segments)
    logger.info("Gemini transcript translation complete: %s segments", len(sanitized))
    return sanitized

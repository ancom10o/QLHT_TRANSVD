"""Rule-based AI Director for Vietnamese TTS prep.

This module enriches translated segments directly inside ``transcript_vi.json``
by adding a shorter, more natural ``text_tts`` plus simple style metadata.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


STYLE_ENERGY = {
    "narration": 0.55,
    "hook": 0.75,
    "question": 0.70,
    "punchline": 0.80,
    "warning": 0.75,
    "explanation": 0.55,
}

STYLE_PAUSE_AFTER = {
    "narration": 0.05,
    "hook": 0.05,
    "question": 0.15,
    "punchline": 0.20,
    "warning": 0.15,
    "explanation": 0.05,
}

WARNING_HINTS = (
    "đừng",
    "không nên",
    "nguy hiểm",
    "cẩn thận",
    "lưu ý",
    "tránh",
    "coi chừng",
)

EXPLANATION_HINTS = (
    "hãy",
    "bạn chỉ cần",
    "đầu tiên",
    "tiếp theo",
    "sau đó",
    "cuối cùng",
    "cách",
    "để",
)

PUNCHLINE_HINTS = (
    "hóa ra",
    "thì ra",
    "cuối cùng",
    "kết quả là",
    "đúng là",
    "bất ngờ là",
)

SHORTEN_REPLACEMENTS = (
    ("thực sự", ""),
    ("quả thực", ""),
    ("rõ ràng là", ""),
    ("có thể thấy rằng", ""),
    ("chúng ta có thể thấy", ""),
    ("trên thực tế", ""),
    ("về cơ bản", ""),
    ("kiểu như", ""),
)


def _normalize_text(text: str) -> str:
    cleaned = str(text or "").replace("\n", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"[.]{3,}", ".", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return cleaned


def _count_words(text: str) -> int:
    return len([part for part in _normalize_text(text).split(" ") if part])


def _max_words_for_duration(duration: float) -> int:
    if duration < 1.5:
        return 4
    if duration <= 2.5:
        return 7
    return max(8, min(18, int(duration * 2.6)))


def _classify_style(index: int, text: str) -> str:
    lowered = text.lower()
    if index == 0:
        return "hook"
    if "?" in text or lowered.startswith(("ai ", "gì", "sao", "vì sao", "thế nào", "liệu")):
        return "question"
    if any(hint in lowered for hint in WARNING_HINTS):
        return "warning"
    if any(hint in lowered for hint in EXPLANATION_HINTS):
        return "explanation"
    if any(hint in lowered for hint in PUNCHLINE_HINTS) or text.endswith("!"):
        return "punchline"
    return "narration"


def _trim_to_word_budget(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text

    clauses = re.split(r"(?<=[,.!?;:])\s+", text)
    picked: list[str] = []
    count = 0
    for clause in clauses:
        clause_words = clause.split()
        if not clause_words:
            continue
        if count + len(clause_words) <= max_words:
            picked.append(clause)
            count += len(clause_words)
            continue
        remaining = max_words - count
        if remaining > 0:
            picked.append(" ".join(clause_words[:remaining]))
        break

    result = " ".join(picked).strip(" ,;:")
    return result or " ".join(words[:max_words])


def _shorten_text(text_vi: str, duration: float) -> tuple[str, str]:
    text = _normalize_text(text_vi)
    original = text

    for old, new in SHORTEN_REPLACEMENTS:
        text = re.sub(rf"\b{re.escape(old)}\b", new, text, flags=re.IGNORECASE)
        text = _normalize_text(text)

    text = re.sub(r"\((.*?)\)", "", text)
    text = _normalize_text(text)

    max_words = _max_words_for_duration(duration)
    shortened = _trim_to_word_budget(text, max_words)
    shortened = _normalize_text(shortened)

    if duration < 1.5:
        shortened = _trim_to_word_budget(shortened, min(max_words, 4))
    elif duration <= 2.5:
        shortened = _trim_to_word_budget(shortened, min(max_words, 7))

    note = "giữ nguyên, chỉ làm gọn nhịp đọc"
    if _count_words(shortened) < _count_words(original):
        note = "rút gọn để khớp thời lượng"
    elif shortened != original:
        note = "làm gọn câu để đọc tự nhiên hơn"

    return shortened or original, note


def direct_segment(segment: dict, index: int) -> dict:
    text_vi = _normalize_text(segment.get("text_vi", ""))
    duration = float(segment.get("duration", 0.0) or 0.0)
    style = _classify_style(index, text_vi)
    text_tts, note = _shorten_text(text_vi, duration)

    directed = {
        "id": segment.get("id"),
        "text": segment.get("text"),
        "start": segment.get("start"),
        "end": segment.get("end"),
        "duration": segment.get("duration"),
        "text_vi": segment.get("text_vi"),
        "text_tts": text_tts,
        "style": style,
        "energy": STYLE_ENERGY[style],
        "pause_before": 0.0,
        "pause_after": STYLE_PAUSE_AFTER[style],
        "note": note,
    }
    return directed


def direct_transcript(segments: list[dict]) -> list[dict]:
    return [direct_segment(segment, index) for index, segment in enumerate(segments)]


def run_ai_director(input_path: str | Path, output_path: str | Path | None = None) -> tuple[list[dict], Path]:
    input_file = Path(input_path)
    if output_path is None:
        output_file = input_file
    else:
        output_file = Path(output_path)

    segments = json.loads(input_file.read_text(encoding="utf-8"))
    directed = direct_transcript(segments)
    output_file.write_text(json.dumps(directed, ensure_ascii=False, indent=2), encoding="utf-8")
    return directed, output_file

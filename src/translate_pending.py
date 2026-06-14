"""Write TRANSLATE_PENDING.txt with instructions for manual translation."""

from __future__ import annotations

import os


def write_hint(work_dir: str, target_lang: str, source_lang: str) -> str:
    """Create ``<work_dir>/TRANSLATE_PENDING.txt`` and return its path."""
    is_vi = target_lang == "vi-VN"
    target_name = "Vietnamese" if is_vi else "Japanese"
    out_file = "transcript_vi.json" if is_vi else "transcript_jp.json"
    resume_script = "pipeline_vi.py" if is_vi else "pipeline.py"
    pace = (
        "Vietnamese: keep spoken phrasing short enough to fit naturally in each segment"
        if is_vi
        else "Japanese: keep spoken phrasing compact and natural for dubbing"
    )

    if is_vi:
        extra_fields = """- Add these Vietnamese fields per segment:
  - "text_vi": subtitle-friendly Vietnamese translation
  - "text_tts": spoken Vietnamese optimized for TTS timing
  - "style": one of narration, hook, question, punchline, warning, explanation
  - "energy": float from 0.0 to 1.0
- If a segment is already short and natural, "text_tts" can be the same as "text_vi".
- Do not add outside information.
- Do not use markdown.
- Keep the meaning accurate, but make the Vietnamese sound natural for short-form video."""
        style_rules = """- Tone: natural Vietnamese for YouTube / TikTok review voice.
- Use ban / minh / cac ban naturally. Avoid overly formal wording.
- Drop filler sounds and unnecessary padding.
- If the segment is very short, make "text_tts" extremely short.
- Keep "text_vi" readable for subtitle use.
- Suggested style and energy:
  - hook: 0.75
  - question: 0.70
  - punchline: 0.80
  - warning: 0.75
  - explanation: 0.55
  - narration: 0.55"""
        verify_line = (
            f"python -c \"import json; d=json.load(open(r'{work_dir}/{out_file}', encoding='utf-8')); "
            "print('segments:', len(d)); print('first text_vi:', d[0].get('text_vi')); "
            "print('first text_tts:', d[0].get('text_tts'))\""
        )
    else:
        extra_fields = """- Add one field per segment:
  - "text_jp": Japanese translation of "text"."""
        style_rules = """- Use casual plain Japanese.
- Keep lines concise enough for dubbing."""
        verify_line = (
            f"python -c \"import json; d=json.load(open(r'{work_dir}/{out_file}', encoding='utf-8')); "
            "print('segments:', len(d)); print('first text_jp:', d[0].get('text_jp'))\""
        )

    hint_path = os.path.join(work_dir, "TRANSLATE_PENDING.txt")
    with open(hint_path, "w", encoding="utf-8") as f:
        f.write(
            f"""TRANSLATION STEP PENDING
========================

Source language : {source_lang}
Target language : {target_lang} ({target_name})
Work directory  : {work_dir}

The pipeline stopped at Step 4 because {out_file} does not exist yet.
Create that file, then resume the pipeline.

1. Open transcript_original.json in this folder.
2. Open ChatGPT or Gemini in a fresh chat.
3. Paste the prompt below.
4. Paste the entire contents of transcript_original.json right after the prompt.
5. Save the AI result as {out_file} in this folder with UTF-8 encoding.
6. Resume:

    python {resume_script} --resume "{work_dir}" --file <original_video.mp4>

----- PROMPT TO COPY -----
You are translating an ASR transcript for a YouTube dub from {source_lang} to {target_name}.
Below is a JSON array of segments. Each segment has:
- id
- text
- start
- end
- duration

OUTPUT FORMAT (STRICT):
- Return one JSON array only.
- Keep the same length, order, and ids.
- Preserve the original fields: id, text, start, end, duration.
{extra_fields}
- Output valid JSON only. No markdown fences. No commentary.

STYLE:
{style_rules}

DURATION AWARE:
- Each segment must stay short enough for dubbing.
- {pace}
- If timing is tight, shorten the spoken field first.
- Keep important meaning.

CONSISTENCY:
- Keep names, repeated terms, and pronouns consistent across the full transcript.

Now translate this JSON and return only the JSON array:

(paste transcript_original.json contents here)
----- END PROMPT -----

If the AI wraps the JSON in markdown fences, remove them before saving.
Verify the saved file with:

    {verify_line}

The pipeline will detect {out_file} on resume and continue with TTS, audio fitting,
video merge, and export.
"""
        )
    return hint_path

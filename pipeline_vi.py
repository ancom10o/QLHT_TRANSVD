"""Vietnamese video dubbing pipeline CLI entry point."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import config
from src.audio_extractor import extract_audio
from src.audio_merger import fit_segments_to_timeline, merge_segments
from src.auto_translator import translate_work_dir as auto_translate_work_dir
from src.content_generator import generate_content
from src.downloader import download_video
from src.gemini_translator import translate_transcript_with_gemini
from src.srt_generator import generate_srt
from src.synthesizer_vi import get_style_speed, synthesize_segment_vi
from src.transcriber import save_transcript, transcribe
from src.translate_pending import write_hint as _write_translate_pending_hint
from src.utils import ensure_dir, get_ffmpeg_command, setup_logging
from src.video_merger import merge_video
from src.vocal_separator import separate_vocals

logger = setup_logging("pipeline_vi")

LANG_MAP = {
    "en": "en-US",
    "ja": "ja-JP",
    "zh": "zh-CN",
    "en-US": "en-US",
    "ja-JP": "ja-JP",
    "zh-CN": "zh-CN",
    "zh-HK": "zh-HK",
    "zh-TW": "zh-TW",
}


def _build_timing_guide(report: dict, segments: list[dict], tts_results: list[dict]) -> dict:
    guide = {
        "session_id": report["session_id"],
        "source_url": report["source_url"],
        "target_language": "vi-VN",
        "summary": {
            "total_segments": report["total_segments"],
            "original_duration": report["total_original_duration"],
            "vi_duration": report["total_tts_duration"],
            "ratio": round(report["total_tts_duration"] / report["total_original_duration"], 2)
            if report["total_original_duration"] > 0 else 0,
            "segments_need_edit": 0,
            "segments_ok": 0,
        },
        "segments": [],
    }

    need_edit = 0
    for seg, tts in zip(segments, tts_results):
        diff = round(tts["actual_duration"] - seg["duration"], 2)

        if abs(diff) <= seg["duration"] * 0.3:
            status = "OK"
        elif diff > 0:
            status = "TOO_LONG"
            need_edit += 1
        else:
            status = "TOO_SHORT"
            need_edit += 1

        guide["segments"].append({
            "id": seg["id"],
            "text_original": seg["text"],
            "text_vi": seg.get("text_vi", ""),
            "start": seg["start"],
            "end": seg["end"],
            "original_duration": seg["duration"],
            "vi_duration": tts["actual_duration"],
            "diff_seconds": diff,
            "speed_adjusted": tts["speed_adjusted"],
            "rate_applied": tts.get("rate_applied", ""),
            "overflow_seconds": tts.get("overflow_seconds", 0.0),
            "words_per_second": tts.get("words_per_second", 0.0),
            "duration_status": tts.get("duration_status", "OK"),
            "status": status,
            "edit_hint": (
                f"VI dai hon {abs(diff):.1f}s" if diff > 0 else f"VI ngan hon {abs(diff):.1f}s"
            ) if status != "OK" else "OK",
        })

    guide["summary"]["segments_need_edit"] = need_edit
    guide["summary"]["segments_ok"] = report["total_segments"] - need_edit
    return guide


def _get_default_vi_output_dir() -> str:
    if config.VIETNAMESE_OUTPUT_DIR:
        return config.VIETNAMESE_OUTPUT_DIR
    return os.path.join(config.OUTPUT_DIR, "VN")


def _count_words(text: str) -> int:
    return len([part for part in text.strip().split() if part])


def _next_output_suffix(work_dir: str, *, resume_dir: str | None) -> str:
    if not resume_dir:
        return ""

    base_video = os.path.join(work_dir, "dubbed_video.mp4")
    if not os.path.exists(base_video):
        return ""

    version = 2
    while True:
        suffix = f"_v{version}"
        candidate = os.path.join(work_dir, f"dubbed_video{suffix}.mp4")
        if not os.path.exists(candidate):
            return suffix
        version += 1


def _with_suffix(filename: str, suffix: str) -> str:
    if not suffix:
        return filename
    stem, ext = os.path.splitext(filename)
    return f"{stem}{suffix}{ext}"


def _get_tts_text_and_field(segment: dict) -> tuple[str, str]:
    text_tts = str(segment.get("text_tts", "") or "").strip()
    if text_tts:
        return text_tts, "text_tts"

    text_vi = str(segment.get("text_vi", "") or "").strip()
    if text_vi:
        return text_vi, "text_vi"

    text_fallback = str(segment.get("text", "") or "").strip()
    if text_fallback:
        return text_fallback, "text"

    segment_id = segment.get("id", "?")
    raise ValueError(
        f"Segment {segment_id} is missing text_tts, text_vi, and text in transcript_vi.json"
    )


def _get_subtitle_text(segment: dict) -> str:
    text_vi = str(segment.get("text_vi", "") or "").strip()
    if text_vi:
        return text_vi

    text_tts = str(segment.get("text_tts", "") or "").strip()
    if text_tts:
        return text_tts

    text_fallback = str(segment.get("text", "") or "").strip()
    if text_fallback:
        return text_fallback

    segment_id = segment.get("id", "?")
    raise ValueError(
        f"Segment {segment_id} is missing text_vi, text_tts, and text for transcript_vi.srt"
    )


def _has_directed_vi_fields(segments: list[dict]) -> bool:
    return any(
        str(seg.get("text_vi", "") or "").strip() or str(seg.get("text_tts", "") or "").strip()
        for seg in segments
    )


def _log_translation_shape(segments: list[dict]) -> None:
    if _has_directed_vi_fields(segments):
        logger.info("Loaded translated transcript with text_vi/text_tts fields")
        return

    logger.warning(
        "Loaded translated transcript without text_vi/text_tts; "
        "pipeline will fall back to the translated text field for subtitle and TTS"
    )


def _classify_duration_status(actual_duration: float, target_duration: float) -> str:
    if actual_duration <= target_duration:
        return "OK"
    if actual_duration <= target_duration * 1.15:
        return "WARNING"
    if actual_duration <= target_duration * 1.30:
        return "LONG"
    return "TOO_LONG"


def _log_segment_timing(segment_id: int, original_duration: float, tts_result: dict) -> None:
    logger.info(
        f"[{segment_id}] original={original_duration:.2f}s "
        f"tts={tts_result.get('actual_duration', 0.0):.2f}s "
        f"speed={tts_result.get('speed_ratio', 1.0):.2f}x "
        f"overflow={tts_result.get('overflow_seconds', 0.0):.2f}s"
    )

    status = tts_result.get("duration_status", "OK")
    if status in {"WARNING", "LONG"}:
        logger.warning(
            f"[{segment_id}] duration status={status} "
            f"wps={tts_result.get('words_per_second', 0.0):.2f}"
        )
    elif status == "TOO_LONG":
        logger.error(
            f"[{segment_id}] TOO_LONG_SEGMENT "
            f"wps={tts_result.get('words_per_second', 0.0):.2f} "
            f"- consider shortening text_vi"
        )


def _ask_voice_gender() -> str:
    if config.VIETNAMESE_VOICEID:
        logger.info("Using VIETNAMESE_VOICEID from .env")
        return config.VIETNAMESE_VOICEID

    print("\n" + "=" * 40)
    print("Chon giong doc / Choose voice:")
    print("  1. Nam (Male)")
    print("  2. Nu (Female)")
    print("=" * 40)

    while True:
        choice = input("Nhap 1 hoac 2 (Enter 1 or 2): ").strip()
        if choice == "1":
            voice_id = config.VIETNAMESE_VOICEID_MALE
            logger.info(f"Selected: Male voice ({voice_id})")
            return voice_id
        if choice == "2":
            voice_id = config.VIETNAMESE_VOICEID_FEMALE
            logger.info(f"Selected: Female voice ({voice_id})")
            return voice_id
        print("Vui long nhap 1 hoac 2.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vietnamese Video Dubbing Pipeline: EN/JA -> VI")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--url", help="YouTube/TikTok video URL (default: VIDEO_URL from .env)")
    group.add_argument("--file", help="Local video file path")

    parser.add_argument(
        "--source-lang",
        default=config.DEFAULT_SOURCE_LANG,
        help=(
            "Source language: en, ja, zh, en-US, ja-JP, zh-CN, zh-HK, zh-TW "
            f"(default: {config.DEFAULT_SOURCE_LANG})"
        ),
    )
    parser.add_argument(
        "--voice",
        choices=["male", "female"],
        default=None,
        help="Voice gender: male or female (if not set, will ask interactively)",
    )
    parser.add_argument("--skip-video", action="store_true", help="Skip final video merge")
    parser.add_argument(
        "--output-dir",
        default=_get_default_vi_output_dir(),
        help="Output directory",
    )
    parser.add_argument("--resume", metavar="WORK_DIR", help="Resume an existing work directory")
    parser.add_argument(
        "--bg-mode",
        choices=["demucs", "duck", "none"],
        default="demucs",
        help="How to handle the original audio under the VI narration",
    )
    parser.add_argument(
        "--bg-duck-db",
        type=float,
        default=-12.0,
        help="Gain (dB) applied to original audio in duck mode",
    )
    parser.add_argument(
        "--no-bg-music",
        action="store_true",
        help="Deprecated alias for --bg-mode=none",
    )

    args = parser.parse_args()
    if args.no_bg_music:
        args.bg_mode = "none"

    if not args.url and not args.file and not args.resume:
        if config.VIETNAMESE_VIDEO_URL:
            args.url = config.VIETNAMESE_VIDEO_URL
            logger.info(f"Using VIETNAMESE_VIDEO_URL from .env: {args.url}")
        elif config.VIDEO_URL:
            args.url = config.VIDEO_URL
            logger.info(f"Using VIDEO_URL from .env: {args.url}")
        else:
            parser.error("No video specified. Use --url, --file, --resume, or set VIDEO_URL in .env")

    if args.voice == "male":
        args.voice_id = config.VIETNAMESE_VOICEID_MALE
    elif args.voice == "female":
        args.voice_id = config.VIETNAMESE_VOICEID_FEMALE
    elif config.VIETNAMESE_VOICEID:
        args.voice_id = config.VIETNAMESE_VOICEID
        logger.info("Using VIETNAMESE_VOICEID from .env")
    elif config.VOICE_TYPE == "male":
        args.voice_id = config.VIETNAMESE_VOICEID_MALE
        logger.info("Using VOICE_TYPE=male from .env")
    elif config.VOICE_TYPE == "female":
        args.voice_id = config.VIETNAMESE_VOICEID_FEMALE
        logger.info("Using VOICE_TYPE=female from .env")
    else:
        args.voice_id = _ask_voice_gender()

    return args


def _resolve_video(work_dir: str, url: str | None, file_path: str | None) -> str:
    if file_path:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Video file not found: {file_path}")
        return file_path

    video_exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
    output_prefixes = ("dubbed_video",)
    for filename in sorted(os.listdir(work_dir)):
        lower = filename.lower()
        if not lower.endswith(video_exts):
            continue
        if any(lower.startswith(prefix) for prefix in output_prefixes):
            continue
        cached = os.path.join(work_dir, filename)
        logger.info(f"Reusing existing video: {cached}")
        return cached

    if url:
        return download_video(url, work_dir)

    raise RuntimeError(
        f"No source video found in {work_dir} and no --url/--file given. "
        "Pass --file <path> on resume if the original is outside work_dir."
    )


def run_pipeline_vi(
    url: str | None,
    file_path: str | None,
    source_lang: str,
    voice_id: str,
    skip_video: bool,
    output_dir: str,
    resume_dir: str | None = None,
    bg_mode: str = "demucs",
    bg_duck_db: float = -12.0,
) -> dict:
    start_time = time.time()
    disable_auto_translate = os.getenv("DISABLE_AUTO_TRANSLATE", "").strip() == "1"

    lang_code = LANG_MAP.get(source_lang, source_lang)
    logger.info(f"Source language: {lang_code} -> Vietnamese")

    if resume_dir:
        if not os.path.isdir(resume_dir):
            raise FileNotFoundError(f"Resume directory not found: {resume_dir}")
        work_dir = resume_dir
        folder_name = os.path.basename(os.path.normpath(work_dir))
        logger.info(f"Resuming work directory: {work_dir}")
    else:
        folder_name = datetime.now().strftime("%Y%m%d%H%M%S") + "_vi"
        work_dir = ensure_dir(os.path.join(output_dir, folder_name))
        logger.info(f"Output folder: {work_dir}")

    transcript_orig_path = os.path.join(work_dir, "transcript_original.json")
    transcript_vi_path = os.path.join(work_dir, "transcript_vi.json")
    audio_path = os.path.join(work_dir, "original_audio.wav")
    output_suffix = _next_output_suffix(work_dir, resume_dir=resume_dir)
    if output_suffix:
        logger.info(f"Versioned resume output detected, writing new files with suffix {output_suffix}")

    logger.info("=" * 60)
    logger.info("STEP 1: Acquiring video")
    video_path = _resolve_video(work_dir, url, file_path)
    logger.info(f"Video: {video_path}")

    logger.info("=" * 60)
    logger.info("STEP 2: Extracting audio")
    if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
        logger.info(f"Reusing existing audio: {audio_path}")
    else:
        extract_audio(video_path, audio_path)

    background_path: str | None = None
    background_gain_db = 0.0
    if bg_mode == "demucs":
        logger.info("=" * 60)
        logger.info("STEP 2.5: Separating vocals from original audio (Demucs)")
        sep = separate_vocals(audio_path, work_dir)
        background_path = sep.get("no_vocals")
        if background_path is None:
            logger.warning("Vocal separation unavailable - dubbed audio will use a silent base")
    elif bg_mode == "duck":
        logger.info("=" * 60)
        logger.info(f"STEP 2.5: Ducking original audio by {bg_duck_db:+.1f} dB (no vocal separation)")
        background_path = audio_path
        background_gain_db = bg_duck_db
    elif bg_mode == "none":
        logger.info("STEP 2.5 skipped: --bg-mode=none, dubbed audio uses silent base")

    logger.info("=" * 60)
    logger.info("STEP 3: Transcribing audio (ASR)")
    if os.path.exists(transcript_orig_path):
        logger.info(f"Reusing existing transcript: {transcript_orig_path}")
        with open(transcript_orig_path, encoding="utf-8") as f:
            segments = json.load(f)
        logger.info(f"Loaded {len(segments)} segments from cache")
    else:
        segments = transcribe(audio_path, lang_code)
        save_transcript(segments, transcript_orig_path)
        generate_srt(
            segments,
            os.path.join(work_dir, "transcript_original.srt"),
            text_field="text",
        )
        logger.info(f"Transcribed {len(segments)} segments")

    logger.info("=" * 60)
    logger.info("STEP 4: Translating to Vietnamese")
    if os.path.exists(transcript_vi_path):
        logger.info(f"Reusing existing translation: {transcript_vi_path}")
        with open(transcript_vi_path, encoding="utf-8") as f:
            segments = json.load(f)
        _log_translation_shape(segments)
    elif config.GOOGLE_API_KEY and not disable_auto_translate:
        logger.info(
            "GOOGLE_API_KEY detected - auto translating transcript with Gemini model %s",
            config.TRANSLATION_MODEL_ID,
        )
        try:
            segments = translate_transcript_with_gemini(
                segments=segments,
                api_key=config.GOOGLE_API_KEY,
                model_id=config.TRANSLATION_MODEL_ID,
                source_lang=source_lang,
            )
            with open(transcript_vi_path, "w", encoding="utf-8") as f:
                json.dump(segments, f, ensure_ascii=False, indent=2)
            logger.info(f"Auto-translated transcript saved: {transcript_vi_path}")
        except Exception as exc:
            logger.error("Gemini dubbing translation failed: %s", exc)
            logger.info("Trying strict JSON auto translator before falling back to manual translation")
            if auto_translate_work_dir(work_dir):
                with open(transcript_vi_path, encoding="utf-8") as f:
                    segments = json.load(f)
                _log_translation_shape(segments)
                logger.info("Strict JSON auto translation succeeded")
            else:
                _write_translate_pending_hint(work_dir, "vi-VN", source_lang)
                logger.warning(
                    "Translation pending - Gemini failed, see TRANSLATE_PENDING.txt in work dir"
                )
                return {"status": "translate_pending", "work_dir": work_dir}
    else:
        if disable_auto_translate:
            logger.info("Auto translation disabled for this run - waiting for manual conversion")
        _write_translate_pending_hint(work_dir, "vi-VN", source_lang)
        logger.warning("Translation pending - see TRANSLATE_PENDING.txt in work dir")
        return {"status": "translate_pending", "work_dir": work_dir}

    subtitle_segments = []
    for seg in segments:
        seg_copy = dict(seg)
        seg_copy["subtitle_text"] = _get_subtitle_text(seg)
        subtitle_segments.append(seg_copy)

    generate_srt(
        subtitle_segments,
        os.path.join(work_dir, _with_suffix("transcript_vi.srt", output_suffix)),
        text_field="subtitle_text",
    )

    logger.info("=" * 60)
    logger.info("STEP 5: Synthesizing Vietnamese audio (LucyLab TTS)")
    seg_dir = ensure_dir(os.path.join(work_dir, _with_suffix("segments", output_suffix)))
    tts_results = []
    from pydub import AudioSegment as _ASeg

    for seg in segments:
        seg_path = os.path.join(seg_dir, f"seg_{seg['id']:03d}.wav")
        tts_text, tts_field = _get_tts_text_and_field(seg)
        style = str(seg.get("style", "narration") or "narration")
        style_speed = get_style_speed(style)
        logger.info(
            "[TTS]\n"
            f"segment={seg['id']}\n"
            f"style={style}\n"
            f"speed={style_speed:.2f}\n"
            f"text={tts_text!r}"
        )
        logger.info(
            f"[{seg['id']}] tts_field={tts_field} "
            f"style={style} "
            f"energy={seg.get('energy', '-')!s}"
        )
        if os.path.exists(seg_path) and os.path.getsize(seg_path) > 0:
            cached = _ASeg.from_wav(seg_path)
            word_count = _count_words(tts_text)
            words_per_second = word_count / seg["duration"] if seg["duration"] > 0 else 0.0
            actual_duration = round(len(cached) / 1000.0, 3)
            result = {
                "path": seg_path,
                "actual_duration": actual_duration,
                "speed_adjusted": False,
                "rate_applied": f"{style_speed}x (cached)",
                "speed_ratio": style_speed,
                "overflow_seconds": round(max(0.0, actual_duration - seg["duration"]), 3),
                "original_duration": seg["duration"],
                "char_count": len(tts_text),
                "word_count": word_count,
                "words_per_second": round(words_per_second, 2),
                "duration_status": _classify_duration_status(actual_duration, seg["duration"]),
                "style": style,
            }
            logger.info(
                f"  Segment {seg['id']}: cached ({result['actual_duration']:.1f}s, "
                f"target {seg['duration']:.1f}s)"
            )
        else:
            result = synthesize_segment_vi(
                text_vi=tts_text,
                output_path=seg_path,
                target_duration=seg["duration"],
                voice_id=voice_id,
                segment_id=seg["id"],
                style=style,
            )
            logger.info(
                f"  Segment {seg['id']}: {result['actual_duration']:.1f}s "
                f"(target: {seg['duration']:.1f}s, speed: {result['rate_applied']})"
            )
        _log_segment_timing(seg["id"], seg["duration"], result)
        tts_results.append(result)

    logger.info("=" * 60)
    slow_factor = config.AUDIO_SLOW_FACTOR
    total_duration = max(seg["end"] for seg in segments) + 1.0 if segments else 0

    if slow_factor < 0.999:
        slow_pct = round((1.0 - slow_factor) * 100)
        ffmpeg_cmd = get_ffmpeg_command()
        logger.info(f"STEP 6a: Slowing segments {slow_pct}% (atempo={slow_factor})")
        slow_dir = ensure_dir(
            os.path.join(work_dir, _with_suffix(f"segments_slow{slow_pct}", output_suffix))
        )
        for seg in segments:
            src = os.path.join(seg_dir, f"seg_{seg['id']:03d}.wav")
            dst = os.path.join(slow_dir, f"seg_{seg['id']:03d}.wav")
            if os.path.exists(src):
                subprocess.run(
                    [ffmpeg_cmd, "-y", "-i", src, "-filter:a", f"atempo={slow_factor}", dst],
                    capture_output=True,
                    text=True,
                )
        pre_fit_dir = slow_dir
    else:
        logger.info("STEP 6a skipped: AUDIO_SLOW_FACTOR is neutral")
        pre_fit_dir = seg_dir

    logger.info("STEP 6b: Fitting segments to timeline (avoid overlap)")
    fit_dir = ensure_dir(os.path.join(work_dir, _with_suffix("segments_fit", output_suffix)))
    fit_adjustments = fit_segments_to_timeline(
        segments,
        pre_fit_dir,
        fit_dir,
        max_speedup=config.VIETNAMESE_TTS_MAX_SPEED,
        allowed_overflow_s=config.VIETNAMESE_TIMELINE_MAX_OVERFLOW,
    )

    fit_log_path = os.path.join(work_dir, _with_suffix("fit_adjustments.json", output_suffix))
    with open(fit_log_path, "w", encoding="utf-8") as f:
        json.dump(fit_adjustments, f, ensure_ascii=False, indent=2)

    logger.info("STEP 6c: Merging audio segments")
    merged_audio_path = os.path.join(work_dir, _with_suffix("audio_vi_full.wav", output_suffix))
    merge_segments(
        segments,
        fit_dir,
        merged_audio_path,
        total_duration,
        background_path=background_path,
        background_gain_db=background_gain_db,
    )

    dubbed_video_path = None
    if not skip_video:
        logger.info("=" * 60)
        logger.info("STEP 7: Creating dubbed video")
        dubbed_video_path = os.path.join(work_dir, _with_suffix("dubbed_video.mp4", output_suffix))
        merge_video(video_path, merged_audio_path, dubbed_video_path)

    content_result = {"thumbnails": [], "metadata": {}}
    if config.GOOGLE_API_KEY:
        logger.info("=" * 60)
        logger.info("STEP 8: Generating thumbnails & YouTube metadata")
        try:
            content_result = generate_content(
                segments=segments,
                target_lang="vi-VN",
                source_url=url,
                output_dir=work_dir,
                api_key=config.GOOGLE_API_KEY,
                image_model_id=config.IMAGE_MODEL_ID,
                content_model_id=config.CONTENT_MODEL_ID,
            )
            logger.info(f"  Thumbnail prompts: {content_result.get('thumbnail_prompts_file', 'N/A')}")
            logger.info(f"  Metadata: {content_result.get('metadata_file', 'N/A')}")
        except Exception as exc:
            logger.error(f"Content generation failed (non-fatal): {exc}")
    else:
        logger.info("Skipping thumbnail/metadata generation (GOOGLE_API_KEY not set)")

    elapsed = time.time() - start_time
    report = {
        "session_id": folder_name,
        "source_url": url,
        "source_language": lang_code,
        "target_language": "vi-VN",
        "voice_id": voice_id,
        "total_segments": len(segments),
        "total_original_duration": round(sum(s["duration"] for s in segments), 3),
        "total_tts_duration": round(sum(r["actual_duration"] for r in tts_results), 3),
        "segments_speed_adjusted": sum(1 for r in tts_results if r["speed_adjusted"]),
        "processing_time_seconds": round(elapsed, 1),
        "output_dir": work_dir,
        "files": {
            "original_audio": audio_path,
            "transcript_original_json": os.path.join(work_dir, "transcript_original.json"),
            "transcript_original_srt": os.path.join(work_dir, "transcript_original.srt"),
            "transcript_vi_json": os.path.join(work_dir, "transcript_vi.json"),
            "transcript_vi_srt": os.path.join(work_dir, _with_suffix("transcript_vi.srt", output_suffix)),
            "audio_vi_full": merged_audio_path,
            "dubbed_video": dubbed_video_path,
            "thumbnails": content_result.get("thumbnails", []),
            "youtube_metadata": content_result.get("metadata_file"),
        },
    }

    report_path = os.path.join(work_dir, _with_suffix("report.json", output_suffix))
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    timing_guide = _build_timing_guide(report, segments, tts_results)
    timing_path = os.path.join(work_dir, _with_suffix("timing_guide.json", output_suffix))
    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(timing_guide, f, ensure_ascii=False, indent=2)
    logger.info(f"Timing guide: {timing_path}")

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE (Vietnamese)")
    logger.info(f"  Output:    {work_dir}")
    logger.info(f"  Segments:  {report['total_segments']}")
    logger.info(
        f"  Duration:  {report['total_original_duration']:.1f}s original, "
        f"{report['total_tts_duration']:.1f}s VI audio"
    )
    logger.info(f"  Adjusted:  {report['segments_speed_adjusted']} segments speed-adjusted")
    logger.info(f"  Time:      {elapsed:.1f}s")
    logger.info("=" * 60)

    return report


def main():
    args = parse_args()
    try:
        run_pipeline_vi(
            url=args.url,
            file_path=args.file,
            source_lang=args.source_lang,
            voice_id=args.voice_id,
            skip_video=args.skip_video,
            output_dir=args.output_dir,
            resume_dir=args.resume,
            bg_mode=args.bg_mode,
            bg_duck_db=args.bg_duck_db,
        )
    except Exception as exc:
        logger.error(f"Pipeline failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

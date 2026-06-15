import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

import config
from src.auto_translator import translate_work_dir as auto_translate_work_dir
from src.downloader import preview_video


ROOT_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = ROOT_DIR / "uploads"
OUTPUT_DIR = ROOT_DIR / "output"
UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def _workspace_path(path: str | Path) -> Path:
    value = Path(path).resolve()
    root = ROOT_DIR.resolve()
    if root not in value.parents and value != root:
        raise HTTPException(status_code=400, detail="Path is outside workspace")
    return value


def _format_duration(seconds: float | int | None) -> str:
    total = int(seconds or 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _detect_stage(line: str) -> Optional[str]:
    checks = [
        ("STEP 1:", "Download / load file"),
        ("STEP 2: Extracting audio", "Extract audio"),
        ("STEP 3: Transcribing audio", "ASR"),
        ("STEP 4: Translating to Vietnamese", "Waiting for translation"),
        ("STEP 5: Synthesizing Vietnamese audio", "TTS"),
        ("STEP 6c: Merging audio segments", "Mix audio"),
        ("STEP 7: Creating dubbed video", "Export video"),
        ("PIPELINE COMPLETE", "Complete"),
    ]
    for needle, stage in checks:
        if needle in line:
            return stage
    return None


def _find_source_video(work_dir: Path) -> Optional[Path]:
    for candidate in sorted(work_dir.iterdir()):
        if candidate.is_file() and candidate.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
            if candidate.name.lower().startswith("dubbed_video"):
                continue
            return candidate
    return None


def _find_latest_dubbed_video(work_dir: Path) -> Optional[Path]:
    candidates = []
    for candidate in work_dir.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() != ".mp4":
            continue
        if candidate.name == "dubbed_video.mp4":
            candidates.append((1, candidate))
            continue
        if candidate.stem.startswith("dubbed_video_v") and candidate.stem[14:].isdigit():
            candidates.append((int(candidate.stem[14:]), candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _segment_rows_from_json(raw_text: str) -> list[dict]:
    try:
        segments = json.loads(raw_text)
    except json.JSONDecodeError:
        return []

    rows = []
    for seg in segments if isinstance(segments, list) else []:
        start = float(seg.get("start", 0.0) or 0.0)
        end = float(seg.get("end", 0.0) or 0.0)
        duration = float(seg.get("duration", max(0.0, end - start)) or 0.0)
        rows.append(
            {
                "id": seg.get("id", ""),
                "duration": round(duration, 2),
                "text": seg.get("text", ""),
            }
        )
    return rows


@dataclass
class JobState:
    running: bool = False
    status: str = "idle"
    stage: str = "Idle"
    logs: list[str] = field(default_factory=list)
    work_dir: Optional[str] = None
    video_path: Optional[str] = None
    source_lang: Optional[str] = None
    voice: Optional[str] = None
    bg_mode: Optional[str] = None
    process: Optional[subprocess.Popen] = None
    output_video: Optional[str] = None
    error: Optional[str] = None
    preview: Optional[dict] = None
    pending_url: Optional[str] = None
    created_at: float = field(default_factory=time.time)

    def reset(self) -> None:
        self.running = False
        self.status = "idle"
        self.stage = "Idle"
        self.logs = []
        self.work_dir = None
        self.video_path = None
        self.source_lang = None
        self.voice = None
        self.bg_mode = None
        self.process = None
        self.output_video = None
        self.error = None
        self.preview = None
        self.pending_url = None
        self.created_at = time.time()


app = FastAPI(title="Auto Translate Video Local UI")
job = JobState()
job_lock = threading.Lock()


def _append_log(line: str) -> None:
    with job_lock:
        job.logs.append(line.rstrip())
        if len(job.logs) > 2000:
            job.logs = job.logs[-2000:]

        stage = _detect_stage(line)
        if stage:
            job.stage = stage

        if "Output folder:" in line:
            job.work_dir = line.split("Output folder:", 1)[1].strip()
        elif "Resuming work directory:" in line:
            job.work_dir = line.split("Resuming work directory:", 1)[1].strip()

        if "Translation pending" in line:
            job.status = "waiting_translation"
            job.stage = "Waiting for translation"
            job.running = False

        if "PIPELINE COMPLETE" in line:
            job.status = "completed"
            job.stage = "Complete"
            job.running = False


def _finalize_process(returncode: int) -> None:
    with job_lock:
        job.process = None
        if job.status == "waiting_translation":
            job.running = False
            return
        if returncode == 0:
            job.running = False
            job.status = "completed"
            job.stage = "Complete"
            if job.work_dir:
                output_video = _find_latest_dubbed_video(Path(job.work_dir))
                if output_video and output_video.exists():
                    job.output_video = str(output_video)
        else:
            job.running = False
            job.status = "failed"
            job.stage = "Failed"
            job.error = f"Pipeline exited with code {returncode}"


def _run_pipeline(command: list[str], extra_env: Optional[dict[str, str]] = None) -> None:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    process = subprocess.Popen(
        command,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        env=env,
    )
    with job_lock:
        job.process = process
        job.running = True
        job.status = "running"
        job.stage = "Starting"

    assert process.stdout is not None
    for line in process.stdout:
        _append_log(line)

    returncode = process.wait()
    _finalize_process(returncode)


def _start_pipeline(
    command: list[str],
    *,
    source_lang: str,
    voice: str,
    bg_mode: str,
    video_path: Optional[str],
    extra_env: Optional[dict[str, str]] = None,
) -> None:
    with job_lock:
        if job.running:
            raise HTTPException(status_code=409, detail="A pipeline is already running")
        old_preview = job.preview
        old_pending_url = job.pending_url
        job.reset()
        job.preview = old_preview
        job.pending_url = old_pending_url
        job.source_lang = source_lang
        job.voice = voice
        job.bg_mode = bg_mode
        job.video_path = video_path
        job.status = "starting"
        job.stage = "Starting"
        job.logs.append("Launching pipeline...")

    thread = threading.Thread(target=_run_pipeline, args=(command, extra_env), daemon=True)
    thread.start()


def _build_command(*args: str) -> list[str]:
    return [sys.executable, str(ROOT_DIR / "pipeline_vi.py"), *args]


def _save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "video.mp4").suffix or ".mp4"
    folder = UPLOADS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    safe_name = Path(upload.filename or f"video{suffix}").name
    target = folder / safe_name
    with target.open("wb") as f:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return target


def _status_payload() -> dict:
    with job_lock:
        payload = {
            "running": job.running,
            "status": job.status,
            "stage": job.stage,
            "logs": job.logs[-500:],
            "work_dir": job.work_dir,
            "video_path": job.video_path,
            "source_lang": job.source_lang,
            "voice": job.voice,
            "bg_mode": job.bg_mode,
            "error": job.error,
            "output_video": job.output_video,
            "preview": job.preview,
            "pending_url": job.pending_url,
        }

    work_dir = Path(payload["work_dir"]).resolve() if payload["work_dir"] else None
    transcript_original = None
    transcript_original_rows = []
    transcript_vi_exists = False
    if work_dir and work_dir.exists():
        original_path = work_dir / "transcript_original.json"
        vi_path = work_dir / "transcript_vi.json"
        output_video = _find_latest_dubbed_video(work_dir)
        if original_path.exists():
            transcript_original = original_path.read_text(encoding="utf-8")
            transcript_original_rows = _segment_rows_from_json(transcript_original)
        transcript_vi_exists = vi_path.exists()
        if output_video and output_video.exists():
            payload["output_video"] = str(output_video)

    payload["transcript_original"] = transcript_original
    payload["transcript_original_rows"] = transcript_original_rows
    payload["transcript_vi_exists"] = transcript_vi_exists
    payload["output_video_url"] = (
        f"/api/file?path={payload['output_video']}" if payload.get("output_video") else None
    )
    return payload


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Auto Translate Video</title>
  <style>
    :root {
      --bg: #eef6ff;
      --panel: #ffffff;
      --line: #d5e4f2;
      --line-strong: #93b7d6;
      --soft: #eaf4ff;
      --accent: #c8e8ff;
      --accent-strong: #7cc3ff;
      --accent-deep: #2b7fc6;
      --text: #1c2a38;
      --muted: #5d7287;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at top left, rgba(150, 214, 255, 0.45), transparent 28%),
        radial-gradient(circle at top right, rgba(117, 198, 255, 0.28), transparent 24%),
        linear-gradient(180deg, #f8fcff 0%, #edf5fd 48%, #e8f1fb 100%);
      color: var(--text);
      font-family: "Segoe UI", Tahoma, sans-serif;
    }
    .app-shell {
      display: grid;
      grid-template-columns: 170px 1fr;
      min-height: 100vh;
    }
    .sidebar {
      background: linear-gradient(180deg, #fafdff 0%, #f0f8ff 100%);
      border-right: 1px solid var(--line);
      padding: 38px 0 24px;
      box-shadow: inset -1px 0 0 rgba(124, 195, 255, 0.12);
    }
    .brand-gap {
      height: 56px;
      margin-bottom: 18px;
      border-bottom: 1px solid var(--line);
    }
    .nav-item {
      display: block;
      width: 100%;
      padding: 14px 24px;
      border: 0;
      background: transparent;
      color: var(--text);
      text-align: left;
      cursor: pointer;
      font-size: 19px;
    }
    .nav-item.active {
      background: linear-gradient(90deg, rgba(126, 199, 255, 0.26), rgba(200, 232, 255, 0.9));
      color: var(--accent-deep);
      font-weight: 600;
    }
    .nav-note {
      padding: 18px 24px 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }
    .main {
      padding: 8px 20px 40px;
    }
    .hero {
      background: linear-gradient(135deg, #ffffff 0%, #f1f8ff 45%, #e4f2ff 100%);
      border: 1px solid var(--line);
      min-height: 52px;
      display: flex;
      align-items: center;
      justify-content: center;
      letter-spacing: 0.04em;
      font-size: 28px;
      margin-bottom: 16px;
      color: var(--accent-deep);
      box-shadow: 0 14px 34px rgba(73, 145, 207, 0.10);
    }
    .surface {
      background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(248,252,255,0.96));
      border: 1px solid var(--line);
      padding: 18px 24px 28px;
      box-shadow: 0 18px 40px rgba(66, 125, 176, 0.10);
    }
    .control-grid {
      display: grid;
      grid-template-columns: 1.08fr 0.92fr;
      gap: 26px;
      align-items: start;
    }
    .control-left {
      padding-right: 8px;
    }
    .file-row {
      display: flex;
      align-items: center;
      gap: 14px;
      margin-bottom: 14px;
      flex-wrap: wrap;
    }
    .file-label {
      min-width: 170px;
    }
    .file-name {
      color: var(--muted);
      font-size: 14px;
    }
    .field-line {
      display: grid;
      grid-template-columns: 170px 1fr;
      align-items: center;
      gap: 14px;
      margin-bottom: 14px;
    }
    .field-line.compact {
      max-width: 440px;
    }
    .field-line label {
      font-size: 16px;
      color: var(--text);
    }
    .url-row {
      display: grid;
      grid-template-columns: 1fr 120px;
      gap: 12px;
    }
    .pill,
    .text-input,
    .json-box,
    .soft-box,
    .status-chip,
    .action-btn {
      border: 1px solid var(--line-strong);
      border-radius: 12px;
      background: #fff;
    }
    .pill,
    .action-btn {
      min-height: 46px;
      padding: 10px 16px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      color: var(--text);
      font-size: 16px;
    }
    .action-btn {
      cursor: pointer;
      min-width: 138px;
    }
    .action-btn.primary {
      background: linear-gradient(180deg, #ffffff 0%, #dff1ff 100%);
      box-shadow: 0 8px 18px rgba(87, 165, 227, 0.16);
    }
    .action-btn.soft {
      background: linear-gradient(180deg, #ffffff 0%, #eff7ff 100%);
    }
    .action-btn.warn {
      background: linear-gradient(180deg, #ffffff 0%, #eef8ff 100%);
    }
    .action-btn:hover:not(:disabled) {
      border-color: var(--accent-strong);
      transform: translateY(-1px);
    }
    .action-btn:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
    .text-input,
    textarea.json-box,
    select.text-input {
      width: 100%;
      min-height: 46px;
      padding: 11px 14px;
      font-size: 15px;
      color: var(--text);
      background: rgba(255,255,255,0.96);
    }
    .text-input:focus,
    textarea.json-box:focus,
    select.text-input:focus {
      outline: none;
      border-color: var(--accent-strong);
      box-shadow: 0 0 0 4px rgba(124, 195, 255, 0.18);
    }
    .text-input::placeholder {
      color: #b7bdc8;
    }
    .select-like {
      max-width: 180px;
    }
    .preview-panel,
    .json-panel,
    .video-panel,
    .log-panel {
      background: linear-gradient(180deg, #f1f8ff 0%, #e7f2fd 100%);
      border: 1px solid #e0e4ea;
      border-radius: 22px;
      padding: 18px;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.7);
    }
    .preview-panel {
      min-height: 220px;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    .preview-panel img {
      width: 100%;
      max-height: 180px;
      object-fit: cover;
      border-radius: 14px;
      margin-bottom: 12px;
      background: #d6e9f8;
      box-shadow: 0 10px 18px rgba(82, 152, 212, 0.18);
    }
    .preview-empty,
    .video-empty {
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 100%;
      text-align: center;
      white-space: pre-line;
      color: #464e5d;
    }
    .button-row {
      display: flex;
      justify-content: center;
      gap: 22px;
      flex-wrap: wrap;
      margin: 14px 0 8px;
    }
    .section-title {
      margin: 28px 0 10px;
      font-size: 18px;
    }
    .dual-grid,
    .compare-grid,
    .quad-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }
    .panel-head {
      margin-bottom: 10px;
      font-size: 18px;
    }
    .json-box {
      resize: vertical;
      min-height: 340px;
      height: 340px;
      background: transparent;
    }
    .table-box {
      min-height: 340px;
      max-height: 340px;
      overflow: auto;
    }
    .table-box.tall {
      min-height: 360px;
      max-height: 360px;
    }
    .stacked-panel {
      display: grid;
      grid-template-rows: auto auto;
      gap: 18px;
    }
    .mini-output {
      min-height: 170px;
      resize: vertical;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      background: rgba(255,255,255,0.75);
      border-radius: 14px;
      overflow: hidden;
    }
    th, td {
      padding: 10px 12px;
      border-bottom: 1px solid #dadee6;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
    }
    th {
      position: sticky;
      top: 0;
      background: #dceeff;
      z-index: 1;
      color: #245f95;
    }
    .compare-grid .soft-box {
      min-height: 290px;
      background: linear-gradient(180deg, #eef7ff 0%, #e5f1fb 100%);
      padding: 18px;
    }
    .status-strip {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin: 10px 0 6px;
    }
    .notice-title {
      font-weight: 700;
      color: var(--accent-deep);
      margin-bottom: 4px;
    }
    .notice-text {
      color: var(--text);
      line-height: 1.5;
    }
    .floating-notice {
      position: fixed;
      top: 18px;
      right: 18px;
      width: min(380px, calc(100vw - 28px));
      z-index: 1000;
      padding: 14px 16px;
      border-radius: 18px;
      border: 1px solid var(--line-strong);
      background: linear-gradient(180deg, rgba(255,255,255,0.97) 0%, rgba(237,247,255,0.97) 100%);
      box-shadow: 0 18px 36px rgba(62, 116, 163, 0.18);
      backdrop-filter: blur(10px);
    }
    .floating-notice.hidden {
      display: none;
    }
    .floating-notice .notice-title {
      margin-bottom: 6px;
    }
    .floating-actions {
      display: flex;
      justify-content: flex-end;
      margin-top: 10px;
    }
    .notice-close {
      border: 0;
      background: transparent;
      color: var(--muted);
      cursor: pointer;
      font-size: 13px;
      padding: 0;
    }
    .floating-notice.notice-waiting {
      background: linear-gradient(180deg, rgba(255,253,245,0.98) 0%, rgba(255,245,216,0.98) 100%);
      border-color: #e7c66d;
    }
    .floating-notice.notice-running {
      background: linear-gradient(180deg, rgba(246,251,255,0.98) 0%, rgba(223,241,255,0.98) 100%);
      border-color: #86c9ff;
    }
    .floating-notice.notice-ready {
      background: linear-gradient(180deg, rgba(247,255,251,0.98) 0%, rgba(223,247,235,0.98) 100%);
      border-color: #88d2ab;
    }
    .floating-notice.notice-error {
      background: linear-gradient(180deg, rgba(255,248,248,0.98) 0%, rgba(255,229,229,0.98) 100%);
      border-color: #e8a7a7;
    }
    .status-chip {
      min-width: 180px;
      padding: 10px 14px;
      background: linear-gradient(180deg, #ffffff 0%, #edf7ff 100%);
    }
    .muted {
      color: var(--muted);
      font-size: 14px;
    }
    .log-panel {
      margin-top: 24px;
      border-radius: 18px;
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      max-height: 260px;
      overflow: auto;
      color: #182131;
      font-size: 13px;
      line-height: 1.45;
    }
    .video-panel {
      min-height: 360px;
      background: linear-gradient(180deg, #edf7ff 0%, #e3f0fc 100%);
      display: flex;
      align-items: center;
      justify-content: center;
    }
    video {
      width: 100%;
      max-width: 960px;
      aspect-ratio: 16 / 9;
      object-fit: contain;
      border-radius: 14px;
      background: #cfdff0;
      min-height: 320px;
      max-height: 540px;
    }
    .hidden-input {
      display: none;
    }
    @media (max-width: 1100px) {
      .app-shell {
        grid-template-columns: 1fr;
      }
      .sidebar {
        display: none;
      }
      .control-grid,
      .dual-grid,
      .compare-grid,
      .quad-grid {
        grid-template-columns: 1fr;
      }
      .field-line {
        grid-template-columns: 1fr;
        gap: 8px;
      }
      .url-row {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div id="floatingNotice" class="floating-notice hidden">
    <div id="floatingNoticeTitle" class="notice-title">Sẵn sàng</div>
    <div id="floatingNoticeText" class="notice-text"></div>
    <div class="floating-actions">
      <button id="floatingNoticeClose" class="notice-close" type="button">Ẩn thông báo</button>
    </div>
  </div>

  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand-gap"></div>
      <button class="nav-item active" type="button">Trans</button>
      <button class="nav-item" type="button">Ý tưởng B</button>
      <button class="nav-item" type="button">Ý tưởng C</button>
      <button class="nav-item" type="button">Ý tưởng D</button>
      <div class="nav-note">Bản local UI này tập trung cho workflow dịch, chỉnh transcript và tạo video dub.</div>
    </aside>

    <main class="main">
      <div class="hero">TRANS</div>

      <section class="surface">
        <form id="startForm">
          <div class="control-grid">
            <div class="control-left">
              <div class="file-row">
                <div class="file-label">Chọn video từ máy:</div>
                <label class="action-btn primary" for="videoFile">Chọn tệp</label>
                <span class="file-name" id="selectedFileName">Chưa chọn tệp</span>
                <input class="hidden-input" id="videoFile" type="file" name="video_file" accept=".mp4,.mov,.mkv,.avi,.webm" />
              </div>

              <div class="field-line">
                <label for="videoUrl">Lấy từ link ( Hỗ trợ YouTube, FaceBook, Tiktok, DouYin ) :</label>
                <div class="url-row">
                  <input class="text-input" type="text" name="video_url" id="videoUrl" placeholder="Nhập URL ....." />
                  <button class="action-btn soft" type="button" id="previewBtn">PreView</button>
                </div>
              </div>

              <div class="field-line compact">
                <label for="sourceLang">Ngôn ngữ đầu vào:</label>
                <select class="text-input select-like" name="source_lang" id="sourceLang">
                  <option value="zh">Trung Quốc</option>
                  <option value="en">Tiếng Anh</option>
                  <option value="ja">Tiếng Nhật</option>
                  <option value="vi">Tiếng Việt</option>
                </select>
              </div>

              <div class="field-line compact">
                <label>Ngôn ngữ đầu ra:</label>
                <div class="pill">Việt Nam</div>
              </div>

              <div class="field-line compact">
                <label for="voice">Giọng đọc:</label>
                <select class="text-input select-like" name="voice" id="voice">
                  <option value="male">Nam</option>
                  <option value="female">Nữ</option>
                </select>
              </div>

              <div class="field-line compact">
                <label for="bgMode">Nhạc nền:</label>
                <select class="text-input select-like" name="bg_mode" id="bgMode">
                  <option value="duck">Duck</option>
                  <option value="demucs">Demucs</option>
                  <option value="none">None</option>
                </select>
              </div>

              <div class="button-row">
                <button class="action-btn primary" type="submit" id="startBtn">Tách bản dịch gốc</button>
              </div>
            </div>

            <div class="preview-panel">
              <div id="previewEmpty" class="preview-empty">Hiển thị tạm thời ảnh video đó
để nhận biết đã chọn đúng link</div>
              <div id="previewContent" style="display:none;">
                <img id="previewThumb" alt="thumbnail" />
                <div><strong id="previewTitle">-</strong></div>
                <div class="muted">Thời lượng: <span id="previewDuration">-</span></div>
                <div class="muted">Kênh: <span id="previewUploader">-</span></div>
                <div class="button-row" style="margin-top:14px;">
                  <button class="action-btn primary" type="button" id="continueDownloadBtn">Download & Continue</button>
                  <button class="action-btn soft" type="button" id="cancelPreviewBtn">Cancel</button>
                </div>
              </div>
            </div>
          </div>

          <div class="section-title">Khu xử lý transcript</div>
          <div class="quad-grid">
            <div class="json-panel">
              <div class="panel-head">File JSON gốc:</div>
              <textarea class="json-box" id="transcriptOriginal" readonly placeholder="transcript_original.json sẽ hiện ở đây"></textarea>
            </div>

            <div class="json-panel">
              <div class="panel-head">JSON đầu ra:</div>
              <textarea class="json-box" id="transcriptVi" placeholder="Dán JSON đã có text_vi, text_tts vào đây"></textarea>
            </div>

            <div class="json-panel">
              <div class="panel-head">Bảng Transcript</div>
              <div id="translationHint" class="muted">Các câu gốc sẽ hiện ở đây sau bước ASR.</div>
              <div id="transcriptTableWrap" style="display:none;">
                <div class="table-box tall">
                  <table>
                    <thead>
                      <tr>
                        <th>id</th>
                        <th>duration</th>
                        <th>text</th>
                      </tr>
                    </thead>
                    <tbody id="transcriptTableBody"></tbody>
                  </table>
                </div>
              </div>
              <div class="button-row">
                <button class="action-btn soft" type="button" id="continueTranslationBtn">Chạy</button>
                <button class="action-btn warn" type="button" id="rerunAsrBtn">Chạy lại</button>
              </div>
            </div>

            <div class="json-panel">
              <div class="panel-head">Các câu tiếng Việt:</div>
              <div class="muted">Ưu tiên hiển thị <code>text_tts</code>, nếu không có sẽ dùng <code>text_vi</code>.</div>
              <div class="table-box tall" style="margin-top:10px;">
                <table>
                  <thead>
                    <tr>
                      <th>id</th>
                      <th>duration</th>
                      <th>text_vi</th>
                    </tr>
                  </thead>
                  <tbody id="translatedTableBody"></tbody>
                </table>
              </div>
            </div>
          </div>

          <div class="button-row" style="margin-top: 28px;">
            <button class="action-btn soft" type="button" id="autoTranslateBtn">Chuyển đổi</button>
            <button class="action-btn primary" type="button" id="saveTranslationBtn">Lưu bản dịch</button>
            <button class="action-btn primary" type="button" id="resumeBtn">Tạo Video</button>
          </div>

          <div class="section-title">Trạng thái:</div>
          <div class="status-strip">
            <div class="status-chip"><strong>Stage:</strong> <span id="stage">Idle</span></div>
            <div class="status-chip"><strong>Status:</strong> <span id="status">idle</span></div>
            <div class="status-chip"><strong>Work dir:</strong> <span id="workdir">-</span></div>
          </div>

          <div class="button-row">
            <button class="action-btn soft" type="button" id="openOutputBtn">Mở thư mục output</button>
          </div>

          <div class="log-panel">
            <div class="panel-head">Log realtime</div>
            <pre id="logs"></pre>
          </div>

          <div class="section-title">Pre Video:</div>
          <div class="video-panel">
            <div id="videoEmpty" class="video-empty">Pre Video: nếu có
thể hãy để video có thể xem được trước khi tải xuống</div>
            <video id="videoPlayer" controls style="display:none;"></video>
          </div>

          <div class="button-row" style="margin-top: 20px;">
            <a id="videoLink" href="#" target="_blank" style="display:none; text-decoration:none;">
              <span class="action-btn primary">Tải video xuống</span>
            </a>
          </div>
        </form>
      </section>
    </main>
  </div>

  <script>
    const startForm = document.getElementById("startForm");
    const videoFileInput = document.getElementById("videoFile");
    const startBtn = document.getElementById("startBtn");
    const previewBtn = document.getElementById("previewBtn");
    const continueDownloadBtn = document.getElementById("continueDownloadBtn");
    const cancelPreviewBtn = document.getElementById("cancelPreviewBtn");
    const openOutputBtn = document.getElementById("openOutputBtn");
    const autoTranslateBtn = document.getElementById("autoTranslateBtn");
    const saveTranslationBtn = document.getElementById("saveTranslationBtn");
    const resumeBtn = document.getElementById("resumeBtn");
    const continueTranslationBtn = document.getElementById("continueTranslationBtn");
    const rerunAsrBtn = document.getElementById("rerunAsrBtn");
    const previewEmpty = document.getElementById("previewEmpty");
    const previewContent = document.getElementById("previewContent");
    const videoPlayer = document.getElementById("videoPlayer");
    const videoEmpty = document.getElementById("videoEmpty");
    const floatingNotice = document.getElementById("floatingNotice");
    const floatingNoticeTitle = document.getElementById("floatingNoticeTitle");
    const floatingNoticeText = document.getElementById("floatingNoticeText");
    const floatingNoticeClose = document.getElementById("floatingNoticeClose");
    let floatingNoticeDismissed = false;
    let floatingNoticeTimer = null;
    let latestStatus = null;
    let currentVideoUrl = null;

    function renderTranscriptRows(rows) {
      const tbody = document.getElementById("transcriptTableBody");
      tbody.innerHTML = "";
      for (const row of rows || []) {
        const tr = document.createElement("tr");
        tr.innerHTML = "<td>" + row.id + "</td><td>" + row.duration + "s</td><td>" + row.text + "</td>";
        tbody.appendChild(tr);
      }
    }

    function renderTranslatedRows(rows) {
      const tbody = document.getElementById("translatedTableBody");
      tbody.innerHTML = "";
      for (const row of rows || []) {
        const tr = document.createElement("tr");
        tr.innerHTML = "<td>" + row.id + "</td><td>" + row.duration + "s</td><td>" + row.text + "</td>";
        tbody.appendChild(tr);
      }
    }

    function setPreview(preview) {
      if (!preview) {
        previewEmpty.style.display = "flex";
        previewContent.style.display = "none";
        return;
      }
      previewEmpty.style.display = "none";
      previewContent.style.display = "block";
      document.getElementById("previewTitle").textContent = preview.title || "-";
      document.getElementById("previewDuration").textContent = preview.duration_human || "-";
      document.getElementById("previewUploader").textContent = preview.uploader || "-";
      document.getElementById("previewThumb").src = preview.thumbnail || "";
    }

    function updateTranslatedPreview() {
      const raw = document.getElementById("transcriptVi").value || "";
      if (!raw.trim()) {
        renderTranslatedRows([]);
        return;
      }

      try {
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) {
          renderTranslatedRows([]);
          return;
        }

        const rows = parsed.map((segment) => {
          const start = Number(segment.start || 0);
          const end = Number(segment.end || 0);
          const duration = Number(segment.duration || Math.max(0, end - start) || 0);
          return {
            id: segment.id ?? "",
            duration: Number.isFinite(duration) ? duration.toFixed(1) : "0.0",
            text: String(segment.text_tts || segment.text_vi || "").trim(),
          };
        }).filter((row) => row.text);

        renderTranslatedRows(rows);
      } catch (error) {
        renderTranslatedRows([]);
      }
    }

    function getNoticeState(data) {
      if (data.error || data.status === "failed") {
        return {
          kind: "error",
          title: "Có lỗi xảy ra",
          text: data.error || "Pipeline đã dừng do lỗi. Hãy xem log realtime ở dưới để biết bước nào bị lỗi."
        };
      }

      if (data.status === "preview_ready") {
        return {
          kind: "ready",
          title: "Đã lấy preview xong",
          text: "Link đã được nhận diện. Hãy kiểm tra thumbnail, tiêu đề rồi bấm Download & Continue để bắt đầu tải và chạy pipeline."
        };
      }

      if (data.status === "waiting_translation") {
        return {
          kind: "waiting",
          title: "Đang chờ bạn dán bản dịch",
          text: "ASR đã xong. Bạn có thể bấm Chuyển đổi để gọi Gemini tự dịch, hoặc dán transcript_vi.json thủ công rồi lưu lại."
        };
      }

      if (data.running) {
        const stage = data.stage || "";
        const stageText = {
          "Starting": "Pipeline đang khởi động, vui lòng đợi vài giây.",
          "Download / load file": "Đang tải video hoặc nạp file local. Với link online bước này có thể mất thêm thời gian.",
          "Extract audio": "Đang tách audio khỏi video. Vui lòng chờ bước này hoàn tất.",
          "ASR": "Đang nhận diện giọng nói (ASR). Video dài sẽ cần chờ lâu hơn.",
          "Waiting for translation": "Đã tới bước dịch. Hệ thống đang chuẩn bị transcript để bạn xử lý tiếp.",
          "TTS": "Đang tạo giọng đọc tiếng Việt. Đây thường là bước mất thời gian nhất.",
          "Mix audio": "Đang ghép các đoạn giọng đọc vào timeline gốc.",
          "Export video": "Đang xuất video cuối cùng. Đợi thêm một chút để nhận file mp4."
        };
        return {
          kind: "running",
          title: "Đang xử lý",
          text: stageText[stage] || "Pipeline đang chạy. Hãy theo dõi stage và log realtime để biết tiến trình hiện tại."
        };
      }

      if (data.status === "completed") {
        return {
          kind: "ready",
          title: "Đã hoàn tất",
          text: "Video đã được tạo xong. Bạn có thể xem trước ở khu Pre Video hoặc bấm Tải video xuống."
        };
      }

      return {
        kind: "ready",
        title: "Sẵn sàng",
        text: "Chọn file hoặc dán URL rồi bắt đầu. Khi pipeline đang chạy, khu vực này sẽ báo rõ bạn đang phải chờ bước nào."
      };
    }

    function renderNotice(data) {
      const notice = getNoticeState(data);
      if (!floatingNoticeDismissed || notice.kind === "error" || notice.kind === "running" || notice.kind === "waiting") {
        floatingNotice.className = "floating-notice";
        if (notice.kind === "waiting") {
          floatingNotice.classList.add("notice-waiting");
        } else if (notice.kind === "running") {
          floatingNotice.classList.add("notice-running");
        } else if (notice.kind === "error") {
          floatingNotice.classList.add("notice-error");
        } else {
          floatingNotice.classList.add("notice-ready");
        }
        floatingNoticeTitle.textContent = notice.title;
        floatingNoticeText.textContent = notice.text;
        floatingNotice.classList.remove("hidden");

        if (floatingNoticeTimer) {
          clearTimeout(floatingNoticeTimer);
          floatingNoticeTimer = null;
        }

        if (notice.kind === "ready") {
          floatingNoticeTimer = setTimeout(() => {
            floatingNotice.classList.add("hidden");
          }, 4500);
        }
      }
    }

    async function refreshStatus() {
      const res = await fetch("/api/status");
      const data = await res.json();
      latestStatus = data;

      document.getElementById("stage").textContent = data.stage || "-";
      document.getElementById("status").textContent = data.status || "-";
      document.getElementById("workdir").textContent = data.work_dir || "-";
      document.getElementById("logs").textContent = (data.logs || []).join("\\n");
      renderNotice(data);

      const link = document.getElementById("videoLink");
      if (data.output_video_url) {
        link.href = data.output_video_url;
        link.style.display = "block";
        if (currentVideoUrl !== data.output_video_url) {
          currentVideoUrl = data.output_video_url;
          videoPlayer.src = data.output_video_url;
          videoPlayer.load();
        }
        videoPlayer.style.display = "block";
        videoEmpty.style.display = "none";
      } else {
        link.style.display = "none";
        if (currentVideoUrl !== null) {
          currentVideoUrl = null;
          videoPlayer.pause();
          videoPlayer.removeAttribute("src");
          videoPlayer.load();
        }
        videoPlayer.style.display = "none";
        videoEmpty.style.display = "flex";
      }

      setPreview(data.preview);

      const hasTranscript = (data.transcript_original_rows || []).length > 0;
      document.getElementById("translationHint").style.display = hasTranscript ? "none" : "block";
      document.getElementById("transcriptTableWrap").style.display = hasTranscript ? "block" : "none";
      renderTranscriptRows(data.transcript_original_rows || []);

      if (hasTranscript) {
        document.getElementById("transcriptOriginal").value = data.transcript_original || "";
      }

      updateTranslatedPreview();

      startBtn.disabled = data.running;
      previewBtn.disabled = data.running;
      continueDownloadBtn.disabled = data.running || !data.preview;
      autoTranslateBtn.disabled = data.running || !data.work_dir || !data.transcript_original;
      resumeBtn.disabled = data.running || !data.work_dir;
      saveTranslationBtn.disabled = data.running || !data.work_dir;
      openOutputBtn.disabled = !data.work_dir;
      rerunAsrBtn.disabled = data.running || !data.work_dir;
    }

    videoFileInput.addEventListener("change", () => {
      const file = videoFileInput.files && videoFileInput.files[0];
      document.getElementById("selectedFileName").textContent = file ? file.name : "Chưa chọn tệp";
    });

    document.getElementById("transcriptVi").addEventListener("input", () => {
      updateTranslatedPreview();
    });

    floatingNoticeClose.addEventListener("click", () => {
      floatingNoticeDismissed = true;
      floatingNotice.classList.add("hidden");
    });

    startForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      floatingNoticeDismissed = false;
      const formData = new FormData(startForm);
      const videoFile = formData.get("video_file");
      const videoUrl = (formData.get("video_url") || "").toString().trim();
      if (!videoFile || !videoFile.name) {
        alert("Hãy chọn file local. Nếu dùng URL thì bấm PreView trước.");
        return;
      }
      if (videoUrl) {
        alert("Khi dùng URL, hãy bấm PreView thay vì chạy file local.");
        return;
      }

      const res = await fetch("/api/start", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to start pipeline");
        return;
      }
      renderNotice({ running: true, stage: "Starting", status: "starting" });
      document.getElementById("transcriptVi").value = "";
      updateTranslatedPreview();
      await refreshStatus();
    });

    previewBtn.addEventListener("click", async () => {
      floatingNoticeDismissed = false;
      const payload = {
        video_url: document.getElementById("videoUrl").value.trim(),
        source_lang: document.getElementById("sourceLang").value,
        voice: document.getElementById("voice").value,
        bg_mode: document.getElementById("bgMode").value
      };
      const res = await fetch("/api/preview-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to preview URL");
        return;
      }
      renderNotice({ status: "preview_ready" });
      setPreview(data.preview);
      await refreshStatus();
    });

    continueDownloadBtn.addEventListener("click", async () => {
      floatingNoticeDismissed = false;
      const res = await fetch("/api/download-continue", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({})
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to start pipeline from preview");
        return;
      }
      renderNotice({ running: true, stage: "Download / load file", status: "running" });
      document.getElementById("transcriptVi").value = "";
      updateTranslatedPreview();
      await refreshStatus();
    });

    cancelPreviewBtn.addEventListener("click", async () => {
      await fetch("/api/cancel-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({})
      });
      await refreshStatus();
    });

    continueTranslationBtn.addEventListener("click", () => {
      document.getElementById("transcriptVi").focus();
    });

    autoTranslateBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
      floatingNoticeDismissed = false;
      renderNotice({ running: true, stage: "Waiting for translation", status: "running" });
      const res = await fetch("/api/auto-translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ work_dir: latestStatus.work_dir })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to auto translate transcript");
        return;
      }
      document.getElementById("transcriptVi").value = data.transcript_json || "";
      updateTranslatedPreview();
      renderNotice({ kind: "ready", status: "waiting_translation" });
      await refreshStatus();
    });

    saveTranslationBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
      floatingNoticeDismissed = false;
      const res = await fetch("/api/save-translation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          work_dir: latestStatus.work_dir,
          transcript_json: document.getElementById("transcriptVi").value
        })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to save transcript_vi.json");
        return;
      }
      alert("Saved transcript_vi.json");
      renderNotice({ status: "waiting_translation" });
      updateTranslatedPreview();
      await refreshStatus();
    });

    resumeBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
      floatingNoticeDismissed = false;
      const res = await fetch("/api/resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ work_dir: latestStatus.work_dir })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to resume pipeline");
        return;
      }
      renderNotice({ running: true, stage: "TTS", status: "running" });
      await refreshStatus();
    });

    rerunAsrBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
      floatingNoticeDismissed = false;
      const confirmed = window.confirm("Re-run ASR sẽ xóa transcript_original.json, transcript_original.srt và transcript_vi.json hiện tại. Tiếp tục?");
      if (!confirmed) return;

      const res = await fetch("/api/rerun-asr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ work_dir: latestStatus.work_dir })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to re-run ASR");
        return;
      }
      renderNotice({ running: true, stage: "ASR", status: "running" });
      document.getElementById("transcriptVi").value = "";
      updateTranslatedPreview();
      await refreshStatus();
    });

    openOutputBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
      await fetch("/api/open-output", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ work_dir: latestStatus.work_dir })
      });
    });

    refreshStatus();
    setInterval(refreshStatus, 1000);
  </script>
</body>
</html>
"""


@app.post("/api/start")
async def start_pipeline(
    video_file: UploadFile | None = File(default=None),
    video_url: str = Form(default=""),
    source_lang: str = Form(default="zh"),
    voice: str = Form(default="male"),
    bg_mode: str = Form(default="duck"),
):
    file_path = None
    if video_file and video_file.filename:
        file_path = _save_upload(video_file)
    elif video_url.strip():
        raise HTTPException(status_code=400, detail="For URL input, use Preview URL first")
    else:
        raise HTTPException(status_code=400, detail="Choose a local file or enter a video URL")

    command = _build_command(
        "--file", str(file_path),
        "--source-lang", source_lang,
        "--voice", voice,
        "--bg-mode", bg_mode,
    )
    _start_pipeline(
        command,
        source_lang=source_lang,
        voice=voice,
        bg_mode=bg_mode,
        video_path=str(file_path),
        extra_env={"DISABLE_AUTO_TRANSLATE": "1"},
    )
    return {"ok": True}


@app.post("/api/preview-url")
def preview_url(payload: dict):
    video_url = (payload.get("video_url") or "").strip()
    if not video_url:
        raise HTTPException(status_code=400, detail="video_url is required")

    try:
        info = preview_video(video_url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Preview failed: {exc}") from exc

    preview = {
        "title": info.get("title", ""),
        "duration": info.get("duration", 0),
        "duration_human": _format_duration(info.get("duration", 0)),
        "uploader": info.get("uploader", ""),
        "thumbnail": info.get("thumbnail", ""),
        "webpage_url": info.get("webpage_url", video_url),
    }

    with job_lock:
        if job.running:
            raise HTTPException(status_code=409, detail="A pipeline is already running")
        job.preview = preview
        job.pending_url = video_url
        job.source_lang = payload.get("source_lang") or "zh"
        job.voice = payload.get("voice") or "male"
        job.bg_mode = payload.get("bg_mode") or "duck"
        job.status = "preview_ready"
        job.stage = "Preview ready"
        job.error = None

    return {"ok": True, "preview": preview}


@app.post("/api/download-continue")
def download_continue(_: dict):
    with job_lock:
        if job.running:
            raise HTTPException(status_code=409, detail="A pipeline is already running")
        if not job.pending_url:
            raise HTTPException(status_code=400, detail="No previewed URL available")
        pending_url = job.pending_url
        source_lang = job.source_lang or "zh"
        voice = job.voice or "male"
        bg_mode = job.bg_mode or "duck"

    command = _build_command(
        "--url", pending_url,
        "--source-lang", source_lang,
        "--voice", voice,
        "--bg-mode", bg_mode,
    )
    _start_pipeline(
        command,
        source_lang=source_lang,
        voice=voice,
        bg_mode=bg_mode,
        video_path=None,
        extra_env={"DISABLE_AUTO_TRANSLATE": "1"},
    )
    return {"ok": True}


@app.post("/api/cancel-preview")
def cancel_preview(_: dict):
    with job_lock:
        if job.running:
            raise HTTPException(status_code=409, detail="A pipeline is already running")
        job.preview = None
        job.pending_url = None
        if job.status == "preview_ready":
            job.status = "idle"
            job.stage = "Idle"
    return {"ok": True}


@app.get("/api/status")
def status():
    return JSONResponse(_status_payload())


@app.post("/api/auto-translate")
def auto_translate(payload: dict):
    work_dir = payload.get("work_dir")
    if not work_dir:
        raise HTTPException(status_code=400, detail="work_dir is required")
    if not config.GOOGLE_API_KEY:
        raise HTTPException(status_code=400, detail="GOOGLE_API_KEY is not configured")

    work_dir_path = _workspace_path(work_dir)
    transcript_original_path = work_dir_path / "transcript_original.json"
    if not transcript_original_path.exists():
        raise HTTPException(status_code=400, detail="transcript_original.json not found")

    transcript_vi_path = work_dir_path / "transcript_vi.json"
    ok = auto_translate_work_dir(work_dir_path)
    if not ok:
        raise HTTPException(
            status_code=500,
            detail=(
                "Gemini translation failed after retry/backoff. "
                "Please check quota/billing or fall back to manual translation."
            ),
        )
    if not transcript_vi_path.exists():
        raise HTTPException(status_code=500, detail="Gemini translation did not create transcript_vi.json")

    transcript_json = transcript_vi_path.read_text(encoding="utf-8")
    return {"ok": True, "path": str(transcript_vi_path), "transcript_json": transcript_json}


@app.post("/api/save-translation")
def save_translation(payload: dict):
    work_dir = payload.get("work_dir")
    transcript_json = payload.get("transcript_json", "")
    if not work_dir:
        raise HTTPException(status_code=400, detail="work_dir is required")

    work_dir_path = _workspace_path(work_dir)
    target = work_dir_path / "transcript_vi.json"
    try:
        parsed = json.loads(transcript_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="transcript_vi.json must be a JSON array")

    target.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "path": str(target)}


@app.post("/api/resume")
def resume_pipeline(payload: dict):
    work_dir = payload.get("work_dir")
    if not work_dir:
        raise HTTPException(status_code=400, detail="work_dir is required")

    work_dir_path = _workspace_path(work_dir)
    with job_lock:
        if job.running:
            raise HTTPException(status_code=409, detail="A pipeline is already running")
        voice = job.voice or "male"
        bg_mode = job.bg_mode or "duck"
        source_video = Path(job.video_path).resolve() if job.video_path else _find_source_video(work_dir_path)

    if not source_video or not source_video.exists():
        source_video = _find_source_video(work_dir_path)
    if not source_video:
        raise HTTPException(status_code=400, detail="Could not locate source video for resume")

    command = _build_command(
        "--resume", str(work_dir_path),
        "--file", str(source_video),
        "--voice", voice,
        "--bg-mode", bg_mode,
    )
    _start_pipeline(
        command,
        source_lang="resume",
        voice=voice,
        bg_mode=bg_mode,
        video_path=str(source_video),
        extra_env={"DISABLE_AUTO_TRANSLATE": "1"},
    )
    with job_lock:
        job.work_dir = str(work_dir_path)
    return {"ok": True}


@app.post("/api/rerun-asr")
def rerun_asr(payload: dict):
    work_dir = payload.get("work_dir")
    if not work_dir:
        raise HTTPException(status_code=400, detail="work_dir is required")

    work_dir_path = _workspace_path(work_dir)
    with job_lock:
        if job.running:
            raise HTTPException(status_code=409, detail="A pipeline is already running")
        voice = job.voice or "male"
        bg_mode = job.bg_mode or "duck"
        source_lang = job.source_lang or "zh"
        source_video = Path(job.video_path).resolve() if job.video_path else _find_source_video(work_dir_path)

    if not source_video or not source_video.exists():
        source_video = _find_source_video(work_dir_path)
    if not source_video:
        raise HTTPException(status_code=400, detail="Could not locate source video for ASR rerun")

    for name in ("transcript_original.json", "transcript_original.srt", "transcript_vi.json", "TRANSLATE_PENDING.txt"):
        target = work_dir_path / name
        if target.exists():
            target.unlink()

    command = _build_command(
        "--resume", str(work_dir_path),
        "--file", str(source_video),
        "--source-lang", source_lang,
        "--voice", voice,
        "--bg-mode", bg_mode,
    )
    _start_pipeline(
        command,
        source_lang=source_lang,
        voice=voice,
        bg_mode=bg_mode,
        video_path=str(source_video),
        extra_env={"DISABLE_AUTO_TRANSLATE": "1"},
    )
    with job_lock:
        job.work_dir = str(work_dir_path)
    return {"ok": True}


@app.post("/api/open-output")
def open_output(payload: dict):
    work_dir = payload.get("work_dir")
    if not work_dir:
        raise HTTPException(status_code=400, detail="work_dir is required")
    work_dir_path = _workspace_path(work_dir)
    if os.name == "nt":
        os.startfile(str(work_dir_path))
    else:
        subprocess.Popen(["xdg-open", str(work_dir_path)])
    return {"ok": True}


@app.get("/api/file")
def get_file(path: str):
    file_path = _workspace_path(path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(file_path), filename=file_path.name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

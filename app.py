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
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() != ".mp4":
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


def _run_pipeline(command: list[str]) -> None:
    process = subprocess.Popen(
        command,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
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


def _start_pipeline(command: list[str], *, source_lang: str, voice: str, bg_mode: str, video_path: Optional[str]) -> None:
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

    thread = threading.Thread(target=_run_pipeline, args=(command,), daemon=True)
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
    body { font-family: Segoe UI, sans-serif; margin: 24px; background: #f6f7fb; color: #1c2333; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .card { background: white; border-radius: 14px; padding: 16px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); }
    label { display: block; margin: 8px 0 4px; font-weight: 600; }
    input, select, textarea, button { width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid #cfd6e4; box-sizing: border-box; }
    button { background: #173b70; color: white; border: 0; cursor: pointer; font-weight: 600; }
    button.secondary { background: #5f6f8f; }
    button.danger { background: #a23b3b; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    pre { background: #0c1220; color: #d8e1ff; padding: 12px; border-radius: 12px; height: 420px; overflow: auto; white-space: pre-wrap; }
    textarea { min-height: 280px; }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }
    .muted { color: #58657f; }
    .actions { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
    .actions button, .actions a { width: auto; flex: 1; }
    .preview { display: grid; grid-template-columns: 160px 1fr; gap: 16px; align-items: start; }
    .preview img { width: 160px; border-radius: 12px; object-fit: cover; background: #e7ebf3; }
    .full { margin-top: 16px; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; }
    th, td { border-bottom: 1px solid #e2e7f0; padding: 10px 8px; text-align: left; vertical-align: top; }
    th { background: #f1f4fa; }
    .table-wrap { max-height: 360px; overflow: auto; border: 1px solid #d8dfeb; border-radius: 12px; }
  </style>
</head>
<body>
  <h1>Auto Translate Video</h1>
  <p class="muted">Preview URL trước khi tải, theo dõi pipeline realtime, rồi dán bản dịch để resume.</p>

  <div class="grid">
    <div class="card">
      <h2>Start Pipeline</h2>
      <form id="startForm">
        <label>Video file local</label>
        <input type="file" name="video_file" accept=".mp4,.mov,.mkv,.avi,.webm" />

        <label>Hoặc URL video</label>
        <input type="text" name="video_url" id="videoUrl" placeholder="https://youtube.com/shorts/..." />

        <div class="row">
          <div>
            <label>source_lang</label>
            <select name="source_lang" id="sourceLang">
              <option value="zh">zh</option>
              <option value="en">en</option>
              <option value="ja">ja</option>
              <option value="vi">vi</option>
            </select>
          </div>
          <div>
            <label>voice</label>
            <select name="voice" id="voice">
              <option value="male">male</option>
              <option value="female">female</option>
            </select>
          </div>
          <div>
            <label>bg_mode</label>
            <select name="bg_mode" id="bgMode">
              <option value="duck">duck</option>
              <option value="demucs">demucs</option>
              <option value="none">none</option>
            </select>
          </div>
        </div>

        <div class="actions">
          <button type="submit" id="startBtn">Start With Local File</button>
          <button type="button" class="secondary" id="previewBtn">Preview URL</button>
        </div>
      </form>
    </div>

    <div class="card">
      <h2>Status</h2>
      <div><strong>Stage:</strong> <span id="stage">Idle</span></div>
      <div><strong>Status:</strong> <span id="status">idle</span></div>
      <div><strong>Work dir:</strong> <span id="workdir">-</span></div>
      <div class="actions">
        <button class="secondary" id="openOutputBtn" type="button">Open Output Folder</button>
        <a id="videoLink" href="#" target="_blank" style="display:none;"><button type="button">Open dubbed_video.mp4</button></a>
      </div>
    </div>
  </div>

  <div class="card full" id="previewCard" style="display:none;">
    <h2>Video Preview</h2>
    <div class="preview">
      <img id="previewThumb" alt="thumbnail" />
      <div>
        <div><strong>Title:</strong> <span id="previewTitle">-</span></div>
        <div><strong>Duration:</strong> <span id="previewDuration">-</span></div>
        <div><strong>Uploader:</strong> <span id="previewUploader">-</span></div>
      </div>
    </div>
    <div class="actions">
      <button type="button" id="continueDownloadBtn">Download & Continue</button>
      <button type="button" class="secondary" id="cancelPreviewBtn">Cancel</button>
    </div>
  </div>

  <div class="grid" style="margin-top: 16px;">
    <div class="card">
      <h2>Realtime Logs</h2>
      <pre id="logs"></pre>
    </div>

    <div class="card">
      <h2>Translation Step</h2>
      <div id="translationHint" class="muted">Bảng transcript sẽ hiện sau ASR. Khi đã có bản dịch, lưu `transcript_vi.json` rồi bấm Resume.</div>

      <div id="transcriptTableWrap" style="display:none;">
        <div class="table-wrap">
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
        <div class="actions">
          <button type="button" id="continueTranslationBtn">Continue Translation</button>
          <button type="button" class="danger" id="rerunAsrBtn">Re-run ASR</button>
        </div>
      </div>

      <div id="translationEditor" style="display:none;">
        <label>transcript_original.json</label>
        <textarea id="transcriptOriginal" readonly></textarea>
        <label>Paste transcript_vi.json</label>
        <textarea id="transcriptVi"></textarea>
        <div class="actions">
          <button type="button" id="saveTranslationBtn">Save transcript_vi.json</button>
          <button type="button" id="resumeBtn">Resume</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    const startForm = document.getElementById("startForm");
    const startBtn = document.getElementById("startBtn");
    const previewBtn = document.getElementById("previewBtn");
    const continueDownloadBtn = document.getElementById("continueDownloadBtn");
    const cancelPreviewBtn = document.getElementById("cancelPreviewBtn");
    const openOutputBtn = document.getElementById("openOutputBtn");
    const saveTranslationBtn = document.getElementById("saveTranslationBtn");
    const resumeBtn = document.getElementById("resumeBtn");
    const continueTranslationBtn = document.getElementById("continueTranslationBtn");
    const rerunAsrBtn = document.getElementById("rerunAsrBtn");
    let latestStatus = null;

    function renderTranscriptRows(rows) {
      const tbody = document.getElementById("transcriptTableBody");
      tbody.innerHTML = "";
      for (const row of rows || []) {
        const tr = document.createElement("tr");
        tr.innerHTML = "<td>" + row.id + "</td><td>" + row.duration + "s</td><td>" + row.text + "</td>";
        tbody.appendChild(tr);
      }
    }

    function setPreview(preview) {
      const card = document.getElementById("previewCard");
      if (!preview) {
        card.style.display = "none";
        return;
      }
      card.style.display = "block";
      document.getElementById("previewTitle").textContent = preview.title || "-";
      document.getElementById("previewDuration").textContent = preview.duration_human || "-";
      document.getElementById("previewUploader").textContent = preview.uploader || "-";
      document.getElementById("previewThumb").src = preview.thumbnail || "";
    }

    async function refreshStatus() {
      const res = await fetch("/api/status");
      const data = await res.json();
      latestStatus = data;

      document.getElementById("stage").textContent = data.stage || "-";
      document.getElementById("status").textContent = data.status || "-";
      document.getElementById("workdir").textContent = data.work_dir || "-";
      document.getElementById("logs").textContent = (data.logs || []).join("\\n");

      const link = document.getElementById("videoLink");
      if (data.output_video_url) {
        link.href = data.output_video_url;
        link.style.display = "block";
      } else {
        link.style.display = "none";
      }

      setPreview(data.preview);

      const hasTranscript = (data.transcript_original_rows || []).length > 0;
      const isWaitingTranslation = data.status === "waiting_translation";
      document.getElementById("translationHint").style.display = hasTranscript ? "none" : "block";
      document.getElementById("transcriptTableWrap").style.display = hasTranscript ? "block" : "none";
      renderTranscriptRows(data.transcript_original_rows || []);

      if (hasTranscript) {
        document.getElementById("transcriptOriginal").value = data.transcript_original || "";
      }

      if (isWaitingTranslation) {
        document.getElementById("translationEditor").style.display = "block";
      }

      startBtn.disabled = data.running;
      previewBtn.disabled = data.running;
      continueDownloadBtn.disabled = data.running || !data.preview;
      resumeBtn.disabled = data.running || !data.work_dir;
      saveTranslationBtn.disabled = data.running || !data.work_dir;
      openOutputBtn.disabled = !data.work_dir;
      rerunAsrBtn.disabled = data.running || !data.work_dir;
    }

    startForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const formData = new FormData(startForm);
      const videoFile = formData.get("video_file");
      const videoUrl = (formData.get("video_url") || "").toString().trim();
      if (!videoFile || !videoFile.name) {
        alert("Hãy chọn file local. Nếu dùng URL thì bấm Preview URL trước.");
        return;
      }
      if (videoUrl) {
        alert("Khi dùng URL, hãy bấm Preview URL thay vì Start With Local File.");
        return;
      }

      const res = await fetch("/api/start", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Failed to start pipeline");
        return;
      }
      document.getElementById("transcriptVi").value = "";
      document.getElementById("translationEditor").style.display = "none";
      await refreshStatus();
    });

    previewBtn.addEventListener("click", async () => {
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
      setPreview(data.preview);
      await refreshStatus();
    });

    continueDownloadBtn.addEventListener("click", async () => {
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
      document.getElementById("transcriptVi").value = "";
      document.getElementById("translationEditor").style.display = "none";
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
      document.getElementById("translationEditor").style.display = "block";
    });

    saveTranslationBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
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
      await refreshStatus();
    });

    resumeBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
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
      await refreshStatus();
    });

    rerunAsrBtn.addEventListener("click", async () => {
      if (!latestStatus?.work_dir) return;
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
      document.getElementById("translationEditor").style.display = "none";
      document.getElementById("transcriptVi").value = "";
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

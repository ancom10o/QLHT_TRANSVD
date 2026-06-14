import os
import logging
from pathlib import Path

import config


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(name)s - %(levelname)s - %(message)s")
        )
        logger.addHandler(handler)
    return logger


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def get_ffmpeg_command() -> str:
    """Resolve an ffmpeg executable path."""
    if config.FFMPEG_PATH:
        if os.path.exists(config.FFMPEG_PATH):
            return config.FFMPEG_PATH
        raise FileNotFoundError(f"FFMPEG_PATH does not exist: {config.FFMPEG_PATH}")

    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not path_dir:
            continue
        for name in ("ffmpeg.exe", "ffmpeg"):
            candidate = Path(path_dir) / name
            if candidate.exists():
                return str(candidate)

    local_appdata = os.environ.get("LOCALAPPDATA", "")
    if local_appdata:
        playwright_dir = Path(local_appdata) / "ms-playwright"
        if playwright_dir.exists():
            candidates = sorted(playwright_dir.glob("ffmpeg-*/ffmpeg-win64.exe"), reverse=True)
            if candidates:
                return str(candidates[0])

    return "ffmpeg"

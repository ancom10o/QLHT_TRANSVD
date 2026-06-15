import os
import sys
from dotenv import load_dotenv

load_dotenv()

def _require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        print(f"ERROR: Required environment variable '{key}' is not set.", file=sys.stderr)
        print(f"Please copy .env.example to .env and fill in your API keys.", file=sys.stderr)
        sys.exit(1)
    return value

ASR_PROVIDER = os.getenv("ASR_PROVIDER", "azure").strip().lower()

# Required only when using Azure ASR
if ASR_PROVIDER == "azure":
    AZURE_SPEECH_KEY = _require_env("AZURE_SPEECH_KEY")
    AZURE_SPEECH_REGION = _require_env("AZURE_SPEECH_REGION")
else:
    AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
    AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
FFMPEG_PATH = os.getenv("FFMPEG_PATH", "").strip()

# Optional with defaults
TTS_VOICE = os.getenv("TTS_VOICE", "ja-JP-KeitaNeural")
TTS_MAX_SPEED_RATIO = float(os.getenv("TTS_MAX_SPEED_RATIO", "1.3"))
DEFAULT_SOURCE_LANG = os.getenv("DEFAULT_SOURCE_LANG", "en-US")
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
# Vietnamese TTS (LucyLab API)
VIETNAMESE_API_KEY = os.getenv("VIETNAMESE_API_KEY", "")
VIETNAMESE_VOICEID = os.getenv("VIETNAMESE_VOICEID", "").strip()
VIETNAMESE_VOICEID_MALE = os.getenv("VIETNAMESE_VOICEID_MALE", "")
VIETNAMESE_VOICEID_FEMALE = os.getenv("VIETNAMESE_VOICEID_FEMALE", "")
LUCYLAB_API_URL = os.getenv("LUCYLAB_API_URL", "https://api.lucylab.io/json-rpc")
VIETNAMESE_TTS_MAX_SPEED = float(os.getenv("VIETNAMESE_TTS_MAX_SPEED", "1.15"))
VIETNAMESE_TIMELINE_MAX_OVERFLOW = float(os.getenv("VIETNAMESE_TIMELINE_MAX_OVERFLOW", "0.5"))
VIETNAMESE_NATURAL_WPS = float(os.getenv("VIETNAMESE_NATURAL_WPS", "2.7"))
# Slow down factor for Vietnamese audio (1.0 = no change)
AUDIO_SLOW_FACTOR = float(os.getenv("AUDIO_SLOW_FACTOR", "1.0"))
VIETNAMESE_OUTPUT_DIR = os.getenv("VIETNAMESE_OUTPUT_DIR", "")
VOICE_TYPE = os.getenv("VOICE_TYPE", os.getenv("Voice_type", "")).strip().lower()

VIETNAMESE_VIDEO_URL = os.getenv("VIETNAMESE_VIDEO_URL", os.getenv("Vietnamese_video_url", ""))

VIDEO_URL = os.getenv("VIDEO_URL", "")

# Google Gemini API (thumbnails + content generation)
GOOGLE_API_KEY = os.getenv("google_api_key", os.getenv("GOOGLE_API_KEY", ""))
IMAGE_MODEL_ID = os.getenv("image_model_id", "gemini-1.5-flash")
CONTENT_MODEL_ID = os.getenv("content_model_id", "gemini-1.5-flash")
TRANSLATION_MODEL_ID = os.getenv("translation_model_id", os.getenv("TRANSLATION_MODEL_ID", CONTENT_MODEL_ID))

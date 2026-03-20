"""
Project configuration (OpenAI + lip-sync paths).
"""
import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Prompt used in app.py realtime/http fallback generation
SYSTEM_PROMPT = (
    "You are a friendly, helpful AI assistant. Keep responses concise and conversational "
    "(2-3 sentences max). You are shown as a talking avatar, so be natural and engaging."
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
TEMP_AUDIO_DIR = os.path.join(BASE_DIR, "temp_audio")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
LIVEPORTRAIT_DIR = os.path.join(BASE_DIR, "LivePortrait")
WAV2LIP_DIR = os.path.join(BASE_DIR, "Wav2Lip")

# Wav2Lip model checkpoint
WAV2LIP_CHECKPOINT = os.path.join(WAV2LIP_DIR, "checkpoints", "wav2lip_gan.pth")

# Avatar source video
AVATAR_VIDEO_PATH = os.path.join(BASE_DIR, "Telugu_Avatar_Assistant_Saree_Video.mp4")

os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

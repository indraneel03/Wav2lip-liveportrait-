# Live Portrait AI Chat

A real-time AI avatar chat app using OpenAI Realtime together with a
low-latency Wav2Lip / LivePortrait rendering pipeline.

## Pipeline

```text
Microphone or Text -> OpenAI Realtime / OpenAI fallback -> TTS PCM -> Lip Sync -> Avatar Video
```

## Features

- OpenAI Realtime for streaming voice and text responses.
- OpenAI fallback models for chat, transcription, and TTS.
- FastAPI backend with WebSocket streaming.
- Low-latency Wav2Lip rendering path.
- Optional LivePortrait animation path.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-your-openai-key-here
```

### 3. Configure avatar media

Set the avatar source video path in [config.py](/d:/Live_Portrait/config.py).

### 4. Run the server

```bash
python app.py
```

Then open `http://localhost:8000`.

## Main files

```text
Live_Portrait/
|-- app.py
|-- config.py
|-- lipsync_service.py
|-- static/
|   |-- index.html
|   `-- app.js
|-- temp_audio/
`-- outputs/
```

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Frontend |
| `/api/chat` | POST | One-shot response |
| `/ws/chat` | WebSocket | Streaming response |
| `/api/avatar-image` | GET | Static avatar preview |
| `/api/avatar-video` | GET | Avatar source video |

## Notes

- The active provider flow is OpenAI-only.
- `app.py` uses OpenAI Realtime first, then OpenAI fallback models if needed.
- GPU is strongly recommended for low-latency lip sync.

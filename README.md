# STUDY KC AI — Python FastAPI Backend

Provides real Gemini AI general-purpose tutoring (with conversation context and **20+ supported languages** with persistent selection), multimodal Gemini Vision photo question solving, structured animated blackboard lessons, and **realistic multi-scene chalk-writing female teacher classroom video generation** with crisp FFmpeg blackboard formula overlays.

> **Zero fake videos or sample responses:** Missing API keys, missing FFmpeg, retired models, or upstream provider errors return explicit HTTP `401`/`403`/`404`/`429`/`502`/`503`/`504` JSON errors with clear actionable details.

## Supported Languages
English (`EN`), Hindi (`HI`), Hinglish (`HINGLISH`), Bilingual English + Hindi (`EN_HI`), Punjabi (`PA`), Sanskrit (`SA`), Urdu (`UR`), Bengali (`BN`), Marathi (`MR`), Gujarati (`GU`), Tamil (`TA`), Telugu (`TE`), Kannada (`KN`), Malayalam (`ML`), Odia (`OR`), Assamese (`AS`), Nepali (`NE`), French (`FR`), German (`DE`), Spanish (`ES`), Arabic (`AR`), Chinese (`ZH`), and Japanese (`JA`).

Explicit requests like *"Answer me in Punjabi"*, *"मुझे हिंदी में जवाब दो"*, or *"مجھے اردو میں سمجھاؤ"* override the active mode; otherwise the persisted `language` field is preserved across turns without auto-switching.

## Video Model Migration Note (Important)
- **`veo-2.0-generate-001`** was shut down on **June 30, 2026**.
- **`veo-3.1-*-preview`** models were shut down on **October 22, 2026**.
- **`veo-3.1-generate-001`** is a **Vertex AI / Enterprise** model and returns `404 NOT_FOUND` on standard Gemini Developer API keys.
- Use **`gemini-omni-1.2-flash`** (default in `backend/.env.example` and `render.yaml`) via the `v1beta` Interactions API (`google-genai>=2.21.0`). Paid-tier Gemini billing is required for video generation.
- Transient `429` / `503 UNAVAILABLE` overload errors are automatically retried with bounded exponential backoff.

## Blackboard Formula Overlay
To prevent garbled AI-generated equation text in video frames, `_assemble_final_video` renders a dark-green chalk overlay panel (`drawbox` + `drawtext` using `textfile` with `expansion=none`) showing each scene's exact `title`, `formula`, and `board_text`. `backend/Dockerfile` installs `fonts-dejavu-core` and `fonts-noto-core` so Latin, Devanagari, Gurmukhi, Arabic/Urdu, Bengali, Tamil, and other scripts stay crisp.

## Endpoints
- `GET /` — service identity and endpoint list.
- `GET /health` — readiness status (`gemini_configured`, `classroom_video_provider`, `classroom_video_model`, `blackboard_overlay_ready`, `tts_provider`, `ffmpeg_available`, `ffprobe_available`, `supported_languages`, `active_video_jobs`, `max_concurrent_video_jobs`). Never exposes API keys.
- `POST /ai-teacher` — general-purpose multilingual AI chat & doubt tutor (accepts `question`/`message`, `subject`, `language` default `"AUTO"`, `history`, `context`, `mode`). Returns `english_explanation`, `hindi_explanation`, `localized_explanation`, `language`, `language_name`, `language_code`, `formula`, `calculations`, `final_answer`.
- `POST /ask-photo` — multipart Gemini Vision photo question solver (max 15 MB, streamed + magic-byte validated).
- `POST /generate-lesson` — structured animated blackboard lesson plan via Gemini.
- `POST /generate-classroom-video` — starts a multi-scene realistic female teacher chalk-writing video job (`gemini-omni-1.2-flash` or `runway` + optional `elevenlabs`/`openai` TTS + FFmpeg blackboard overlay + H.264/AAC merge + `ffprobe` verification; concurrency-limited via `MAX_CONCURRENT_VIDEO_JOBS`).
- `GET /classroom-video-status/{job_id}` — live stage progress, per-scene statuses, scripts, and assembled `final_video_url` (atomically persisted to disk via `job.json`).
- `GET /videos/{job_id}` & `HEAD /videos/{job_id}` — streams the assembled MP4 file (`video/mp4`, `Accept-Ranges: bytes`).
- `POST /generate-teacher-video` & `GET /video-status/{job_id}` — legacy single-avatar endpoints (D-ID / HeyGen).

## Local Setup & Run
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your GEMINI_API_KEY (and optional video/TTS keys)
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Quick API Test Commands
```bash
curl -s http://localhost:8000/health | python3 -m json.tool

curl -s -X POST http://localhost:8000/ai-teacher \
  -H "Content-Type: application/json" \
  -d '{"question":"Solve 2x + 6 = 14","subject":"Mathematics","language":"pa-IN"}' | python3 -m json.tool
```

## Run Backend Unit Tests
```bash
python3 -m unittest backend/test_backend_logic.py -v
```

## Render Deployment

### Recommended — Docker Web Service / Blueprint (includes FFmpeg, ffprobe & Noto fonts)
`/render.yaml` defaults to `runtime: docker` with `rootDir: backend` and `dockerfilePath: ./Dockerfile`.

1. Push this repository to GitHub/GitLab (never commit `.env`, API keys, keystores, APKs, or ZIPs).
2. In Render, click **New → Blueprint** (reads `/render.yaml`) or **New → Web Service** (**Runtime: Docker**, **Root Directory:** `backend`, **Dockerfile Path:** `./Dockerfile`, **Health Check Path:** `/health`).
3. Set environment variables in Render Dashboard:
   - Required for Chat, Photo Solver & Lessons: `GEMINI_API_KEY`, `GEMINI_MODEL` (`gemini-2.5-flash`).
   - Required for Classroom Video: `CLASSROOM_VIDEO_PROVIDER` (`veo` or `runway`), `VEO_MODEL=gemini-omni-1.2-flash`, `GEMINI_VIDEO_MODEL=gemini-omni-1.2-flash`, `TEACHER_REFERENCE_IMAGE_URL` (HTTPS image), or `RUNWAY_API_KEY` + `RUNWAY_MODEL`.
   - Optional Voiceover: `TTS_PROVIDER` (`none`, `elevenlabs`, or `openai`) + matching keys/voice IDs.
   - Optional Persistent Storage: Attach a Render Persistent Disk mounted at `/app/generated_videos` if you want generated MP4 lessons to survive redeploys and restarts.

## Android App Connection
- **Render Cloud Deployment:** `https://<your-render-service>.onrender.com`
- **Android Emulator:** `http://10.0.2.2:8000`
- **Physical Phone on Same Wi-Fi:** `http://<YOUR_PC_LAN_IP>:8000`

Enter this base URL in **STUDY KC AI → Settings → FastAPI Backend Server** and tap **Test Connection**.

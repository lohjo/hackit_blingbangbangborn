# Agent notes

NeuPoster turns a teacher's topic into a 128x64 monochrome poster for an
ESP32 OLED. Read `README.md` first; this file covers only what a check
cannot tell you.

## Run the checks

```bash
./scripts/check.sh
```

That is the whole gate, locally and in CI. It needs no API keys and makes
no network calls.

## Things that will catch you out

- The app is started from `app/`, not the repository root: `cd app &&
  uvicorn main:app`. `app/main.py` does `import config`, a top-level
  import, so `uvicorn app.main:app` fails. `tests/conftest.py` puts `app/`
  on `sys.path` for the same reason.
- `app/config.py` raises `ValueError` at import time when
  `HUGGINGFACE_API_TOKEN` or `GROQ_API_KEY` is empty. That is deliberate.
  Do not soften it to make a test pass; set the variables instead.
- `app/api/endpoints.py` and `app/services/image_processor.py` define
  `/upload`, `/latest` and a dithering pipeline that **nothing mounts**.
  They are hackathon leftovers. A route exists only if `app/main.py`
  declares it.
- `app/utils.py` duplicates the helper functions in `app/main.py` on
  purpose. Change one and the other goes stale. Nothing imports
  `utils.py` today.
- `esp32_client/esp32_client.ino` reads 1024 bytes over **serial**, not
  HTTP.
  `ESP32_INTEGRATION_GUIDE.md` describes a WiFi polling flow that this
  sketch does not implement. Do not assume firmware matches the guide.
- `_image_paths` turns a URL path segment into a filename. Its id check
  is load-bearing on Windows, where an encoded backslash survives
  routing. Do not relax it.

## Cannot be verified here

The OLED render path needs real hardware. Image generation needs
HuggingFace, Replicate or OpenAI credentials. Both are exercised by hand
and recorded in `.claude/skills/verify-neuposter/SKILL.md`, never faked
in a test.

## Rules

| rule | enforced by |
| --- | --- |
| `.env` and caches stay out of git | `tests/test_repo_hygiene.py`, `.gitignore` |
| every env var the code reads is in `.env.example` | `tests/test_repo_hygiene.py` |
| the server starts and serves its routes | `tests/test_routes.py` |
| posters stay 1024 bytes, black sets bits | `tests/test_oled_bitmap.py` |
| a poster id cannot escape `app/generated/` | `tests/test_routes.py` |
| every module compiles | `scripts/check.sh` |
| CI needs no secrets | `.github/workflows/ci.yml` |

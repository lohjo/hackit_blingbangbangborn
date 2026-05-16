# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**NeuPoster** — AI-powered educational poster generator for ESP32 OLED classroom displays (128x64 monochrome). Groq LLM enhances prompts → image model generates 1024x1024 → pipeline converts to 128x64 1-bit bitmap → ESP32 polls HTTP endpoint to display.

## Running

```bash
# Activate venv (Windows)
venv\Scripts\activate

# Start server
cd app
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Frontend: `http://localhost:8000`  
Test ESP32 endpoint: `curl http://localhost:8000/api/test-esp32`

## Environment

Copy `.env` and fill in keys. Only `HUGGINGFACE_API_TOKEN` and `GROQ_API_KEY` are required (free). Replicate and OpenAI are optional paid fallbacks — `app/config.py` degrades gracefully without them.

## Architecture

```
app/
  main.py           # FastAPI app + all image generation functions
  utils.py          # Duplicate of main.py helper functions (legacy, keep in sync or consolidate)
  config.py         # API key validation, model/age-group constants
  api/
    endpoints.py    # /upload and /latest routes (file-based image storage)
  services/
    image_processor.py  # Floyd-Steinberg dithering → 128x64 1-bit conversion
  templates/index.html  # Single-page UI
  static/           # CSS + JS for frontend
```

### Generation pipeline

1. `create_enhanced_educational_prompt()` — Groq builds OLED-optimized prompt (high contrast, bold, age-specific)
2. Image model called based on user selection:
   - Free: `generate_with_flux_schnell_free()` (HuggingFace) → `generate_with_stable_diffusion_free()` fallback
   - Paid: `generate_with_flux_schnell_replicate()`, `generate_with_openai_dalle3()`
3. `convert_to_oled_bitmap_enhanced()` — PIL resize + grayscale + Floyd-Steinberg dither → 128x64 monochrome
4. Bitmap served at `/latest`; ESP32 polls `/check_update` and fetches on change

### Age groups

`"0-6"`, `"7-12"`, `"13-16"` — each maps to complexity/element/typography specs in `create_enhanced_educational_prompt()` and `config.py`.

## Known issues

- `app/main.py` and `app/utils.py` contain nearly identical code — duplication is intentional legacy from hackathon but should be consolidated eventually.
- No `requirements.txt` — dependencies only in venv. If rebuilding: `pip install fastapi uvicorn groq openai replicate pillow requests huggingface-hub numpy python-dotenv`.
- ESP32 firmware (Arduino sketch) is documented in `ESP32_INTEGRATION_GUIDE.md` but not in this repo.

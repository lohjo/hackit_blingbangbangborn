"""NeuPoster FastAPI application.

Run from this directory: `uvicorn main:app`. `config` is imported as a
top-level module, so the working directory has to be `app/`.
"""
import requests
import replicate
import openai
from groq import Groq
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import logging
import io
import json
import numpy as np
import base64
from PIL import Image, ImageEnhance, ImageOps
import asyncio
import re
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

import config


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
GENERATED_DIR = BASE_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="NeuPoster")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

pending_image_id: str | None = None


def _safe_id(text: str) -> str:
    # The suffix generate_poster appends runs to 41 characters and _IMAGE_ID
    # rejects anything over 128, so a long topic is cut here. Without the cut
    # the poster 404s after the model has already drawn and charged for it.
    text = re.sub(r"[^a-z0-9]+", "_", text.strip().lower())
    return text.strip("_")[:80].rstrip("_") or "poster"


_IMAGE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _image_paths(image_id: str) -> dict:
    # image_id reaches here straight from a URL path or a request body, so it is
    # checked before it becomes a filename. Routing rejects an encoded forward
    # slash, but %5C survives it and separates directories on Windows, which
    # would otherwise let a request walk out of GENERATED_DIR.
    if not _IMAGE_ID.match(image_id) or image_id in {".", ".."}:
        raise HTTPException(status_code=404, detail="Image not found")
    return {
        "png": GENERATED_DIR / f"{image_id}.png",
        "xbm": GENERATED_DIR / f"{image_id}.xbm",
        "raw": GENERATED_DIR / f"{image_id}.bin",
        "meta": GENERATED_DIR / f"{image_id}.json",
    }


def _bytes_to_xbm(data: bytes, name: str = "image") -> str:
    # XBM packs 1 bit per pixel LSB-first within each byte, which is the order
    # convert_to_oled_bitmap_enhanced already emits, so the bytes pass straight
    # through. U8g2's drawXBM on the ESP32 expects the same order.
    hex_bytes = [f"0x{b:02x}" for b in data]
    rows = [", ".join(hex_bytes[i:i + 12]) for i in range(0, len(hex_bytes), 12)]
    safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", name) or "image"
    body = ",\n  ".join(rows)
    return (
        f"#define {safe_name}_width {config.OLED_WIDTH}\n"
        f"#define {safe_name}_height {config.OLED_HEIGHT}\n"
        f"static unsigned char {safe_name}_bits[] = {{\n  {body}\n}};\n"
    )


class GeneratePosterRequest(BaseModel):
    topic: str = Field(min_length=1)
    age_group: str = Field(default="7-12")
    model: str = Field(default=config.DEFAULT_MODEL)
    complexity: str | None = None
    style: str = Field(default="infographic")


class GeneratePosterResponse(BaseModel):
    image_id: str
    generation_time: float
    cost_estimate: str | None = None
    model: str
    age_group: str


class ESP32Request(BaseModel):
    image_id: str = Field(min_length=1)


def create_enhanced_educational_prompt(groq_client: Groq, topic: str, age_group: str, style: str = "infographic") -> str:
    """
    Enhanced Groq prompt creation specifically for educational infographics
    """
    try:
        age_specifications = {
            "0-6": {
                "complexity": "very simple, single concept focus",
                "elements": "basic shapes, primary colors, minimal text, large icons",
                "text": "single words, maximum 3-4 labels",
                "visual_style": "cartoon-like, friendly, rounded shapes"
            },
            "7-12": {
                "complexity": "moderate detail, step-by-step processes",
                "elements": "clear diagrams, process arrows, explanatory icons",
                "text": "short phrases, clear labeling, instructional text",
                "visual_style": "clean infographic, educational diagram style"
            },
            "13-16": {
                "complexity": "detailed scientific accuracy, technical concepts",
                "elements": "complex diagrams, molecular structures, detailed processes",
                "text": "technical terminology, detailed explanations, scientific accuracy",
                "visual_style": "scientific poster, technical illustration"
            }
        }
       
        age_spec = age_specifications.get(age_group, age_specifications["7-12"])
       
        system_prompt = f"""You are an expert educational content creator and prompt engineer. Create a highly detailed image generation prompt for an educational poster about '{topic}' designed for {age_group} year olds.


CRITICAL REQUIREMENTS for ESP32 OLED Display (128x64 monochrome):
- HIGH CONTRAST: Pure black text/icons on white background
- BOLD TYPOGRAPHY: Sans-serif, minimum 12pt equivalent, thick strokes
- SIMPLE GEOMETRY: No fine details, minimum 3px line weights
- CLEAR HIERARCHY: Title at top, main concept center, details around edges
- MINIMAL ELEMENTS: Maximum 6 visual components total
- INFOGRAPHIC STYLE: Clean, educational, diagram-like


Age-specific requirements:
- Complexity: {age_spec['complexity']}
- Visual elements: {age_spec['elements']}
- Text style: {age_spec['text']}
- Visual approach: {age_spec['visual_style']}


Your response should be a single, detailed prompt starting with:
"Educational infographic poster about {topic}, {age_spec['visual_style']}, high contrast black and white design, bold typography, simplified vector illustrations, {age_spec['elements']}, clean white background, minimalist layout, classroom wall poster, {age_spec['text']}, OLED display optimized"


Include specific visual elements that would help students understand {topic} at the {age_group} level.
End with: "Negative: photorealistic, cluttered, small text, complex gradients, dark backgrounds, fine details, low contrast"
"""


        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create the perfect image generation prompt for teaching {topic} to {age_group} year olds, optimized for monochrome display"}
            ],
            model="llama-3.1-70b-versatile",
            temperature=0.3,
            max_tokens=300
        )
       
        enhanced_prompt = response.choices[0].message.content.strip()
        logger.info(f"Enhanced prompt generated: {enhanced_prompt}")
        return enhanced_prompt
       
    except Exception as e:
        logger.error(f"Groq API error: {e}")
        return f"Educational infographic poster about {topic}, high contrast black and white design, bold typography, simplified vector illustrations, clean diagrams with labels, arrows showing process flow, child-friendly icons, white background, classroom poster style, OLED display optimized. Negative: photorealistic, cluttered, small text, dark backgrounds"


def convert_to_oled_bitmap_enhanced(image_data: bytes) -> bytes:
    """
    Enhanced conversion optimized for educational content
    """
    try:
        image = Image.open(io.BytesIO(image_data))
       
        if image.mode != 'RGB':
            image = image.convert('RGB')
       
        image.thumbnail((128, 64), Image.Resampling.LANCZOS)
       
        oled_image = Image.new('RGB', (128, 64), 'white')
       
        x_offset = (128 - image.width) // 2
        y_offset = (64 - image.height) // 2
        oled_image.paste(image, (x_offset, y_offset))
       
        enhancer = ImageEnhance.Contrast(oled_image)
        oled_image = enhancer.enhance(2.5)
       
        enhancer = ImageEnhance.Sharpness(oled_image)
        oled_image = enhancer.enhance(2.0)
       
        oled_image = oled_image.convert('L')
       
        threshold = 128
        oled_image = oled_image.point(lambda x: 255 if x > threshold else 0, mode='1')
       
        bitmap_data = []
        pixels = np.array(oled_image)
       
        for y in range(64):
            for x in range(0, 128, 8):
                byte = 0
                for bit in range(8):
                    if x + bit < 128:
                        if pixels[y, x + bit] == 0:
                            byte |= (1 << bit)
                bitmap_data.append(byte)
       
        return bytes(bitmap_data)
       
    except Exception as e:
        logger.error(f"Enhanced image conversion error: {e}")
        raise HTTPException(status_code=500, detail=f"Image conversion failed: {str(e)}")


async def generate_with_flux_schnell_free(prompt: str, hf_token: str) -> bytes:
    """
    Generate image using FLUX.1-schnell via Hugging Face Serverless API (FREE)
    """
    try:
        logger.info("Generating image with FLUX.1-schnell (FREE via HF)...")
       
        api_url = "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell"
        headers = {"Authorization": f"Bearer {hf_token}"}
       
        payload = {
            "inputs": prompt,
            "parameters": {
                "num_inference_steps": 4,
                "guidance_scale": 3.5,
                "width": 1024,
                "height": 1024,
                "scheduler": "FlowMatchEulerDiscreteScheduler"
            }
        }
       
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = requests.post(api_url, headers=headers, json=payload, timeout=120)
                response.raise_for_status()
               
                if response.headers.get("content-type", "").startswith("image"):
                    return response.content
                else:
                    error_data = response.json()
                    if "loading" in str(error_data).lower():
                        logger.info(f"Model loading, attempt {attempt + 1}/{max_retries}")
                        await asyncio.sleep(20)
                        continue
                    else:
                        raise Exception(f"API Error: {error_data}")
                       
            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    logger.info(f"Request timeout, retrying... ({attempt + 1}/{max_retries})")
                    await asyncio.sleep(10)
                    continue
                else:
                    raise Exception("Request timed out after all retries")
                   
        raise Exception("Failed to generate image after all retries")
       
    except Exception as e:
        logger.error(f"FLUX generation error: {e}")
        raise HTTPException(status_code=500, detail=f"FLUX generation failed: {str(e)}")


async def generate_with_stable_diffusion_free(prompt: str, hf_token: str) -> bytes:
    """
    Fallback: Stable Diffusion via HF Serverless API (FREE)
    """
    try:
        logger.info("Generating image with Stable Diffusion XL (FREE)...")
       
        api_url = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0"
        headers = {"Authorization": f"Bearer {hf_token}"}
       
        payload = {
            "inputs": prompt,
            "parameters": {
                "negative_prompt": "blurry, low quality, dark, cluttered, small text, photorealistic, complex gradients, fine details, adult complexity, low contrast, busy background, overlapping elements",
                "num_inference_steps": 20,
                "guidance_scale": 8.0,
                "width": 1024,
                "height": 1024
            }
        }
       
        response = requests.post(api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
       
        if response.headers.get("content-type", "").startswith("image"):
            return response.content
        else:
            error_data = response.json()
            raise Exception(f"API Error: {error_data}")
           
    except Exception as e:
        logger.error(f"Stable Diffusion generation error: {e}")
        raise HTTPException(status_code=500, detail=f"Stable Diffusion generation failed: {str(e)}")


async def generate_with_flux_schnell_replicate(prompt: str) -> bytes:
    """
    Generate image using FLUX.1-schnell via Replicate (PAID but fast)
    """
    try:
        logger.info("Generating image with FLUX.1-schnell via Replicate...")
       
        output = replicate.run(
            "black-forest-labs/flux-schnell",
            input={
                "prompt": prompt,
                "go_fast": True,
                "megapixels": "1",
                "num_outputs": 1,
                "aspect_ratio": "1:1",
                "output_format": "png",
                "output_quality": 80,
                "num_inference_steps": 4
            }
        )
       
        if output and len(output) > 0:
            image_url = output[0]
            response = requests.get(image_url)
            response.raise_for_status()
            return response.content
        else:
            raise Exception("No output generated from FLUX")
           
    except Exception as e:
        logger.error(f"FLUX Replicate generation error: {e}")
        raise HTTPException(status_code=500, detail=f"FLUX Replicate generation failed: {str(e)}")


async def generate_with_openai_dalle3(openai_client: openai.OpenAI, prompt: str) -> bytes:
    """
    Generate image using OpenAI DALL-E 3 (PAID but highest quality)
    """
    try:
        logger.info("Generating image with DALL-E 3...")
       
        response = openai_client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1024x1024",
            quality="standard",
            n=1,
            response_format="b64_json"
        )
       
        if response.data and len(response.data) > 0:
            image_b64 = response.data[0].b64_json
            image_data = base64.b64decode(image_b64)
            return image_data
        else:
            raise Exception("No output generated from DALL-E 3")
           
    except Exception as e:
        logger.error(f"DALL-E 3 generation error: {e}")
        raise HTTPException(status_code=500, detail=f"DALL-E 3 generation failed: {str(e)}")

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/generate-poster", response_model=GeneratePosterResponse)
async def generate_poster(payload: GeneratePosterRequest):
    start = time.perf_counter()

    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic is required")
    if payload.age_group not in config.SUPPORTED_AGE_GROUPS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported age_group {payload.age_group!r}. Use one of {config.SUPPORTED_AGE_GROUPS}",
        )
    if payload.model not in config.SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model {payload.model!r}. Use one of {config.SUPPORTED_MODELS}",
        )

    groq_client = Groq(api_key=config.GROQ_API_KEY)
    enhanced_prompt = create_enhanced_educational_prompt(
        groq_client=groq_client,
        topic=topic,
        age_group=payload.age_group,
        style=payload.style,
    )

    model = payload.model
    if model == "flux":
        image_bytes = await generate_with_flux_schnell_free(enhanced_prompt, config.HUGGINGFACE_API_TOKEN)
    elif model == "stable-diffusion":
        image_bytes = await generate_with_stable_diffusion_free(enhanced_prompt, config.HUGGINGFACE_API_TOKEN)
    elif model == "flux-replicate":
        if not config.REPLICATE_API_TOKEN:
            raise HTTPException(status_code=400, detail="REPLICATE_API_TOKEN is not set in .env")
        image_bytes = await generate_with_flux_schnell_replicate(enhanced_prompt)
    else:
        if not config.OPENAI_API_KEY:
            raise HTTPException(status_code=400, detail="OPENAI_API_KEY is not set in .env")
        image_bytes = await generate_with_openai_dalle3(openai.OpenAI(api_key=config.OPENAI_API_KEY), enhanced_prompt)

    oled_bytes = convert_to_oled_bitmap_enhanced(image_bytes)

    image_id = f"{_safe_id(topic)}_{payload.age_group}_{model}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    paths = _image_paths(image_id)
    paths["png"].write_bytes(image_bytes)
    paths["raw"].write_bytes(oled_bytes)
    paths["xbm"].write_text(_bytes_to_xbm(oled_bytes, name=_safe_id(image_id)), encoding="utf-8")
    paths["meta"].write_text(
        json.dumps({
            "image_id": image_id,
            "topic": topic,
            "age_group": payload.age_group,
            "model": model,
            "created": int(time.time()),
        }),
        encoding="utf-8",
    )

    return GeneratePosterResponse(
        image_id=image_id,
        generation_time=time.perf_counter() - start,
        cost_estimate=config.MODEL_COSTS.get(model),
        model=model,
        age_group=payload.age_group,
    )


# A poster id carries a timestamp and a uuid fragment, so a given id names
# one file forever and the bytes can be cached as far away as possible.
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}


@app.get("/poster/{image_id}/preview")
async def poster_preview(image_id: str):
    paths = _image_paths(image_id)
    if not paths["png"].exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(paths["png"], media_type="image/png", headers=IMMUTABLE)


@app.get("/poster/{image_id}")
async def poster_xbm(image_id: str):
    paths = _image_paths(image_id)
    if not paths["xbm"].exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(
        paths["xbm"],
        media_type="image/x-xbitmap",
        filename=f"{image_id}.xbm",
        headers=IMMUTABLE,
    )


@app.post("/send_to_esp32")
async def send_to_esp32(payload: ESP32Request):
    global pending_image_id
    if not _image_paths(payload.image_id)["raw"].exists():
        raise HTTPException(status_code=404, detail="Image not found")
    pending_image_id = payload.image_id
    return {"status": "queued", "image_id": pending_image_id}


@app.get("/check_update")
async def check_update():
    return {"update": pending_image_id is not None}


@app.get("/latest")
async def latest():
    global pending_image_id
    if not pending_image_id:
        return JSONResponse(status_code=404, content={"detail": "No pending image"})

    image_id = pending_image_id
    raw_path = _image_paths(image_id)["raw"]
    if not raw_path.exists():
        pending_image_id = None
        return JSONResponse(status_code=404, content={"detail": "Pending image missing"})

    raw = raw_path.read_bytes()
    # The integration guide's polling flow delivers each queued poster once, so
    # the ESP32 does not redraw the same bitmap on every five-second poll.
    pending_image_id = None
    return {
        "filename": image_id,
        "width": config.OLED_WIDTH,
        "height": config.OLED_HEIGHT,
        "data": [f"0x{b:02x}" for b in raw],
        "size": len(raw),
        "timestamp": int(time.time()),
    }


@app.get("/api/test-esp32")
async def test_esp32():
    poster_ids = sorted(p.stem for p in GENERATED_DIR.glob("*.xbm"))
    return {
        "status": "API working",
        "available_posters": len(poster_ids),
        "poster_ids": poster_ids,
        "pending_image": pending_image_id,
    }

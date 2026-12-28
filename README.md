# NeuPoster

Turn a classroom topic into a poster sized for a 128x64 monochrome OLED.

A teacher types a topic such as "Photosynthesis" and picks an age group.
Groq expands that into a detailed image prompt tuned for a tiny
high-contrast display, an image model draws it, and the result is
reduced to a 1024-byte 1-bit bitmap that an ESP32 can show on a 0.96 inch
OLED. The web UI also offers the bitmap as an XBM file.

Built for teachers who want the wall display to follow the lesson, and
for anyone wiring a cheap OLED to a web service.

## Quickstart

Needs Python 3.11 or newer.

```bash
git clone https://github.com/lohjo/hackit_blingbangbangborn.git
cd hackit_blingbangbangborn

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then fill in the two required keys

cd app
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open <http://localhost:8000>. Check the API without generating anything:

```bash
curl http://localhost:8000/api/test-esp32
```

The server must be started from `app/`. `app/main.py` imports `config`
as a top-level module, so `uvicorn app.main:app` from the repository
root will not work.

## Configuration

Copy `.env.example` to `.env`. `app/config.py` reads these and raises at
startup if a required one is missing.

| Variable | Required | Used for |
| --- | --- | --- |
| `GROQ_API_KEY` | yes | expanding the topic into an image prompt |
| `HUGGINGFACE_API_TOKEN` | yes | the two free image models |
| `REPLICATE_API_TOKEN` | no | the `flux-replicate` model |
| `OPENAI_API_KEY` | no | the `openai` DALL-E 3 model |

Image models, chosen per request:

| Model id | Provider | Cost |
| --- | --- | --- |
| `flux` | HuggingFace Serverless, FLUX.1-schnell | free |
| `stable-diffusion` | HuggingFace Serverless, SDXL base 1.0 | free |
| `flux-replicate` | Replicate, FLUX.1-schnell | paid |
| `openai` | OpenAI DALL-E 3 | paid |

Age groups are `0-6`, `7-12` and `13-16`. Each one changes the
complexity, wording and visual style Groq is asked for.

## HTTP API

| Route | Purpose |
| --- | --- |
| `GET /` | the generator page |
| `POST /generate-poster` | generate from `{topic, age_group, model}` |
| `GET /poster/{id}/preview` | the generated PNG |
| `GET /poster/{id}` | the same poster as an XBM file |
| `POST /send_to_esp32` | queue a poster id for the next device poll |
| `GET /check_update` | whether a poster is queued |
| `GET /latest` | the queued 1024-byte frame, delivered once |
| `GET /api/test-esp32` | what is on disk and what is queued |

`app/api/endpoints.py` and `app/services/image_processor.py` are
hackathon leftovers that nothing mounts. Their routes are not served.

## Hardware

See [ESP32_INTEGRATION_GUIDE.md](ESP32_INTEGRATION_GUIDE.md) for wiring
and for what the included sketch does and does not do.

## Running the checks

```bash
pip install -r requirements-dev.txt
./scripts/check.sh
```

`requirements-dev.txt` includes `requirements.txt` and adds pytest and
httpx, which the suite needs. Compiles every module and runs the test
suite. No API keys, no network.
The same command runs in CI on every pull request.

## Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report a vulnerability through
[SECURITY.md](SECURITY.md).

## Licence

MIT. See [LICENSE](LICENSE).

---
name: verify-neuposter
description: Launch NeuPoster, drive its real HTTP surface and the 128x64 bitmap pipeline, and leave evidence. Use when asked to verify, smoke test, demo or confirm a change to the poster backend or the ESP32 delivery flow.
---

# Verify NeuPoster

Proves the server starts, serves its routes, and hands a real 1024-byte
frame to a device. Image generation and the physical OLED are not
reachable here and are never faked.

## Launch

```bash
./scripts/verify.sh [evidence_dir] [port]
```

Defaults to `.verify-evidence` and port 8010. One command does launch,
doctor, drive, evidence and cleanup, and exits non-zero on the first
failure. Read it before changing it; every step prints what to fix.

To work by hand instead:

```bash
cd app && uvicorn main:app --host 127.0.0.1 --port 8010
```

`app/` must be the working directory. `GROQ_API_KEY` and
`HUGGINGFACE_API_TOKEN` must be set to something non-empty, because
`app/config.py` raises at import time otherwise. Placeholders are enough
for every route except `/generate-poster`.

## Doctor

Before blaming the app, check in this order.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Attribute "app" not found in module "main"` | started from the repo root, or `app/main.py` lost its app object | `cd app` first |
| `ModuleNotFoundError: config` | same | `cd app` first |
| `ValueError: Required free API keys not set` | no `.env` and no exported keys | `cp .env.example .env`, or export both |
| port already serving | an earlier run was not cleaned up | pass a free port as the second argument |
| `/` returns 500 | Starlette's `TemplateResponse` signature | it takes `(request, name)`, not `(name, {"request": ...})` |

`./scripts/check.sh` is the offline gate and needs no server. Run it
first; if it fails, verification will too.

## Drive

Features live in `features/`. Start with
[features/README.md](features/README.md). Each file names its
sub-features, how a user reaches it, the exact calls that drive it, and
the traps.

The quickest honest end-to-end path, all of it covered by
`scripts/verify.sh`:

1. Seed a poster with the repository's own converter, so no provider is
   called.
2. `POST /send_to_esp32` with its id.
3. `GET /check_update` returns `{"update": true}`.
4. `GET /latest` returns 1024 bytes as hex strings.
5. `GET /check_update` returns `{"update": false}` again.

Step 5 is the one people forget. Delivery is one-shot by design.

## Evidence

`scripts/verify.sh` writes to the evidence directory:

| File | What it shows |
| --- | --- |
| `summary.txt` | timestamp, commit, interpreter, and what stayed unverified |
| `poster-oled-128x64.png` | the frame rendered as the OLED would show it, scaled 4x |
| `poster.xbm` | the file a user downloads for the sketch |
| `poster-source.png` | the 1024x1024 input before conversion |
| `latest-delivered.out` | the exact JSON a device receives |
| `*.out` | the body of every route that was driven |
| `server.log` | uvicorn's own log, including the request lines |

Look at `poster-oled-128x64.png`, not just the status codes. A run can
return 200 everywhere and still ship a blank frame.

## Cleanup

`scripts/verify.sh` traps EXIT: it kills the server and deletes the
posters it seeded, even when a step fails. After a manual session:

```bash
rm -f app/generated/verify_*
```

Nothing it writes is tracked. `app/generated/` is gitignored.

## Helpers

- `scripts/verify.sh` drives the app. This is the artifact to rerun.
- `scripts/check.sh` compiles and runs the offline tests.
- `tests/test_routes.py` and `tests/test_oled_bitmap.py` hold the same
  assertions as the drive, minus the real server.

## Cannot be verified here

| Capability | Blocker |
| --- | --- |
| `POST /generate-poster` | needs live Groq and HuggingFace credentials |
| Replicate and DALL-E 3 models | paid credentials |
| The OLED render | needs an ESP32 and a 128x64 SH1106 or SSD1306 panel |
| The WiFi device client | not written; the sketch is serial only |

Record these as unverified. Do not stub them and call it a pass.

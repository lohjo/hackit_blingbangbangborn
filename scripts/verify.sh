#!/usr/bin/env bash
# Drive the running app end to end and leave evidence behind.
#
#   ./scripts/verify.sh [evidence_dir] [port]
#
# Launch, doctor, drive, evidence, cleanup, in that order. Needs no API
# keys: the poster is produced with the repository's own converter, so
# every step except image generation is exercised for real.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
EVIDENCE="${1:-$ROOT/.verify-evidence}"
PORT="${2:-8010}"
BASE="http://127.0.0.1:$PORT"
POSTER_ID="verify_7-12_flux_000000"

PY=python
[ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe
[ -x .venv/bin/python ] && PY=.venv/bin/python

mkdir -p "$EVIDENCE"
SERVER_PID=""

cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -f "$ROOT/app/generated/$POSTER_ID".*
}
trap cleanup EXIT

say() { printf '\n== %s ==\n' "$1"; }

say doctor
"$PY" --version
"$PY" -c "import fastapi, uvicorn, PIL, numpy; print('imports ok')"
: "${GROQ_API_KEY:=verify-placeholder}"
: "${HUGGINGFACE_API_TOKEN:=verify-placeholder}"
export GROQ_API_KEY HUGGINGFACE_API_TOKEN
echo "keys set (placeholders are fine, no provider is called)"
if curl -s -o /dev/null --max-time 2 "$BASE/check_update"; then
  echo "FAIL: port $PORT is already serving. Pass a free port as the second argument." >&2
  exit 1
fi

say launch
( cd app && exec "../$PY" -m uvicorn main:app --host 127.0.0.1 --port "$PORT" ) \
  > "$EVIDENCE/server.log" 2>&1 &
SERVER_PID=$!

for _ in $(seq 40); do
  curl -s -o /dev/null --max-time 1 "$BASE/check_update" && break
  sleep 0.5
done
if ! curl -s -o /dev/null --max-time 2 "$BASE/check_update"; then
  echo "FAIL: server did not come up. See $EVIDENCE/server.log" >&2
  exit 1
fi
echo "serving on $BASE"

say "drive: seed a poster with the repository's own converter"
"$PY" - "$POSTER_ID" <<'PYEOF'
import io, sys, pathlib
sys.path.insert(0, "app")
from PIL import Image, ImageDraw
import main

image = Image.new("RGB", (1024, 1024), "white")
draw = ImageDraw.Draw(image)
draw.rectangle([120, 120, 904, 904], outline="black", width=40)
draw.text((420, 480), "VERIFY", fill="black")
buf = io.BytesIO()
image.save(buf, format="PNG")

poster_id = sys.argv[1]
frame = main.convert_to_oled_bitmap_enhanced(buf.getvalue())
assert len(frame) == 1024, f"converter produced {len(frame)} bytes, expected 1024"

paths = main._image_paths(poster_id)
paths["png"].write_bytes(buf.getvalue())
paths["raw"].write_bytes(frame)
paths["xbm"].write_text(main._bytes_to_xbm(frame, name=poster_id), encoding="utf-8")
print(f"seeded {poster_id}: {len(frame)} bytes, {sum(bin(b).count('1') for b in frame)} lit pixels")
PYEOF

say "drive: HTTP surface"
expect() {  # expect <label> <wanted-status> <path>
  local got
  got=$(curl -s -o "$EVIDENCE/$1.out" -w '%{http_code}' "$BASE$3")
  printf '%-28s %s -> %s\n' "$1" "$3" "$got"
  if [ "$got" != "$2" ]; then
    echo "FAIL: $1 expected $2, got $got. Body in $EVIDENCE/$1.out" >&2
    exit 1
  fi
}

expect index                200 "/"
expect static-js            200 "/static/js/script.js"
expect static-css           200 "/static/css/styles.css"
expect test-esp32           200 "/api/test-esp32"
expect check-update-idle    200 "/check_update"
expect latest-empty         404 "/latest"
expect poster-xbm           200 "/poster/$POSTER_ID"
expect poster-preview       200 "/poster/$POSTER_ID/preview"
expect traversal-blocked    404 "/poster/..%5C..%5Cconfig/preview"
expect unknown-poster       404 "/poster/does-not-exist"

grep -q '"update":false' "$EVIDENCE/check-update-idle.out" \
  || { echo "FAIL: /check_update should be false before anything is queued" >&2; exit 1; }

say "drive: queue the poster and collect it once"
curl -s -X POST "$BASE/send_to_esp32" -H 'Content-Type: application/json' \
  -d "{\"image_id\":\"$POSTER_ID\"}" -o "$EVIDENCE/send-to-esp32.out"
cat "$EVIDENCE/send-to-esp32.out"; echo

expect check-update-queued  200 "/check_update"
grep -q '"update":true' "$EVIDENCE/check-update-queued.out" \
  || { echo "FAIL: queued poster did not show up in /check_update" >&2; exit 1; }

expect latest-delivered     200 "/latest"
"$PY" - "$EVIDENCE/latest-delivered.out" <<'PYEOF'
import json, sys
body = json.load(open(sys.argv[1], encoding="utf-8"))
assert body["size"] == 1024, body["size"]
assert body["width"] == 128 and body["height"] == 64, body
assert len(body["data"]) == 1024, len(body["data"])
print(f"frame delivered: {body['size']} bytes, first bytes {body['data'][:6]}")
PYEOF

expect check-update-drained 200 "/check_update"
grep -q '"update":false' "$EVIDENCE/check-update-drained.out" \
  || { echo "FAIL: /latest must clear the queue, or the device redraws every poll" >&2; exit 1; }

say evidence
cp "app/generated/$POSTER_ID.png" "$EVIDENCE/poster-source.png"
cp "app/generated/$POSTER_ID.xbm" "$EVIDENCE/poster.xbm"
"$PY" - "app/generated/$POSTER_ID.bin" "$EVIDENCE/poster-oled-128x64.png" <<'PYEOF'
import sys
from PIL import Image
raw = open(sys.argv[1], "rb").read()
out = Image.new("1", (128, 64), 1)
for y in range(64):
    for x in range(128):
        if raw[y * 16 + x // 8] >> (x % 8) & 1:
            out.putpixel((x, y), 0)
out.resize((512, 256), Image.NEAREST).save(sys.argv[2])
print("wrote", sys.argv[2], "(what the OLED would show, scaled 4x)")
PYEOF
{
  echo "verified $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "python $("$PY" --version 2>&1)"
  echo
  echo "UNVERIFIED HERE:"
  echo "  POST /generate-poster   needs GROQ_API_KEY and HUGGINGFACE_API_TOKEN"
  echo "  the OLED render         needs an ESP32 and a 128x64 panel"
} > "$EVIDENCE/summary.txt"
ls -la "$EVIDENCE"

say cleanup
echo "evidence in $EVIDENCE"
echo
echo "verify: ok"

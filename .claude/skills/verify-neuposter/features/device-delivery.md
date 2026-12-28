# Device delivery

Queueing a poster and handing it to a device exactly once.

## Sub-features

- Queue a poster id for the next poll (`POST /send_to_esp32`).
- Report whether anything is waiting (`GET /check_update`).
- Deliver the 1024-byte frame and clear the queue (`GET /latest`).
- Report what is on disk and what is queued (`GET /api/test-esp32`).
- Serve a poster as a downloadable XBM (`GET /poster/{id}`).

## How to get to it (user POV)

A teacher generates a poster on the page at `/`, then clicks "Send to
ESP32" under the preview. The browser posts the poster id. From then on
the device owns the flow: it polls `/check_update` every few seconds and
pulls `/latest` when something is waiting. The teacher sees only the
button's success state.

A user can also click "Download XBM" to get the file and flash or pipe
it by hand.

## Driving it

```bash
./scripts/verify.sh /tmp/evidence 8010
```

Or by hand, with the server already up and a poster id in hand:

```bash
curl -s -X POST localhost:8010/send_to_esp32 \
  -H 'Content-Type: application/json' -d '{"image_id":"ID"}'
# {"status":"queued","image_id":"ID"}

curl -s localhost:8010/check_update     # {"update":true}
curl -s localhost:8010/latest | head -c 200
curl -s localhost:8010/check_update     # {"update":false}
```

To get a poster id without calling a provider, seed one with the
repository's own converter. `scripts/verify.sh` does this; copy the
block under "drive: seed a poster".

`GET /latest` is the contract that matters. Assert `size == 1024`,
`width == 128`, `height == 64`, and that `data` has 1024 hex strings.

## Gotchas

- Delivery is one-shot. `/latest` clears `pending_image_id` as it
  returns, so a second call is a 404. Fetch it once and keep the bytes.
- `pending_image_id` is a single module-level slot. Two devices share
  one queue and the first poll wins. There is no device id.
- The slot lives in process memory. Restarting the server silently
  empties the queue.
- `/latest` returns 404 both when nothing is queued and when the queued
  file has vanished. The `detail` string tells them apart.
- `POST /send_to_esp32` checks for the `.bin` file, not the `.png`. A
  poster that exists as a preview but has no raw frame is a 404.
- Poster ids are checked against `[A-Za-z0-9_.-]{1,128}` before becoming
  filenames. An encoded backslash would otherwise walk out of
  `app/generated/` on Windows. A 404 on a strange id is correct.

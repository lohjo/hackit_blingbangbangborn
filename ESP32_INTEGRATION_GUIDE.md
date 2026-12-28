# ESP32 integration guide

How the backend hands a poster to an ESP32, and what the sketch in this
repository actually does.

## What the included sketch does

`esp32_client/esp32_client.ino` waits for 1024 bytes on the **serial
port** at 115200 baud and draws them with `u8g2.drawXBM`. It does not
connect to WiFi and it does not call the API. Feeding it a poster today
means piping the bytes over USB yourself.

A WiFi client that polls `/check_update` and `/latest` is not written
yet. The flow below is the contract that client would implement, and the
backend side of it is in place and covered by tests.

## Hardware

- ESP32 development board
- 128x64 OLED, SH1106 or SSD1306
- Breadboard and jumper wires

The sketch's pin defaults match a Heltec WiFi Kit 32:

```
ESP32    OLED
GPIO4  → SDA
GPIO15 → SCL
GPIO16 → RST
3.3V   → VCC
GND    → GND
```

A plain SSD1306 module usually sits on GPIO21 (SDA) and GPIO22 (SCL)
with no reset pin. Change the `OLED_SDA`, `OLED_SCL` and `OLED_RST`
defines and swap the `U8G2_SH1106_128X64_NONAME_F_HW_I2C` constructor
for the SSD1306 one. Both lines are marked in the sketch.

### Arduino libraries

Install through the Arduino IDE Library Manager:

- U8g2 by oliver
- Wire, bundled with the ESP32 core

`ArduinoJson` is listed by some older notes but the current sketch does
not parse JSON.

### Opening the sketch

Open `esp32_client/esp32_client.ino`. The Arduino IDE requires the
folder name to match the sketch name, which is why it sits in its own
directory.

## Bitmap format

The backend produces exactly 1024 bytes per poster: 128 by 64 pixels,
one bit each. Bits are packed least significant first within a byte,
which is what `u8g2.drawXBM` expects, so the bytes pass straight through
with no reordering. A set bit is a lit pixel, which corresponds to black
in the source image.

## Polling flow

A device fetches a poster in two steps.

```http
GET /check_update
200 {"update": true}
```

```http
GET /latest
200 {
  "filename": "photosynthesis_7-12_flux_1735300000_a1b2c3",
  "width": 128,
  "height": 64,
  "data": ["0x00", "0x01", ...],
  "size": 1024,
  "timestamp": 1735300000
}
```

`/latest` delivers a queued poster once and then clears the queue, so a
device polling every few seconds does not redraw the same frame. With
nothing queued both routes are honest about it: `/check_update` returns
`{"update": false}` and `/latest` returns 404.

A poster is queued by posting its id. Nothing in the web UI does this
today: the browser page only offers the XBM download and the PNG
preview, so queueing is a call you make yourself.

```http
POST /send_to_esp32
{"image_id": "photosynthesis_7-12_flux_1735300000_a1b2c3"}
```

## Checking the backend by hand

Start the server from `app/`, then:

```bash
curl http://localhost:8000/api/test-esp32
```

```json
{
  "status": "API working",
  "available_posters": 2,
  "poster_ids": ["topic1_7-12_flux_1735300000_a1b2c3"],
  "pending_image": null
}
```

Generate a poster in the browser, take its id from the download link,
then `POST /send_to_esp32` with that id and call `/check_update` and
`/latest` to see the frame the device would receive.

## Troubleshooting

- Server will not start: it must be launched from `app/`, and
  `GROQ_API_KEY` and `HUGGINGFACE_API_TOKEN` must be set.
- `Image not found` from `/send_to_esp32`: generate a poster first. Ids
  are returned by `/generate-poster` and listed by `/api/test-esp32`.
- Nothing on the display: check the I2C address and which of SH1106 or
  SSD1306 the panel is, then confirm the baud rate matches the sender.
- Device cannot reach the server: the server must bind `0.0.0.0`, both
  devices must be on the same network, and the host firewall must allow
  the port.

## Not done yet

- The WiFi and HTTP client for the ESP32.
- More than one device. `pending_image_id` is a single process-wide
  slot, so two devices share one queue and the first poll wins.

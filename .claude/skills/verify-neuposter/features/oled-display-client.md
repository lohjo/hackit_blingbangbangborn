# OLED display client

The firmware end. Needs hardware, so it is verified by hand and the
result written down, never simulated and called a pass.

## Sub-features

- Receive 1024 bytes and draw them (`u8g2.drawXBM`).
- Startup screen while waiting for data.
- SH1106 by default, SSD1306 by swapping one constructor line.

## How to get to it (user POV)

A teacher plugs the ESP32 in, the panel shows "XBM Display Ready", and
a poster replaces it when one arrives. Nothing on the web page tells
them whether the device got it.

## Driving it

`esp32_client/esp32_client.ino` reads from the **serial port**, not
WiFi. There is no HTTP client in this repository. To drive it you need
an ESP32, a 128x64 panel and a USB cable.

1. Open `esp32_client/esp32_client.ino` in the Arduino IDE, install
   U8g2, select the board, upload.
2. Confirm the panel shows "XBM Display Ready" at 115200 baud.
3. Fetch a frame and pipe the raw bytes at the port:

```bash
curl -s localhost:8010/latest \
  | python -c "import json,sys; sys.stdout.buffer.write(bytes(int(b,16) for b in json.load(sys.stdin)['data']))" \
  > frame.bin
# then send frame.bin to the serial port at 115200 8N1
```

A host-side check that needs no board: render the frame back to a PNG
and look at it. `scripts/verify.sh` writes `poster-oled-128x64.png` for
exactly this. It proves the bytes are right; it does not prove the panel
draws them.

If no hardware is available, say so in the report. Do not write "OLED
verified".

## Gotchas

- The sketch blocks until 1024 bytes are available. A short write
  leaves it waiting with a stale screen and no error.
- Pin defaults are for a Heltec WiFi Kit 32: SDA 4, SCL 15, RST 16. A
  bare SSD1306 module is usually SDA 21, SCL 22 with no reset, and will
  show nothing until the defines are changed.
- SH1106 and SSD1306 are both 128x64 but address columns differently.
  The wrong constructor gives a shifted or smeared image, not a blank
  one.
- Both ends must agree on 115200 baud. A mismatch gives noise on the
  panel, which looks like a bitmap bug.
- The ESP32 has no idea the poster changed. Pulling `/latest` twice
  loses the frame, because the server clears the queue on the first
  read.
- Some ESP32 boards reset when the serial port opens, so the first
  1024 bytes after connecting can be swallowed by the boot message.

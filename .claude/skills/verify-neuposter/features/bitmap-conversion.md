# Bitmap conversion

Turning a 1024x1024 generated image into the 1024 bytes an OLED draws.

## Sub-features

- Downscale to fit 128x64 while keeping the aspect ratio
  (`convert_to_oled_bitmap_enhanced`).
- Centre on a white 128x64 canvas, padding rather than cropping.
- Push contrast 2.5x and sharpness 2.0x, then threshold at 128.
- Pack to 1 bit per pixel, least significant bit first.
- Emit an XBM source file (`_bytes_to_xbm`).

## How to get to it (user POV)

Invisible. It runs inside `POST /generate-poster` between the image
model returning and the response coming back. The user sees its result
as the preview image and the "Download XBM" link, and the device sees it
as the bytes from `/latest`.

## Driving it

No server needed.

```bash
cd "$(git rev-parse --show-toplevel)"
.venv/Scripts/python.exe -m pytest tests/test_oled_bitmap.py -q
```

Against a real image, with `app/` on `sys.path`:

```python
import io, sys; sys.path.insert(0, "app")
from PIL import Image
import main

buf = io.BytesIO()
Image.open("some-poster.png").convert("RGB").save(buf, format="PNG")
frame = main.convert_to_oled_bitmap_enhanced(buf.getvalue())
assert len(frame) == 1024
```

To see the result rather than trust it, render the frame back to a PNG.
`scripts/verify.sh` does this and writes `poster-oled-128x64.png`.

## Gotchas

- A set bit is a lit pixel, which is **black** in the source image. The
  sense is inverted relative to the grayscale values; `pixels[y, x] == 0`
  sets the bit.
- Bits are packed LSB first within each byte, matching `u8g2.drawXBM`.
  Reversing them produces a mirrored display, not an error.
- `Image.thumbnail` only shrinks. An image smaller than 128x64 is
  centred at its original size, not blown up.
- A square 1024x1024 generation becomes 64x64 and leaves a 32 pixel
  white margin on each side. Half the display is unused. This is why the
  prompt asks for a wide, sparse layout.
- Fine detail and small text do not survive. A one pixel line on a
  1024x1024 canvas disappears entirely after the downscale and the
  contrast pass. Judge output by the rendered PNG, not by the source.
- The contrast enhancement is relative to the image's own mean, so a
  mostly-white image pushes faint marks to pure white rather than
  darkening them.
- Bad input raises `HTTPException(500)`, not a `PIL` error. Callers see
  "Image conversion failed".

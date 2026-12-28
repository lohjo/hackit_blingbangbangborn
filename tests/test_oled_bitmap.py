"""The 128x64 1-bit conversion is what the ESP32 draws, so it is pinned here.

A failure means the OLED will show the wrong pixels, or nothing at all.
"""
import io

import pytest
from PIL import Image

import main

BYTES_PER_ROW = 16
EXPECTED_SIZE = 1024


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_output_is_exactly_one_oled_frame():
    data = main.convert_to_oled_bitmap_enhanced(png_bytes(Image.new("RGB", (128, 64), "white")))
    assert len(data) == EXPECTED_SIZE, (
        f"expected {EXPECTED_SIZE} bytes for a 128x64 1-bit frame, got {len(data)}; "
        "the ESP32 reads a fixed 1024-byte buffer"
    )


def test_white_clears_bits_and_black_sets_them():
    white = main.convert_to_oled_bitmap_enhanced(png_bytes(Image.new("RGB", (128, 64), "white")))
    black = main.convert_to_oled_bitmap_enhanced(png_bytes(Image.new("RGB", (128, 64), "black")))
    assert set(white) == {0x00}, "a white poster must leave every OLED pixel off"
    assert set(black) == {0xFF}, "a black poster must light every OLED pixel"


def test_left_black_right_white_keeps_its_side():
    image = Image.new("RGB", (128, 64), "white")
    for x in range(64):
        for y in range(64):
            image.putpixel((x, y), (0, 0, 0))

    data = main.convert_to_oled_bitmap_enhanced(png_bytes(image))

    for row in range(64):
        start = row * BYTES_PER_ROW
        assert data[start] == 0xFF, f"row {row} should start black, got {data[start]:#04x}"
        assert data[start + BYTES_PER_ROW - 1] == 0x00, (
            f"row {row} should end white, got {data[start + BYTES_PER_ROW - 1]:#04x}; "
            "the image may be mirrored or the byte order reversed"
        )


def test_a_square_poster_is_scaled_and_centred_not_cropped():
    # A 1024x1024 generation scales to 64x64 and sits in the middle of the
    # 128-wide frame, leaving a 32px white margin on each side.
    data = main.convert_to_oled_bitmap_enhanced(png_bytes(Image.new("RGB", (1024, 1024), "black")))

    assert len(data) == EXPECTED_SIZE
    for row in range(64):
        start = row * BYTES_PER_ROW
        assert data[start] == 0x00, f"row {row} left margin should be blank"
        assert data[start + 7] == 0xFF, f"row {row} centre should carry the poster"
        assert data[start + BYTES_PER_ROW - 1] == 0x00, f"row {row} right margin should be blank"


def test_unreadable_input_fails_with_a_500_not_a_traceback():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as caught:
        main.convert_to_oled_bitmap_enhanced(b"not an image")
    assert caught.value.status_code == 500
    assert "conversion failed" in caught.value.detail.lower()


def test_xbm_declares_the_display_size_and_carries_every_byte():
    frame = bytes(range(256)) * 4
    xbm = main._bytes_to_xbm(frame, name="poster_1")

    assert "#define poster_1_width 128" in xbm
    assert "#define poster_1_height 64" in xbm
    emitted = xbm.split("{", 1)[1].rsplit("}", 1)[0]
    values = [int(token, 16) for token in emitted.replace("\n", "").split(",") if token.strip()]
    assert values == list(frame), "the XBM body must reproduce the frame byte for byte"

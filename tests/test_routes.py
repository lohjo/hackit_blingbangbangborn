"""The HTTP surface the browser and the ESP32 both depend on.

Nothing here calls a model provider, so the suite needs no API keys.
"""
import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def generated(tmp_path):
    """The poster directory, nested so tests have somewhere outside it to reach."""
    path = tmp_path / "generated"
    path.mkdir()
    return path


@pytest.fixture
def client(generated, monkeypatch):
    monkeypatch.setattr(main, "GENERATED_DIR", generated)
    monkeypatch.setattr(main, "pending_image_id", None)
    return TestClient(main.app)


def test_index_serves_the_generator_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Educational Poster Generator" in response.text


def test_static_assets_are_mounted(client):
    assert client.get("/static/js/script.js").status_code == 200
    assert client.get("/static/css/styles.css").status_code == 200


def test_check_update_is_false_until_a_poster_is_queued(client):
    assert client.get("/check_update").json() == {"update": False}


def test_latest_reports_nothing_pending(client):
    response = client.get("/latest")
    assert response.status_code == 404
    assert response.json()["detail"] == "No pending image"


def test_queue_then_fetch_delivers_the_frame_once(client, generated):
    frame = bytes([0xAB]) * 1024
    (generated / "demo_7-12_flux_1.bin").write_bytes(frame)

    assert client.post("/send_to_esp32", json={"image_id": "demo_7-12_flux_1"}).json() == {
        "status": "queued",
        "image_id": "demo_7-12_flux_1",
    }
    assert client.get("/check_update").json() == {"update": True}

    body = client.get("/latest").json()
    assert body["width"] == 128 and body["height"] == 64
    assert body["size"] == 1024
    assert body["data"][:2] == ["0xab", "0xab"]

    assert client.get("/check_update").json() == {"update": False}, (
        "a delivered poster must stop being pending, or the ESP32 redraws it every poll"
    )


def test_queueing_an_unknown_poster_is_rejected(client):
    assert client.post("/send_to_esp32", json={"image_id": "nope"}).status_code == 404


def test_unknown_poster_downloads_are_404(client):
    assert client.get("/poster/nope").status_code == 404
    assert client.get("/poster/nope/preview").status_code == 404


# Starlette's path converter rejects an encoded forward slash, but an encoded
# backslash reaches the handler intact and separates directories on Windows.
@pytest.mark.parametrize("image_id", ["..%5Cleaked", "%2e%2e%5cleaked", "..%5C.%5Cleaked"])
def test_poster_ids_cannot_walk_out_of_the_generated_directory(client, generated, image_id):
    secret = generated.parent / "leaked.png"
    secret.write_bytes(b"\x89PNG\r\n\x1a\nnot-for-the-web")

    response = client.get(f"/poster/{image_id}/preview")

    assert response.status_code == 404, f"{image_id!r} read {secret}, which is outside the poster directory"
    assert b"not-for-the-web" not in response.content


def test_generate_poster_rejects_an_unsupported_age_group(client):
    response = client.post("/generate-poster", json={"topic": "Photosynthesis", "age_group": "40-50"})
    assert response.status_code == 400
    assert "age_group" in response.json()["detail"]


def test_generate_poster_rejects_an_unsupported_model(client):
    response = client.post("/generate-poster", json={"topic": "Photosynthesis", "model": "midjourney"})
    assert response.status_code == 400
    assert "model" in response.json()["detail"]


def test_generate_poster_rejects_an_empty_topic(client):
    assert client.post("/generate-poster", json={"topic": ""}).status_code == 422


def test_test_esp32_lists_the_posters_on_disk(client, generated):
    (generated / "demo_7-12_flux_1.xbm").write_text("#define demo_width 128\n")

    body = client.get("/api/test-esp32").json()
    assert body["status"] == "API working"
    assert body["available_posters"] == 1
    assert body["poster_ids"] == ["demo_7-12_flux_1"]
    assert body["pending_image"] is None


def test_generated_posters_are_cacheable_forever(client, generated):
    (generated / "demo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (generated / "demo.xbm").write_text("#define demo_width 128\n")

    for route in ("/poster/demo/preview", "/poster/demo"):
        header = client.get(route).headers["cache-control"]
        assert "immutable" in header and "max-age=31536000" in header, (
            f"{route} returned {header!r}; poster ids are unique so the bytes never change"
        )

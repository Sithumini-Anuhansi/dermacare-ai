import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)
URL = "/api/upload/validate"


def make_image(fmt="PNG", size=(300, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 150, 120)).save(buf, format=fmt)
    return buf.getvalue()


def post(name: str, data: bytes, content_type="image/png"):
    return client.post(URL, files={"file": (name, data, content_type)})


def test_valid_images():
    for fmt, name in [("PNG", "a.png"), ("JPEG", "a.jpg"), ("JPEG", "a.jpeg"), ("WEBP", "a.webp")]:
        res = post(name, make_image(fmt))
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["valid"] is True
        assert body["format"] == fmt
        assert body["dimensions"] == {"width": 300, "height": 300}
        assert body["filename"] == name


def test_unsupported_extension():
    res = post("a.gif", make_image("GIF"), "image/gif")
    assert res.status_code == 415
    assert res.json()["detail"]["code"] == "unsupported_type"


def test_disguised_non_image():
    res = post("a.jpg", b"this is not an image", "image/jpeg")
    assert res.status_code == 422
    assert res.json()["detail"]["code"] == "invalid_image"


def test_wrong_extension_real_format_not_allowed():
    res = post("a.png", make_image("GIF"), "image/png")
    assert res.status_code == 415


def test_truncated_image():
    data = make_image("PNG", (800, 800))
    res = post("a.png", data[: len(data) // 2])
    assert res.status_code == 422


def test_too_small():
    res = post("a.png", make_image("PNG", (100, 300)))
    assert res.status_code == 422
    assert res.json()["detail"]["code"] == "image_too_small"


def test_too_large():
    res = post("a.png", make_image() + b"\0" * (10 * 1024 * 1024))
    assert res.status_code == 413


def test_empty_file():
    res = post("a.png", b"")
    assert res.status_code == 422
    assert res.json()["detail"]["code"] == "empty_file"


def test_missing_file():
    assert client.post(URL).status_code == 422


def test_path_stripped_from_filename():
    res = post("..\\..\\evil\\a.png", make_image())
    assert res.status_code == 200
    assert res.json()["filename"] == "a.png"

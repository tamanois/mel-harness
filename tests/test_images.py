"""Unit tests for the image pipeline. Pillow builds fixtures locally; no network."""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from core.errors import LLMImageError
from client import images as images_module


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._served = False

    def read(self, size: int = -1) -> bytes:
        if self._served:
            return b""
        self._served = True
        return self._payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def _decode_data_url(data_url: str) -> tuple[str, bytes]:
    header, _, payload = data_url.partition(",")
    mime = header[len("data:") : -len(";base64")]
    return mime, base64.b64decode(payload)


class ImagePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _image_file(
        self,
        name: str = "sample.png",
        *,
        size: tuple[int, int] = (64, 48),
        mode: str = "RGB",
        fmt: str = "PNG",
        color: tuple[int, ...] = (200, 10, 10),
    ) -> Path:
        path = self.dir / name
        Image.new(mode, size, color).save(path, format=fmt)
        return path

    def test_local_image_becomes_jpeg_data_url(self) -> None:
        path = self._image_file()

        data_url = images_module.prepare_image(path)

        mime, payload = _decode_data_url(data_url)
        self.assertEqual(mime, "image/jpeg")
        with Image.open(io.BytesIO(payload)) as result:
            self.assertEqual(result.size, (64, 48))
            self.assertEqual(result.mode, "RGB")

    def test_large_image_is_downscaled_to_max_side(self) -> None:
        path = self._image_file(size=(400, 200))

        data_url = images_module.prepare_image(path, max_side=100)

        _, payload = _decode_data_url(data_url)
        with Image.open(io.BytesIO(payload)) as result:
            self.assertEqual(result.size, (100, 50))

    def test_transparent_image_stays_png(self) -> None:
        path = self._image_file(mode="RGBA", color=(0, 0, 0, 0))

        data_url = images_module.prepare_image(path)

        mime, _ = _decode_data_url(data_url)
        self.assertEqual(mime, "image/png")

    def test_http_download_sends_browser_headers(self) -> None:
        raw = self._image_file().read_bytes()
        with mock.patch.object(images_module, "urlopen", return_value=_FakeResponse(raw)) as fetch:
            images_module.prepare_image("https://example.com/cat.png", timeout=5, user_agent="UA/1")

        request = fetch.call_args.args[0]
        headers = {key.lower(): value for key, value in request.headers.items()}
        self.assertEqual(headers["user-agent"], "UA/1")
        self.assertIn("image/", headers["accept"])
        self.assertEqual(headers["referer"], "https://example.com/")
        self.assertEqual(fetch.call_args.kwargs["timeout"], 5)

    def test_download_size_cap_is_enforced(self) -> None:
        with mock.patch.object(images_module, "urlopen", return_value=_FakeResponse(b"x" * 64)):
            with self.assertRaises(LLMImageError):
                images_module.prepare_image("https://example.com/cat.png", max_download_bytes=16)

    def test_data_url_input_is_reencoded(self) -> None:
        raw = self._image_file().read_bytes()
        source = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

        data_url = images_module.prepare_image(source)

        mime, payload = _decode_data_url(data_url)
        self.assertEqual(mime, "image/jpeg")
        self.assertGreater(len(payload), 0)

    def test_missing_file_raises_image_error(self) -> None:
        with self.assertRaises(LLMImageError):
            images_module.prepare_image(self.dir / "does-not-exist.png")

    def test_non_image_payload_raises_image_error(self) -> None:
        path = self.dir / "not-an-image.png"
        path.write_bytes(b"definitely not an image")

        with self.assertRaises(LLMImageError):
            images_module.prepare_image(path)

    def test_invalid_data_url_does_not_echo_payload(self) -> None:
        source = "data:image/png;base64,!!!!not-base64!!!!"

        with self.assertRaises(LLMImageError) as ctx:
            images_module.prepare_image(source)

        self.assertNotIn("!!!!not-base64!!!!", str(ctx.exception))

    def test_prepared_image_is_logged_with_dimensions(self) -> None:
        path = self._image_file(size=(400, 200))

        with self.assertLogs("client.images", level="INFO") as logs:
            images_module.prepare_image(path, max_side=100)

        output = "\n".join(logs.output)
        self.assertIn("source_size=400x200", output)
        self.assertIn("output_size=100x50", output)
        self.assertIn("resized=True", output)
        self.assertIn("mime=image/jpeg", output)

    def test_failure_logs_warning_without_payload(self) -> None:
        source = "data:image/png;base64,!!!!not-base64!!!!"

        with self.assertLogs("client.images", level="WARNING") as logs:
            with self.assertRaises(LLMImageError):
                images_module.prepare_image(source)

        output = "\n".join(logs.output)
        self.assertIn("image data URL decode failed", output)
        self.assertNotIn("!!!!not-base64!!!!", output)

    def test_missing_file_logs_warning(self) -> None:
        with self.assertLogs("client.images", level="WARNING") as logs:
            with self.assertRaises(LLMImageError):
                images_module.prepare_image(self.dir / "missing.png")

        self.assertIn("image read failed", "\n".join(logs.output))

    def test_image_part_wraps_the_data_url(self) -> None:
        path = self._image_file()

        part = images_module.image_part(path)

        self.assertEqual(part["type"], "image_url")
        self.assertTrue(part["image_url"]["url"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()

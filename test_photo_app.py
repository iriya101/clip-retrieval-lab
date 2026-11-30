"""Exercise incremental indexing and local media access without model downloads."""

import re
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photo_app import create_app
from photo_library import PhotoLibrary


class FixtureLibrary(PhotoLibrary):
    def features(self, values, kind):
        if kind == "texts":
            return np.array([[1, 0]], dtype=np.float32)
        return np.array([[1, 0] if photo.getpixel((0, 0))[0] > 128 else [0, 1]
                         for photo in values], dtype=np.float32)


class PhotoAppTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = self.root / "photos"
        self.folder.mkdir()
        self.library = FixtureLibrary(self.root / "cache", "cpu")
        self.client = create_app(self.library).test_client()
        markup = self.client.get("/").get_data(as_text=True)
        self.token = {"X-Photo-Recall": re.search(r'data-token="([^"]+)"', markup)[1]}

    def write(self, filename, color):
        path = self.folder / filename
        path.parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (40, 30), color).save(path)
        return path

    def index(self):
        response = self.client.post("/api/index", json={"path": str(self.folder)}, headers=self.token)
        self.assertEqual(response.status_code, 202)
        for _ in range(150):
            status = self.library.status()
            if not status["scan"]["running"]:
                self.assertEqual(status["scan"]["phase"], "done", status)
                return status
            time.sleep(0.01)
        self.fail("Index did not complete")

    def test_search_preview_and_refresh(self):
        first = self.write("trips/IMG_001.png", "red")
        second = self.write("IMG_002.png", "blue")
        (self.folder / "damaged.jpg").write_bytes(b"not a photo")
        status = self.index()
        self.assertEqual((status["count"], status["scan"]["skipped"]), (2, 1))
        search = self.client.post("/api/search", json={"query": "a red photo"}, headers=self.token)
        photo = search.json["items"][0]
        self.assertEqual(photo["path"], "trips/IMG_001.png")
        thumb = self.client.get(f"/photo/{photo['id']}/thumbnail")
        self.assertEqual(thumb.mimetype, "image/jpeg")
        with self.client.get(f"/photo/{photo['id']}/original") as original:
            self.assertEqual(original.data, first.read_bytes())
            self.assertIn("attachment", original.headers["Content-Disposition"])
        self.assertEqual(self.index()["scan"]["reused"], 2)
        second.unlink()
        self.write("IMG_003.png", "blue")
        status = self.index()
        self.assertEqual((status["count"], status["scan"]["updated"], status["scan"]["removed"]),
                         (2, 1, 1))
        self.assertEqual(self.client.get(f"/photo/{photo['id']}/original",
                                         headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)

    def test_private_api_rejects_an_external_host_or_missing_token(self):
        self.assertEqual(self.client.get("/api/status").status_code, 403)
        self.assertEqual(self.client.get("/api/status", headers={
            **self.token, "Host": "outside.example",
        }).status_code, 400)
        self.assertEqual(self.client.post("/api/search", json={"query": "\u0441\u043e\u0431\u0430\u043a\u0430"},
                                          headers=self.token).status_code, 400)
        self.assertEqual(self.client.get("/assets/photo_app.py").status_code, 404)


if __name__ == "__main__":
    unittest.main()

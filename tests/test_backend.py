import unittest

try:
    from fastapi.testclient import TestClient
    from backend.app.main import app
except ImportError:  # backend dependencies not installed
    TestClient = None


@unittest.skipIf(TestClient is None, "FastAPI not installed")
class BackendTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_classes(self):
        names = [c["name"] for c in self.client.get("/api/classes").json()["classes"]]
        self.assertEqual(names, ["with_mask", "without_mask", "incorrect_mask"])

    def test_yolo_is_recommended_winner(self):
        body = self.client.get("/api/models/status").json()
        self.assertFalse(body["benchmark_required"])
        self.assertEqual(body["recommended_model"], "pipeline_b_yolo")
        self.assertEqual(body["benchmark"]["yolo11n"]["macro_f1"], 0.7251)

    def test_detect_rejects_non_image(self):
        response = self.client.post(
            "/api/detect/image",
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)

    def test_websocket_rejects_bad_model(self):
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/detect?model=bad"):
                pass

    def test_detect_rejects_bad_model_name(self):
        response = self.client.post(
            "/api/detect/image?model=unknown",
            files={"file": ("x.jpg", b"x", "image/jpeg")},
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()

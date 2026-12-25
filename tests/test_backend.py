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

    def test_no_verified_winner_yet(self):
        body = self.client.get("/api/models/status").json()
        self.assertTrue(body["benchmark_required"])
        self.assertIsNone(body["recommended_model"])


if __name__ == "__main__":
    unittest.main()

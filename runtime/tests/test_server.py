"""Live loopback E2E tests for the BitFlow-158 HTTP server."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from runtime.bitflow import BitFlowEngine, ModelConfig
from runtime.bitflow.server import create_server


class TestHttpServer(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)
        self.engine = BitFlowEngine(config=self.cfg, seed=0x5E47158)
        self.server = create_server(self.engine, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.engine.close()

    def _get(self, path: str) -> tuple[int, dict]:
        with urllib.request.urlopen(f"{self.base}{path}") as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_all_endpoints_and_tamper_rejection(self) -> None:
        code, health = self._get("/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        initial_hash = health["model_hash"]

        code, comp = self._post(
            "/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 5, "backend": "neon"}
        )
        self.assertEqual(code, 200)
        receipt = comp["merkle_receipt"]
        self.assertEqual(len(comp["choices"][0]["tokens"]), 5)

        code, chat = self._post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hello مرحبا BitFlow-158"}], "max_tokens": 4},
        )
        self.assertEqual(code, 200)
        self.assertEqual(chat["choices"][0]["message"]["role"], "assistant")
        self.assertTrue(chat["tokens_per_sec"] > 0.0)
        code, ver_chat = self._post("/v1/verify", {"merkle_receipt": chat["merkle_receipt"]})
        self.assertEqual(code, 200)
        self.assertTrue(ver_chat["verified"])

        code, ver_ok = self._post("/v1/verify", {"merkle_receipt": receipt})
        self.assertEqual(code, 200)
        self.assertTrue(ver_ok["verified"])

        bad = dict(receipt)
        mr = bad["merkle_root"]
        bad["merkle_root"] = ("1" if mr[0] == "0" else "0") + mr[1:]
        code, ver_bad = self._post("/v1/verify", {"merkle_receipt": bad})
        self.assertEqual(code, 400)
        self.assertFalse(ver_bad["verified"])

        code, adapt = self._post(
            "/v1/ttt/adapt",
            {"x": [4] * self.cfg.dim, "target_y": [20] * self.cfg.vocab_size},
        )
        self.assertEqual(code, 200)
        self.assertLessEqual(adapt["metrics"]["max_abs_drift"], 1)

        code, rb = self._post("/v1/ttt/rollback", {})
        self.assertEqual(code, 200)
        self.assertTrue(rb["rolled_back"])
        self.assertEqual(rb["model_hash"], initial_hash)

    def test_sse_streaming_utf8_and_receipt(self) -> None:
        data = json.dumps(
            {
                "messages": [{"role": "user", "content": "Hello مرحبا"}],
                "max_tokens": 5,
                "stream": True,
                "backend": "neon",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw = resp.read().decode("utf-8")
        events = [
            line[6:] for line in raw.splitlines() if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        final_evt = json.loads(events[-2])
        self.assertEqual(len(final_evt["tokens"]), 5)
        self.assertGreater(final_evt["tokens_per_sec"], 0.0)
        code, ver = self._post("/v1/verify", {"merkle_receipt": final_evt["merkle_receipt"]})
        self.assertEqual(code, 200)
        self.assertTrue(ver["verified"])


if __name__ == "__main__":
    unittest.main()

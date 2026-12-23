"""Unit tests for BitFlow-158 ctypes bindings and CLI."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from runtime.bitflow import (
    BACKEND_METAL,
    BACKEND_MT,
    BACKEND_NEON,
    BACKEND_SCALAR,
    BitFlowEngine,
    ModelConfig,
)
from runtime.bitflow.cli import main as cli_main


class TestBindingAndCli(unittest.TestCase):
    def test_cross_backend_zero_bit_parity(self) -> None:
        cfg = ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)
        with BitFlowEngine(config=cfg, seed=0x4242) as eng:
            ref_tok, ref_rec = eng.generate([1, 4, 7], 6, BACKEND_SCALAR)
            for b in (BACKEND_NEON, BACKEND_MT, BACKEND_METAL):
                tok, rec = eng.generate([1, 4, 7], 6, b)
                self.assertEqual(tok, ref_tok)
                self.assertEqual(rec["merkle_root"], ref_rec["merkle_root"])
                self.assertTrue(eng.verify_receipt(rec))

    def test_ttt_adapt_and_exact_rollback(self) -> None:
        cfg = ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)
        with BitFlowEngine(config=cfg, seed=0x9999) as eng:
            h0 = eng.model_hash()
            m = eng.ttt_adapt([3] * cfg.dim, [30] * cfg.vocab_size)
            self.assertLessEqual(m["max_abs_drift"], 1)
            eng.ttt_rollback()
            self.assertEqual(eng.model_hash(), h0)

    def test_utf8_tokenizer_and_text_generate(self) -> None:
        cfg = ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)
        with BitFlowEngine(config=cfg, seed=0x7347) as eng:
            for sample in ("Hello BitFlow-158!", "مرحبا بالذكاء الاصطناعي"):
                ids = eng.encode_text(sample)
                self.assertEqual(eng.decode_tokens(ids), sample)
            toks, tok_s, rec = eng.generate_text("Hello مرحبا", max_new_tokens=4)
            self.assertEqual(len(toks), 4)
            self.assertGreater(tok_s, 0.0)
            self.assertTrue(eng.verify_receipt(rec))

    def test_cli_caps_generate_ttt_verify(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["caps"])
        self.assertEqual(rc, 0)
        caps = json.loads(buf.getvalue())
        self.assertIn("arch", caps)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["generate", "--prompt", "1,2,3", "--max-tokens", "4"])
        self.assertEqual(rc, 0)
        gen = json.loads(buf.getvalue())
        self.assertTrue(gen["verified"])
        self.assertEqual(len(gen["tokens"]), 4)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["verify", "--receipt", json.dumps(gen["receipt"])])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["verified"])

        tampered = dict(gen["receipt"])
        mr = tampered["merkle_root"]
        tampered["merkle_root"] = ("1" if mr[0] == "0" else "0") + mr[1:]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["verify", "--receipt", json.dumps(tampered)])
        self.assertEqual(rc, 2)
        self.assertFalse(json.loads(buf.getvalue())["verified"])

    def test_cli_convert_safetensors_roundtrip(self) -> None:
        import os
        import struct
        import tempfile

        payload = struct.pack("<6f", -1.0, 0.0, 1.0, 0.9, -0.95, 0.05)
        hdr = json.dumps(
            {"w0": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, len(payload)]}}
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "m.safetensors")
            out_p = os.path.join(td, "m.bf158")
            with open(in_p, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)))
                f.write(hdr)
                f.write(payload)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["convert", "--in", in_p, "--out", out_p])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["tensors_converted"], 1)
            self.assertGreater(res["bytes_written"], 64)
            self.assertTrue(os.path.isfile(out_p))

    def test_cli_gguf_convert_and_attestation(self) -> None:
        import os
        import struct
        import tempfile

        name = b"w0"
        f32 = struct.pack("<6f", -1.0, 0.0, 1.0, 0.9, -0.9, 0.05)
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, 1, 0)
        buf += struct.pack("<Q", len(name)) + name
        buf += struct.pack("<IQQIQ", 2, 3, 2, 0, 0)
        while len(buf) & 31:
            buf.append(0)
        buf += f32
        with tempfile.TemporaryDirectory() as td:
            in_g = os.path.join(td, "m.gguf")
            out_b = os.path.join(td, "m.bf158")
            with open(in_g, "wb") as f:
                f.write(buf)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["convert", "--in", in_g, "--out", out_b]), 0)
            self.assertEqual(json.loads(out.getvalue())["tensors_converted"], 1)

        with BitFlowEngine(config=ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)) as eng:
            _, rec = eng.generate([1, 2, 3], 3)
            cert = eng.sign_receipt(rec)
            pk = eng.attestation_pubkey_hex()
            self.assertTrue(eng.verify_attestation(cert, pk))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["attest", "--verify", json.dumps(cert), "--pubkey", pk]), 0)
            self.assertTrue(json.loads(out.getvalue())["verified"])
            batch_res = eng.batch_generate(["hello", "world"], max_new_tokens=3)
            self.assertEqual(batch_res["peak_batch_size"], 2)


if __name__ == "__main__":
    unittest.main()

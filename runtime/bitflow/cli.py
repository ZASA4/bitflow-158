"""Zero-dependency CLI for BitFlow-158."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .binding import (
    BACKEND_AUTO,
    BACKEND_I2S_SDOT,
    BACKEND_METAL,
    BACKEND_METAL_GRAPH,
    BACKEND_MT,
    BACKEND_NEON,
    BACKEND_SCALAR,
    BitFlowEngine,
    ModelConfig,
)

_BACKEND_MAP = {
    "scalar": BACKEND_SCALAR,
    "neon": BACKEND_NEON,
    "mt": BACKEND_MT,
    "metal": BACKEND_METAL,
    "i2s": BACKEND_I2S_SDOT,
    "metal-graph": BACKEND_METAL_GRAPH,
    "auto": BACKEND_AUTO,
}


def _parse_tokens(raw: str) -> list[int]:
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bitflow-158",
        description="Deterministic 1.58-bit ternary inference engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("caps", help="Print detected hardware capabilities JSON")

    p_gen = sub.add_parser("generate", help="Run deterministic generation")
    p_gen.add_argument("--prompt", default="1,2,3", help="Comma-separated token IDs")
    p_gen.add_argument("--text", default=None, help="UTF-8 prompt text (uses BPE tokenizer)")
    p_gen.add_argument("--speculative", action="store_true", help="Enable batched speculative decode")
    p_gen.add_argument("--max-tokens", type=int, default=8)
    p_gen.add_argument(
        "--backend", choices=sorted(_BACKEND_MAP.keys()), default="neon"
    )
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--model", default=None, help="Optional .bf158 model path")

    p_ttt = sub.add_parser("ttt", help="Run bounded TTT adapt + rollback check")
    p_ttt.add_argument("--steps", type=int, default=4)

    p_ver = sub.add_parser("verify", help="Verify a Merkle receipt JSON string")
    p_ver.add_argument("--receipt", required=True, help="Receipt JSON string or @file")

    p_ins = sub.add_parser("inspect", help="Inspect model hash and config")
    p_ins.add_argument("--model", default=None)

    p_srv = sub.add_parser("serve", help="Run local verifiable HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--model", default=None)

    p_cvt = sub.add_parser("convert", help="Convert .safetensors or .gguf to .bf158 TILE16")
    p_cvt.add_argument("--in", dest="in_path", required=True, help="Input .safetensors/.gguf path")
    p_cvt.add_argument("--out", dest="out_path", required=True, help="Output .bf158 path")

    p_att = sub.add_parser("attest", help="Verify an Ed25519 inference certificate")
    p_att.add_argument("--verify", required=True, help="Certificate JSON string or @file")
    p_att.add_argument("--pubkey", required=True, help="Ed25519 public key hex")

    p_bb = sub.add_parser("bench-batch", help="Run continuous batching throughput check")
    p_bb.add_argument("--requests", type=int, default=8)
    p_bb.add_argument("--max-tokens", type=int, default=8)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "caps":
        with BitFlowEngine() as eng:
            print(json.dumps(eng.hw_caps(), indent=2))
        return 0

    if args.command == "inspect":
        with BitFlowEngine(model_path=args.model) as eng:
            info = {
                "model_hash": eng.model_hash(),
                "caps": eng.hw_caps(),
            }
            print(json.dumps(info, indent=2))
        return 0

    if args.command == "generate":
        with BitFlowEngine(model_path=args.model) as eng:
            if args.text is not None:
                tokens, tok_s, receipt = eng.generate_text(
                    prompt_text=args.text,
                    max_new_tokens=args.max_tokens,
                    backend=_BACKEND_MAP[args.backend],
                    use_speculative=args.speculative,
                    seed=args.seed,
                )
                print(
                    json.dumps(
                        {
                            "tokens": tokens,
                            "tokens_per_sec": round(tok_s, 2),
                            "backend": args.backend,
                            "speculative": args.speculative,
                            "receipt": receipt,
                            "verified": eng.verify_receipt(receipt),
                        },
                        indent=2,
                    )
                )
            else:
                prompt = _parse_tokens(args.prompt)
                tokens, receipt = eng.generate(
                    prompt=prompt,
                    max_new_tokens=args.max_tokens,
                    backend=_BACKEND_MAP[args.backend],
                    seed=args.seed,
                    greedy=True,
                )
                print(
                    json.dumps(
                        {
                            "tokens": tokens,
                            "backend": args.backend,
                            "receipt": receipt,
                            "verified": eng.verify_receipt(receipt),
                        },
                        indent=2,
                    )
                )
        return 0

    if args.command == "ttt":
        cfg = ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)
        with BitFlowEngine(config=cfg) as eng:
            h_before = eng.model_hash()
            x = [5] * cfg.dim
            y = [24] * cfg.vocab_size
            metrics = [eng.ttt_adapt(x, y) for _ in range(max(1, args.steps))]
            eng.ttt_rollback()
            h_after = eng.model_hash()
            print(
                json.dumps(
                    {
                        "steps": metrics,
                        "rollback_exact": h_before == h_after,
                    },
                    indent=2,
                )
            )
            return 0 if h_before == h_after else 1

    if args.command == "verify":
        raw = args.receipt
        if raw.startswith("@"):
            with open(raw[1:], "r", encoding="utf-8") as f:
                raw = f.read()
        with BitFlowEngine() as eng:
            ok = eng.verify_receipt(raw)
            print(json.dumps({"verified": ok}))
            return 0 if ok else 2

    if args.command == "convert":
        if args.in_path.lower().endswith(".gguf"):
            stats = BitFlowEngine.convert_gguf(args.in_path, args.out_path)
        else:
            stats = BitFlowEngine.convert_safetensors(args.in_path, args.out_path)
        print(json.dumps({"in": args.in_path, "out": args.out_path, **stats}, indent=2))
        return 0

    if args.command == "attest":
        raw = args.verify
        if raw.startswith("@"):
            with open(raw[1:], "r", encoding="utf-8") as f:
                raw = f.read()
        with BitFlowEngine() as eng:
            ok = eng.verify_attestation(raw, args.pubkey)
            print(json.dumps({"verified": ok, "algorithm": "ed25519"}))
            return 0 if ok else 2

    if args.command == "bench-batch":
        prompts = [f"BitFlow request {i}" for i in range(max(1, args.requests))]
        with BitFlowEngine() as eng:
            res = eng.batch_generate(prompts, max_new_tokens=args.max_tokens)
            print(json.dumps({"requests": len(prompts), "peak_batch_size": res["peak_batch_size"],
                              "tokens_per_sec": round(res["tokens_per_sec"], 2),
                              "radix_hits": res["radix_hits"]}, indent=2))
        return 0

    if args.command == "serve":
        from .server import create_server

        with BitFlowEngine(model_path=args.model) as eng:
            srv = create_server(eng, host=args.host, port=args.port)
            host, port = srv.server_address[:2]
            print(f"BitFlow-158 server listening on http://{host}:{port}", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

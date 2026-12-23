"""Three-domain deterministic verification and invariance harness."""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any

from .binding import (
    BACKEND_METAL,
    BACKEND_MT,
    BACKEND_NEON,
    BACKEND_SCALAR,
    BitFlowEngine,
    BitFlowError,
    ModelConfig,
)


def _eval_domain_hardware_determinism(cfg: ModelConfig) -> dict[str, Any]:
    backends = {
        "scalar": BACKEND_SCALAR,
        "neon": BACKEND_NEON,
        "mt": BACKEND_MT,
        "metal": BACKEND_METAL,
    }
    prompt = [1, 5, 11, 2]
    results: dict[str, tuple[list[int], str]] = {}
    with BitFlowEngine(config=cfg, seed=0xD0A1158) as eng:
        for name, code in backends.items():
            toks, rec = eng.generate(prompt, max_new_tokens=8, backend=code, seed=42)
            results[name] = (toks, rec["merkle_root"])

    ref_toks, ref_root = results["scalar"]
    mismatches = [
        name for name, (t, r) in results.items() if t != ref_toks or r != ref_root
    ]
    return {
        "passed": len(mismatches) == 0,
        "backends_tested": sorted(backends.keys()),
        "hamming_diff": len(mismatches),
        "mismatches": mismatches,
        "reference_merkle_root": ref_root,
    }


def _eval_domain_ttt_adaptation(cfg: ModelConfig) -> dict[str, Any]:
    with BitFlowEngine(config=cfg, seed=0xD0B2158) as eng:
        hash_before = eng.model_hash()
        x = [7 if (i % 2 == 0) else -7 for i in range(cfg.dim)]
        target_y = [45 if (r % 2 == 0) else -45 for r in range(cfg.vocab_size)]
        first_loss = None
        last_loss = None
        max_drift = 0
        for step in range(40):
            m = eng.ttt_adapt(x, target_y)
            if step == 0:
                first_loss = m["pre_loss"]
            last_loss = m["post_loss"]
            if m["max_abs_drift"] > max_drift:
                max_drift = m["max_abs_drift"]
        bounded = max_drift <= 1
        eng.ttt_rollback()
        rollback_exact = eng.model_hash() == hash_before
    return {
        "passed": bool(bounded and rollback_exact and last_loss is not None and first_loss is not None and last_loss <= first_loss),
        "first_loss": first_loss,
        "last_loss": last_loss,
        "max_abs_drift": max_drift,
        "bounded": bounded,
        "rollback_exact": rollback_exact,
    }


def _eval_domain_adversarial_security(cfg: ModelConfig) -> dict[str, Any]:
    corrupt_trials = 25
    corrupt_rejected = 0
    tamper_trials = 50
    tamper_detected = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "valid.bf158")
        with BitFlowEngine(config=cfg, seed=0xD0C3158) as eng:
            eng.save_model(model_path)
            _, receipt = eng.generate([2, 6, 10], max_new_tokens=4, backend=BACKEND_NEON)

            with open(model_path, "rb") as f:
                raw = bytearray(f.read())

            for i in range(corrupt_trials):
                mutant = bytearray(raw)
                pos = (i * 37 + 13) % len(mutant)
                mutant[pos] ^= 0x01
                bad_path = os.path.join(tmpdir, f"corrupt_{i}.bf158")
                with open(bad_path, "wb") as bf:
                    bf.write(mutant)
                try:
                    with BitFlowEngine(model_path=bad_path):
                        pass
                except BitFlowError:
                    corrupt_rejected += 1

            base_root = receipt["merkle_root"]
            for i in range(tamper_trials):
                bad_rec = dict(receipt)
                idx = i % len(base_root)
                orig = base_root[idx]
                rep = "0" if orig != "0" else "1"
                bad_rec["merkle_root"] = base_root[:idx] + rep + base_root[idx + 1 :]
                if not eng.verify_receipt(json.dumps(bad_rec)):
                    tamper_detected += 1

    corrupt_rate = corrupt_rejected / corrupt_trials
    tamper_rate = tamper_detected / tamper_trials
    return {
        "passed": corrupt_rate == 1.0 and tamper_rate == 1.0,
        "corrupt_rejection_rate": corrupt_rate,
        "tamper_detection_rate": tamper_rate,
        "corrupt_trials": corrupt_trials,
        "tamper_trials": tamper_trials,
    }


def run_eval_harness() -> dict[str, Any]:
    cfg = ModelConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=2)
    dom_a = _eval_domain_hardware_determinism(cfg)
    dom_b = _eval_domain_ttt_adaptation(cfg)
    dom_c = _eval_domain_adversarial_security(cfg)
    return {
        "all_passed": dom_a["passed"] and dom_b["passed"] and dom_c["passed"],
        "domain_a_hardware_determinism": dom_a,
        "domain_b_ttt_adaptation": dom_b,
        "domain_c_adversarial_security": dom_c,
    }

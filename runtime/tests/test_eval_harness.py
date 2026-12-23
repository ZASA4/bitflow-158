"""Unit test for the 3-domain deterministic evaluation harness."""

from __future__ import annotations

import unittest

from runtime.bitflow.eval_harness import run_eval_harness


class TestEvalHarness(unittest.TestCase):
    def test_all_three_domains_pass(self) -> None:
        report = run_eval_harness()
        self.assertTrue(report["all_passed"], msg=str(report))
        self.assertEqual(report["domain_a_hardware_determinism"]["hamming_diff"], 0)
        self.assertTrue(report["domain_b_ttt_adaptation"]["bounded"])
        self.assertTrue(report["domain_b_ttt_adaptation"]["rollback_exact"])
        self.assertEqual(
            report["domain_c_adversarial_security"]["corrupt_rejection_rate"], 1.0
        )
        self.assertEqual(
            report["domain_c_adversarial_security"]["tamper_detection_rate"], 1.0
        )


if __name__ == "__main__":
    unittest.main()

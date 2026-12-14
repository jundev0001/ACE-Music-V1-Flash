"""Regression tests for small vLLM worker fixes (abort_request list arg and telemetry defaults)."""

import os
from pathlib import Path
import unittest

from acemusic.backend.pytorch.lm import AceMusicFlashLoopLM
from acemusic.lm.stages import Cancel, Paused


class VllmSmallFixesTest(unittest.TestCase):
    def test_sync_fallback_passes_request_id_list_to_abort_request(self):
        aborted = []

        class FakeSyncEngine:
            def add_request(self, request_id, prompt, sampling):
                pass

            def has_unfinished_requests(self):
                return True

            def step(self):
                return []

            def abort_request(self, request_ids):
                aborted.append(request_ids)

        model = object.__new__(AceMusicFlashLoopLM)
        model.loop = None
        model.engine = FakeSyncEngine()
        cancelled = Cancel(Path("unused"))
        cancelled.set()
        with self.assertRaises(Paused):
            list(model.outputs("req-123", {}, {}, cancelled))
        self.assertEqual(aborted, [["req-123"]])

    def test_third_party_telemetry_opt_outs_are_defaulted_on_import(self):
        for var in ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "HF_HUB_DISABLE_TELEMETRY"):
            self.assertIn(var, os.environ)


if __name__ == "__main__":
    unittest.main()

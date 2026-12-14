"""Depth validation, loop configuration and joint-weight boundary semantics."""

import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from acemusic.lm.loop_config import DraftCheckpoint, loop_depth, ortho_epsilon


class LoopConfiguration(unittest.TestCase):
    def test_supported_depths_and_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(loop_depth(), 2)
            for expected in (1, 2, 3):
                os.environ["ACEMUSIC_LOOP_DEPTH"] = str(expected)
                self.assertEqual(loop_depth(), expected)
            os.environ["ACEMUSIC_LOOP_DEPTH"] = "4"
            with self.assertRaises(ValueError):
                loop_depth()

    def test_joint_target_only_uses_drafts_with_matching_taps(self):
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            loop = checkpoint / "loop"
            drafter = checkpoint / "drafter"
            loop.mkdir()
            drafter.mkdir()
            self.assertIsNone(ortho_epsilon(loop))
            draft_config = drafter / "config.json"
            draft_config.write_text(json.dumps({"target_layer_ids": [1, 8, 15, 22, 29]}))
            self.assertTrue(DraftCheckpoint(checkpoint, drafter, 2).path.samefile(drafter))
            (loop / "config.json").write_text(json.dumps({"injection": "orthoinj", "ortho_eps": 1e-6}))
            self.assertEqual(ortho_epsilon(loop), 1e-6)
            self.assertIsNone(DraftCheckpoint(checkpoint, drafter, 2).path)

            # All three workers use the same five-layer draft concurrently.
            weights = drafter / "model.safetensors"
            weights.touch()
            taps = {"1": [1, 6, 15, 18, 21], "2": [1, 6, 23, 26, 29], "3": [1, 6, 31, 34, 37]}
            saved = json.dumps({"target_layer_ids": taps["2"], "num_target_layers": 32,
                                "target_layer_ids_by_depth": taps})
            draft_config.write_text(saved)
            views = [DraftCheckpoint(checkpoint, drafter, d) for d in (1, 2, 3)]
            for depth, view in enumerate(views, start=1):
                self.addCleanup(view.close)
                loaded = json.loads((view.path / "config.json").read_text())
                self.assertEqual(loaded["target_layer_ids"], taps[str(depth)])
                self.assertEqual(loaded["num_target_layers"], 16 + 8 * depth)
                self.assertTrue((view.path / weights.name).samefile(weights))
            self.assertEqual(draft_config.read_text(), saved)
            # Re-opening the same depth reuses the exact same path so vLLM's AOT cache hits.
            again = DraftCheckpoint(checkpoint, drafter, 3)
            self.addCleanup(again.close)
            self.assertEqual(again.path, views[2].path)
            # Stale files from an older drafter layout are removed on reopen.
            stale = again.path / "obsolete.safetensors"
            stale.touch()
            refreshed = DraftCheckpoint(checkpoint, drafter, 3)
            self.addCleanup(refreshed.close)
            self.assertFalse(stale.exists())
            # A read-only drafter directory falls back to a private temporary view.
            with patch.object(Path, "mkdir", side_effect=PermissionError("read-only")):
                fallback = DraftCheckpoint(checkpoint, drafter, 3)
                self.addCleanup(fallback.close)
                self.assertIsNotNone(fallback.path)
                self.assertNotEqual(fallback.path, views[2].path)
                self.assertTrue((fallback.path / weights.name).samefile(weights))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_joint_boundary_removes_only_parallel_component(self):
        import torch
        from acemusic.backend.pytorch.loop_boundary import inject

        # The second token has a zero write. Its retained state must survive intact.
        state = torch.tensor([[2.0, 3.0], [-1.0, 4.0]])
        decay = torch.tensor([0.5, 2.0])
        write = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
        torch.testing.assert_close(inject(state, decay, write, None), state * decay + write)
        torch.testing.assert_close(
            inject(state, decay, write, 1e-6),
            torch.tensor([[2.0, 6.0], [-0.5, 8.0]]),
        )

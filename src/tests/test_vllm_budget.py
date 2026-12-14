"""vLLM's share of a GPU the audio models also use: one budget for the service and the profile."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from acemusic.backend.vllm_budget import GIB, MIB, budget, is_blackwell_capability
from acemusic.profile.device import configuration

PLAN = Path(__file__).resolve().parents[1] / "crates" / "acemusic" / "src" / "plan.rs"


def plan_rows():
    """The NVIDIA rows of plan.rs: (largest card in GiB, staged, KV cache MiB, share)."""
    source = PLAN.read_text(encoding="utf-8")
    table = source[source.index("const ROWS"):]
    table = table[: table.index("\n];")]
    rows = []
    for body in re.findall(r"Row \{(.*?)\n    \}", table, flags=re.S):
        field = lambda name: re.search(rf"\b{name}: ([^,\n]+),", body).group(1).strip()  # noqa: E731
        largest = field("up_to_gib")
        rows.append((
            float("inf") if "INFINITY" in largest else float(largest),
            field("staged") == "true",
            int(field("kv_cache_mib")),
            float(field("gpu_memory_utilization")),
        ))
    return rows


def vllm_device(total_mib, *, runtime="rocm", capability=None):
    gpu = {"runtime": runtime, "total_mib": total_mib}
    if capability is not None:
        gpu["capability"] = list(capability)
    return dict(
        ar_environment={"packages": {"vllm": "test"}},
        audio_environment={"packages": {}, "gpu": {"name": "test"}},
        gpu=gpu,
    )


def models(root):
    for name in ("lm/loop", "dit", "decoder"):
        (root / name).mkdir(parents=True)
    (root / "lm/config.json").write_text(json.dumps({}))
    for name in ("lm/model.safetensors", "lm/loop/weights.safetensors", "dit/config.json",
                 "dit/weights.safetensors", "decoder/config.json"):
        (root / name).touch()


def launch(root, kv_cache=None, share=None):
    return SimpleNamespace(models=root, target=None, dit=None, decoder=None, drafter=None, backend=None,
                           kv_cache_memory_bytes=kv_cache, gpu_memory_utilization=share)


class BudgetTest(unittest.TestCase):
    def test_every_resident_row_of_the_plan_gets_its_own_budget(self):
        rows = plan_rows()
        self.assertEqual(len(rows), 7)
        resident = [row for row in rows if not row[1]]
        self.assertGreaterEqual(len(resident), 4)
        for largest, _, kv_mib, share in resident:
            size = (largest - 0.25 if largest != float("inf") else 192) * GIB
            self.assertEqual(budget(size), (kv_mib * MIB, share), f"a {size / GIB:.2f} GiB card")

    def test_a_16_gib_card_leaves_room_for_the_audio_models(self):
        kv_cache, share = budget(16304 * MIB)
        self.assertEqual(kv_cache, 2 * GIB)
        self.assertEqual(share, 0.5)

    def test_the_profile_sizes_vllm_to_a_16_gib_card(self):
        """Whatever the executor was started with: nothing, or the old 12 GiB default."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models(root)
            for given in (None, 12 * GIB):
                config, env, metadata = configuration(launch(root, kv_cache=given), vllm_device(16304), "pytorch", 16)
                self.assertEqual(config.kv_cache_memory_bytes, 2 * GIB)
                self.assertEqual(config.gpu_memory_utilization, 0.5)
                self.assertNotIn("ACEMUSIC_LOW_VRAM", env)
                self.assertEqual(metadata["kv_cache_bytes"], 2 * GIB)

    def test_the_profile_keeps_a_smaller_budget_it_was_given(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models(root)
            config, _, _ = configuration(launch(root, kv_cache=GIB, share=0.4), vllm_device(16304), "pytorch", 16)
            self.assertEqual(config.kv_cache_memory_bytes, GIB)
            self.assertEqual(config.gpu_memory_utilization, 0.4)

    def test_a_16_gib_blackwell_card_uses_the_measured_1_gib_budget_without_affecting_others(self):
        self.assertEqual(budget(16304 * MIB, blackwell=True), (GIB, 0.45))
        self.assertEqual(budget(16304 * MIB, blackwell=False), (2 * GIB, 0.5))
        self.assertEqual(budget(12 * GIB, blackwell=True), (GIB, 0.4))
        self.assertEqual(budget(24 * GIB, blackwell=True), (4 * GIB, 0.6))
        self.assertTrue(is_blackwell_capability((12, 0)))
        self.assertTrue(is_blackwell_capability([10, 0]))
        self.assertFalse(is_blackwell_capability((8, 9)))
        self.assertFalse(is_blackwell_capability((9, 0)))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            models(root)
            bw = vllm_device(16304, runtime="cuda", capability=(12, 0))
            config, env, metadata = configuration(launch(root), bw, "pytorch", 16)
            self.assertEqual(config.kv_cache_memory_bytes, GIB)
            self.assertEqual(config.gpu_memory_utilization, 0.45)
            self.assertNotIn("ACEMUSIC_LOW_VRAM", env)
            self.assertEqual(metadata["kv_cache_bytes"], GIB)

            for other in (
                vllm_device(16304, runtime="cuda", capability=(8, 9)),
                vllm_device(16304, runtime="rocm", capability=(12, 0)),
            ):
                config, _, metadata = configuration(launch(root), other, "pytorch", 16)
                self.assertEqual(config.kv_cache_memory_bytes, 2 * GIB)
                self.assertEqual(config.gpu_memory_utilization, 0.5)
                self.assertEqual(metadata["kv_cache_bytes"], 2 * GIB)

    def test_a_worker_command_without_budgets_leaves_them_to_the_worker(self):
        from acemusic.backend import add_model_arguments
        import argparse

        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        args = parser.parse_args([])
        self.assertIsNone(args.kv_cache_memory_bytes)
        self.assertIsNone(args.gpu_memory_utilization)


if __name__ == "__main__":
    unittest.main()

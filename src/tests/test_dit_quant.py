"""Unit tests for opt-in DiT backbone quantization (``ACEMUSIC_DIT_QUANT``) and compile fallback."""

import importlib.util
import os
import unittest
from unittest import mock

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("the PyTorch environment provides torch")

import torch  # noqa: E402
from torch import nn  # noqa: E402

from acemusic.backend.pytorch import compiled, dit_quant  # noqa: E402


class _DummyTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj_qkv = nn.Linear(64, 192, bias=False)
        self.q_proj = nn.Linear(64, 64, bias=True)
        self.down_proj = nn.Linear(128, 64, bias=False)
        self.adaLN_modulation = nn.Linear(64, 64, bias=True)
        self.odd_proj = nn.Linear(64, 12, bias=False)

    def forward(self, x):
        qkv = self.in_proj_qkv(x)
        q = self.q_proj(x)
        d = self.down_proj(qkv[..., :128])
        m = self.adaLN_modulation(x)
        return q + d + m


class DitQuantPolicyTest(unittest.TestCase):
    def test_default_scheme_is_none_and_aliases_normalize(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACEMUSIC_DIT_QUANT", None)
            self.assertEqual(dit_quant.requested_scheme(), "none")
        for raw, expected in (
            ("", "none"),
            ("0", "none"),
            ("bf16", "none"),
            ("FP8", "fp8"),
            ("nf4", "nf4"),
            ("int4", "nf4"),
            ("unknown-scheme", "none"),
        ):
            with mock.patch.dict(os.environ, {"ACEMUSIC_DIT_QUANT": raw}):
                self.assertEqual(dit_quant.requested_scheme(), expected, raw)

    def test_fp8_quantizes_eligible_layers_and_preserves_sensitive_ones(self):
        torch.manual_seed(0)
        ref_tower = _DummyTower().to(torch.bfloat16).eval()
        fp8_tower = _DummyTower().to(torch.bfloat16).eval()
        fp8_tower.load_state_dict(ref_tower.state_dict())

        replaced = dit_quant.quantize(fp8_tower, "fp8")
        # Only q_proj is eligible and not kept wide under FP8.
        self.assertEqual(replaced, 1)
        self.assertIsInstance(fp8_tower.q_proj, dit_quant.FP8Linear)
        self.assertIsInstance(fp8_tower.in_proj_qkv, nn.Linear)
        self.assertIsInstance(fp8_tower.down_proj, nn.Linear)
        self.assertIsInstance(fp8_tower.adaLN_modulation, nn.Linear)
        self.assertIsInstance(fp8_tower.odd_proj, nn.Linear)

        x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = ref_tower(x).float()
            actual = fp8_tower(x).float()
        cosine = torch.nn.functional.cosine_similarity(expected.flatten(), actual.flatten(), dim=0).item()
        self.assertGreater(cosine, 0.995)

    def test_compiled_wrapper_falls_back_gracefully_on_compiler_failure(self):
        linear = nn.Linear(16, 16)
        with mock.patch("torch.compile", return_value=mock.Mock(side_effect=RuntimeError("simulated compiler error"))):
            wrapper = compiled.Compiled(linear, "dummy", dynamic=True)
        x = torch.randn(2, 16)
        out = wrapper(x)
        self.assertEqual(out.shape, (2, 16))
        self.assertIsNone(wrapper.fast)


if __name__ == "__main__":
    unittest.main()

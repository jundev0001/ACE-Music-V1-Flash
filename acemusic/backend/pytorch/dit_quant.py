"""Optional weight and dynamic-FP8 quantization for the DiT transformer backbone.

By default (``ACEMUSIC_DIT_QUANT=none``) the DiT backbone runs in bfloat16, while the two
one-shot text encoders use 4-bit NormalFloat via ``encoder_quant.py``. On 16 GB Blackwell
and Ada cards, ``ACEMUSIC_DIT_QUANT=fp8`` packs eligible DiT backbone projections into
``torch.float8_e4m3fn`` and dispatches through ``torch._scaled_mm`` (with a weight-only
dequantize fallback on CPU or older GPUs), while keeping ``in_proj_qkv``, ``mlp.down_proj``
(whose intermediate activation absmax exceeds 20 000) and modulation projections in
bfloat16. ``ACEMUSIC_DIT_QUANT=nf4`` applies 4-bit NormalFloat weight-only quantization
when ``bitsandbytes`` is installed.
"""

import os

import torch
from torch import nn
from torch.nn import functional as F

from ...host.logging_setup import get_logger
from . import encoder_quant

log = get_logger("dit")

SCHEMES = ("none", "fp8", "nf4")
FP8_MAX = 448.0


def requested_scheme() -> str:
    """Return the normalized ``ACEMUSIC_DIT_QUANT`` scheme: ``none`` (default), ``fp8`` or ``nf4``."""
    raw = os.environ.get("ACEMUSIC_DIT_QUANT")
    if raw is None:
        return "none"
    normalized = raw.strip().lower()
    if normalized in ("", "0", "false", "off", "bf16", "none"):
        return "none"
    if normalized in ("int4", "w4a16", "4bit", "4"):
        normalized = "nf4"
    if normalized not in SCHEMES:
        log.warning("ACEMUSIC_DIT_QUANT={} is not one of {}; keeping DiT backbone in bfloat16", raw, SCHEMES)
        return "none"
    return normalized


def keep_wide(name: str, scheme: str) -> bool:
    """Return True when ``name`` must stay in bfloat16 for numerical or structural reasons."""
    leaf = name.rsplit(".", 1)[-1]
    # dit_tower._gdn_with_query slices mixer.in_proj_qkv.weight[:width] directly.
    if leaf == "in_proj_qkv":
        return True
    # Keep timestep/modulation/boundary layers at full precision.
    if any(token in name for token in ("mod", "adaLN", "time", "proj_in", "proj_out", "final")):
        return True
    # Tensorwise dynamic FP8 loses dynamic range on down_proj's >20k intermediate outliers.
    if scheme == "fp8" and leaf == "down_proj":
        return True
    return False


def eligible(module: nn.Module, scheme: str) -> bool:
    """Whether ``module`` satisfies alignment constraints for ``scheme``."""
    if not isinstance(module, nn.Linear):
        return False
    divisor = 16 if scheme == "fp8" else 64
    return module.in_features % divisor == 0 and module.out_features % divisor == 0


def _supports_scaled_mm(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return (major, minor) >= (8, 9)


class FP8Linear(nn.Module):
    """E4M3 FP8 linear projection using ``torch._scaled_mm`` on Ada/Hopper/Blackwell GPUs."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        weight = linear.weight.data.float()
        w_amax = weight.abs().amax().clamp(min=1e-12)
        scale_w = (w_amax / FP8_MAX).to(dtype=torch.float32, device=weight.device)
        w_fp8 = (weight / scale_w).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
        # A transpose of a contiguous [out, in] matrix is column-major [in, out], as _scaled_mm requires.
        self.register_buffer("weight_t", w_fp8.t())
        self.register_buffer("scale_w", scale_w.reshape(1))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data.to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        if _supports_scaled_mm(x.device):
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            x_amax = x_2d.abs().amax().float().clamp(min=1e-12)
            scale_x = (x_amax / FP8_MAX).reshape(1)
            x_fp8 = (x_2d.float() / scale_x).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            bias = self.bias.to(out_dtype) if self.bias is not None else None
            out = torch._scaled_mm(
                x_fp8,
                self.weight_t,
                scale_a=scale_x,
                scale_b=self.scale_w,
                bias=bias,
                out_dtype=out_dtype,
                use_fast_accum=True,
            )
            return out.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)
        # Weight-only dequantize fallback for CPU tests and pre-Ada GPUs.
        dequant = self.weight_t.t().to(x.dtype) * self.scale_w.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, dequant, bias)


def quantize(module: nn.Module, scheme: str) -> int:
    """Replace eligible ``nn.Linear`` submodules in-place according to ``scheme``."""
    if scheme == "none":
        return 0
    if scheme == "nf4":
        if not encoder_quant.available():
            log.warning("ACEMUSIC_DIT_QUANT=nf4 requested, but bitsandbytes is not installed; keeping bfloat16")
            return 0
        import bitsandbytes as bnb

        replaced = 0
        for name, child in list(module.named_modules()):
            if not name or not eligible(child, "nf4") or keep_wide(name, "nf4"):
                continue
            has_bias = child.bias is not None
            new = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=has_bias,
                quant_type="nf4",
                compute_dtype=torch.bfloat16,
            )
            new.weight = bnb.nn.Params4bit(child.weight.data.clone(), requires_grad=False, quant_type="nf4")
            if has_bias:
                new.bias = nn.Parameter(child.bias.data.clone(), requires_grad=False)
            module.set_submodule(name, new.to(child.weight.device))
            replaced += 1
        return replaced

    if scheme == "fp8":
        replaced = 0
        for name, child in list(module.named_modules()):
            if not name or not eligible(child, "fp8") or keep_wide(name, "fp8"):
                continue
            module.set_submodule(name, FP8Linear(child).to(child.weight.device))
            replaced += 1
        return replaced

    raise ValueError(f"Unsupported DiT quantization scheme: {scheme}")

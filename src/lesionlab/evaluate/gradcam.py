"""Grad-CAM: which part of the image pushed the score for one class up.

It shows where the network looked, not why, and not whether it was right to look there.
"""

from __future__ import annotations

import torch
from torch import nn


def gradcam(net: nn.Module, layer: nn.Module, x: torch.Tensor, target: torch.Tensor):
    """Return (heatmaps in 0..1 at input size, logits). ``target`` holds one class per image."""
    store: dict[str, torch.Tensor] = {}

    def keep(_module, _inputs, output: torch.Tensor) -> None:
        store["a"] = output
        output.register_hook(lambda g: store.__setitem__("g", g))

    net.eval()
    handle = layer.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = net(x.requires_grad_(True))
            net.zero_grad(set_to_none=True)
            logits.gather(1, target[:, None]).sum().backward()
    finally:
        handle.remove()
    weights = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["a"]).sum(1, keepdim=True)).detach()
    cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    peak = cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    return (cam / peak).squeeze(1), logits.detach()

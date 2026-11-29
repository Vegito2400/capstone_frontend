# -*- coding: utf-8 -*-
"""
ViT Explainability Heatmaps (Gradient-Weighted Attention Rollout) -- MedTrace AI
================================================================================

Produces spatial attention/attribution heatmaps for each of the two ViT
branches inside DualViTClassifier and blends them onto their respective inputs.

Why standard CNN GradCAM failed on ViT CLS pooling
-------------------------------------------------
DualViTClassifier classifies solely from the final CLS token (``hidden[:, 0, :]``).
The 196 patch tokens at the output of the last transformer block are discarded
before the fusion head, so their gradients at ``layers[-1]`` are mathematically
zero (producing an all-blue heatmap).

How this module fixes it (Chefer et al. Gradient-Weighted Attention Rollout)
--------------------------------------------------------------------------
1.  Switches the ViT encoders to ``eager`` attention (mathematically identical
    to SDPA, but exposes per-layer attention matrices).
2.  Runs the forward pass with ``output_attentions=True`` and retains gradients
    on every attention map ``A_l`` across all 12 transformer layers.
3.  Back-propagates the predicted class logit through the fusion head and both
    ViT encoders.
4.  At each layer ``l``, computes ``ReLU(grad(A_l) * A_l)``, averages across
    the 12 attention heads, adds the residual identity matrix ``I``, and
    row-normalises.
5.  Multiplies the layer attribution matrices from layer 0 to 11 to obtain the
    rollout from the final CLS token back to all 196 input patches.
6.  Reshapes to 14x14, upsamples bilinearly to 224x224, applies the JET
    colourmap, and blends 50/50 onto the input image.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Colourmap helper (JET via matplotlib -- no opencv needed)
# ---------------------------------------------------------------------------

def _apply_jet_colormap(gray: np.ndarray) -> np.ndarray:
    """
    Convert a float32 2-D array in [0, 1] to an uint8 RGB image using the JET
    colourmap. Returns an H x W x 3 uint8 array.
    """
    try:
        import matplotlib  # type: ignore
        colormap = matplotlib.colormaps["jet"]
        rgb_float = colormap(gray)[:, :, :3]
        return (rgb_float * 255).astype(np.uint8)
    except Exception:
        try:
            import matplotlib.cm as cm  # type: ignore
            colormap = cm.get_cmap("jet")
            rgb_float = colormap(gray)[:, :, :3]
            return (rgb_float * 255).astype(np.uint8)
        except ImportError:
            h, w = gray.shape
            out = np.zeros((h, w, 3), dtype=np.uint8)
            out[:, :, 0] = 255
            out[:, :, 1] = (gray * 255).astype(np.uint8)
            return out


def _ensure_eager_attention(encoder) -> bool:
    """Ensure encoder exposes attention tensors via eager attention."""
    try:
        current = getattr(encoder.config, "_attn_implementation", None)
        if current != "eager" and hasattr(encoder, "set_attn_implementation"):
            encoder.set_attn_implementation("eager")
        return True
    except Exception as exc:
        logger.debug("Could not switch %s to eager attention: %s", type(encoder).__name__, exc)
        return False


def _rollout_from_attentions(attentions: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """
    Compute Chefer et al. gradient-weighted attention rollout from a tuple of
    layer attention tensors ``[1, heads, 197, 197]`` whose gradients are populated.
    Returns a ``[14, 14]`` tensor on CPU, or ``None`` if unavailable.
    """
    if not attentions:
        return None

    seq_len = attentions[0].shape[-1]
    device = attentions[0].device
    rollout = torch.eye(seq_len, device=device, dtype=torch.float32)

    valid_layers = 0
    for attn_l in attentions:
        if attn_l.grad is None:
            continue
        valid_layers += 1
        a = attn_l[0].detach().float()
        g = attn_l.grad[0].detach().float()
        # Only keep positive gradient-weighted attention contributions
        cam_l = F.relu(g * a).mean(dim=0)  # [197, 197]
        eye = torch.eye(seq_len, device=device, dtype=torch.float32)
        cam_l = cam_l + eye
        cam_l = cam_l / cam_l.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        rollout = cam_l @ rollout

    if valid_layers == 0:
        return None

    # CLS token (row 0) attribution to the 196 patch tokens (cols 1..196)
    cls_patches = rollout[0, 1:]
    grid_size = int(round(cls_patches.numel() ** 0.5))
    if grid_size * grid_size != cls_patches.numel():
        return None
    return cls_patches.reshape(grid_size, grid_size).cpu()


def _render_overlay(
    cam_2d: torch.Tensor | None,
    base_image: Image.Image,
    alpha: float = 0.5,
) -> Image.Image:
    """Upsample a 14x14 attribution map to base_image's natural size and blend."""
    base_rgb = base_image.convert("RGB")
    width, height = base_rgb.size
    if cam_2d is None:
        return base_rgb

    cam = cam_2d.unsqueeze(0).unsqueeze(0).float()  # [1, 1, 14, 14]
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)
    cam = cam.squeeze(0).squeeze(0)

    cam_np = cam.numpy().astype(np.float32)
    cam_min = float(cam_np.min())
    # Clip extreme single-token ViT attention spikes (98th percentile) so they
    # don't compress the rest of the anatomical heatmap into solid blue.
    cam_high = float(np.quantile(cam_np, 0.98))
    if cam_high - cam_min <= 1e-8:
        cam_high = float(cam_np.max())
    if cam_high - cam_min > 1e-8:
        cam_np = np.clip((cam_np - cam_min) / (cam_high - cam_min), 0.0, 1.0)
    else:
        cam_np = np.zeros_like(cam_np)

    heatmap_rgb = _apply_jet_colormap(cam_np)
    base_np = np.array(base_rgb, dtype=np.float32)

    blended = (1.0 - alpha) * base_np + alpha * heatmap_rgb.astype(np.float32)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def _layernorm_gradcam_fallback(
    activations: torch.Tensor | None,
    gradients: torch.Tensor | None,
) -> torch.Tensor | None:
    """
    Channel-weighted ViT GradCAM on ``layers[-1].layernorm_before`` as a fallback
    when attention tensors are unavailable. Averages gradients across the patch
    tokens (channel weights) rather than across the hidden dimension.
    """
    if activations is None or gradients is None:
        return None
    a = activations[:, 1:, :].detach().float()   # [1, 196, 768]
    g = gradients[:, 1:, :].detach().float()     # [1, 196, 768]
    ch_weights = g.mean(dim=1, keepdim=True)     # [1, 1, 768]
    cam = F.relu((ch_weights * a).sum(dim=2)).squeeze(0)  # [196]
    grid_size = int(round(cam.numel() ** 0.5))
    if grid_size * grid_size != cam.numel():
        return None
    return cam.reshape(grid_size, grid_size).cpu()


# ---------------------------------------------------------------------------
# Main GradCAM function
# ---------------------------------------------------------------------------

def compute_gradcam(
    model,                  # DualViTClassifier
    t_orig: torch.Tensor,   # preprocessed [1, 3, 224, 224] on model device
    t_ela: torch.Tensor,    # preprocessed [1, 3, 224, 224] on model device
    original_pil: Image.Image,
    ela_pil: Image.Image,
) -> Tuple[Image.Image, Image.Image]:
    """
    Compute explainability heatmaps for both ViT branches and overlay them on
    the corresponding input images.
    """
    model.eval()

    _ensure_eager_attention(model.encoder_orig)
    _ensure_eager_attention(model.encoder_ela)

    # Register fallback hooks on layernorm_before of the last transformer block
    _acts: dict[str, torch.Tensor] = {}
    _grads: dict[str, torch.Tensor] = {}
    _handles = []

    def _ln_before(encoder):
        if hasattr(encoder, "layers"):
            return encoder.layers[-1].layernorm_before
        return encoder.encoder.layer[-1].layernorm_before

    try:
        ln_orig = _ln_before(model.encoder_orig)
        ln_ela = _ln_before(model.encoder_ela)
        _handles.append(
            ln_orig.register_forward_hook(
                lambda m, i, o: _acts.__setitem__("orig", (o[0] if isinstance(o, tuple) else o).detach())
            )
        )
        _handles.append(
            ln_ela.register_forward_hook(
                lambda m, i, o: _acts.__setitem__("ela", (o[0] if isinstance(o, tuple) else o).detach())
            )
        )
        _handles.append(
            ln_orig.register_full_backward_hook(
                lambda m, gi, go: _grads.__setitem__("orig", (go[0] if isinstance(go, tuple) else go).detach())
            )
        )
        _handles.append(
            ln_ela.register_full_backward_hook(
                lambda m, gi, go: _grads.__setitem__("ela", (go[0] if isinstance(go, tuple) else go).detach())
            )
        )
    except Exception as exc:
        logger.debug("Could not attach fallback layernorm_before hooks: %s", exc)

    try:
        with torch.enable_grad():
            out_orig = model.encoder_orig(pixel_values=t_orig, output_attentions=True)
            out_ela = model.encoder_ela(pixel_values=t_ela, output_attentions=True)

            attns_orig = getattr(out_orig, "attentions", None) or ()
            attns_ela = getattr(out_ela, "attentions", None) or ()

            for a in attns_orig:
                a.retain_grad()
            for a in attns_ela:
                a.retain_grad()

            f_o = out_orig.last_hidden_state[:, 0, :]
            f_e = out_ela.last_hidden_state[:, 0, :]
            logits = model.fusion_head(torch.cat([f_o, f_e], dim=-1))

            pred_class = int(logits.argmax(dim=-1).item())
            model.zero_grad()
            logits[0, pred_class].backward()

        cam_orig = _rollout_from_attentions(attns_orig)
        if cam_orig is None:
            cam_orig = _layernorm_gradcam_fallback(_acts.get("orig"), _grads.get("orig"))

        cam_ela = _rollout_from_attentions(attns_ela)
        if cam_ela is None:
            cam_ela = _layernorm_gradcam_fallback(_acts.get("ela"), _grads.get("ela"))

        heatmap_orig = _render_overlay(cam_orig, original_pil)
        heatmap_ela = _render_overlay(cam_ela, ela_pil)

    except Exception as exc:
        logger.warning("GradCAM computation failed: %s -- returning plain inputs.", exc)
        heatmap_orig = original_pil.convert("RGB")
        heatmap_ela = ela_pil.convert("RGB")
    finally:
        for h in _handles:
            h.remove()

    return heatmap_orig, heatmap_ela

# -*- coding: utf-8 -*-
"""
fix_checkpoint.py
=================
Remaps a dual_vit.pt checkpoint saved with transformers==4.45 (Colab)
to the key naming used by a newer local transformers version, then
saves the corrected weights back to disk as dual_vit.pt (overwriting
the original).

Run once from the backend folder:
    python fix_checkpoint.py

After running, verify with:
    python verify_checkpoint.py
"""

import sys
import re
import torch
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

CKPT_PATH = BACKEND_DIR / "models" / "dual_vit_checkpoint" / "dual_vit.pt"

# ---------------------------------------------------------------------------
# Key remapping rules
# Old naming (transformers 4.45 / Colab):
#   encoder_orig.encoder.layer.{i}.attention.attention.query.weight
# New naming (newer local transformers):
#   encoder_orig.layers.{i}.attention.q_proj.weight
# ---------------------------------------------------------------------------
REMAP = [
    # Attention projections
    (r"\.encoder\.layer\.(\d+)\.attention\.attention\.query\.",  r".layers.\1.attention.q_proj."),
    (r"\.encoder\.layer\.(\d+)\.attention\.attention\.key\.",    r".layers.\1.attention.k_proj."),
    (r"\.encoder\.layer\.(\d+)\.attention\.attention\.value\.",  r".layers.\1.attention.v_proj."),
    (r"\.encoder\.layer\.(\d+)\.attention\.output\.dense\.",     r".layers.\1.attention.o_proj."),
    # MLP
    (r"\.encoder\.layer\.(\d+)\.intermediate\.dense\.",          r".layers.\1.mlp.fc1."),
    (r"\.encoder\.layer\.(\d+)\.output\.dense\.",                r".layers.\1.mlp.fc2."),
    # LayerNorms stay the same except dropping "encoder.layer"
    (r"\.encoder\.layer\.(\d+)\.layernorm_before\.",             r".layers.\1.layernorm_before."),
    (r"\.encoder\.layer\.(\d+)\.layernorm_after\.",              r".layers.\1.layernorm_after."),
]


def remap_key(key: str) -> str:
    for pattern, replacement in REMAP:
        new_key = re.sub(pattern, replacement, key)
        if new_key != key:
            return new_key
    return key


def main():
    print(f"Loading checkpoint: {CKPT_PATH}")
    old_state = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=True)

    new_state = {}
    changed = unchanged = 0
    for k, v in old_state.items():
        new_k = remap_key(k)
        new_state[new_k] = v
        if new_k != k:
            changed += 1
        else:
            unchanged += 1

    print(f"  Keys remapped : {changed}")
    print(f"  Keys unchanged: {unchanged}")
    print(f"  Total keys    : {len(new_state)}")

    # Verify against local model before saving
    print("\nVerifying remapped keys against local DualViTClassifier ...")
    from transformers import ViTModel
    from model_service import DualViTClassifier

    enc  = ViTModel.from_pretrained("google/vit-base-patch16-224")
    enc2 = ViTModel.from_pretrained("google/vit-base-patch16-224")
    model = DualViTClassifier(enc, enc2)

    local_keys = set(model.state_dict().keys())
    ckpt_keys  = set(new_state.keys())

    missing    = local_keys - ckpt_keys
    unexpected = ckpt_keys  - local_keys
    matched    = local_keys & ckpt_keys

    print(f"  Matched         : {len(matched)}")
    print(f"  Still missing   : {len(missing)}")
    print(f"  Still unexpected: {len(unexpected)}")

    if missing:
        print("  Missing keys (first 5):", sorted(missing)[:5])
    if unexpected:
        print("  Unexpected keys (first 5):", sorted(unexpected)[:5])

    if missing or unexpected:
        print("\nERROR: Remapping incomplete. Do not overwrite the checkpoint.")
        print("Please share the output above and we will fix the mapping.")
        sys.exit(1)

    # All clear — overwrite checkpoint
    backup_path = CKPT_PATH.parent / "dual_vit_original.pt"
    import shutil
    shutil.copy2(str(CKPT_PATH), str(backup_path))
    print(f"\nOriginal backed up to: {backup_path}")

    torch.save(new_state, str(CKPT_PATH))
    print(f"Fixed checkpoint saved to: {CKPT_PATH}")

    # Quick forward pass sanity check
    print("\nRunning forward pass ...")
    missing_keys, unexpected_keys = model.load_state_dict(new_state, strict=True)
    model.eval()
    dummy = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode():
        logits = model(pixel_values_orig=dummy, pixel_values_ela=dummy)
    import torch.nn.functional as F
    probs = F.softmax(logits, dim=-1).squeeze(0)
    print(f"  Output shape: {tuple(logits.shape)}")
    print(f"  Fake: {probs[0]:.4f}  Real: {probs[1]:.4f}")
    print("\nCheckpoint fixed and verified. Run the backend:")
    print("  uvicorn server:app --reload --port 8000")


if __name__ == "__main__":
    main()

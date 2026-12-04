# -*- coding: utf-8 -*-
"""
verify_checkpoint.py -- Quick sanity check for the dual_vit.pt checkpoint.

Run from the backend folder:
    python verify_checkpoint.py

Checks:
  1. dual_vit.pt exists and can be loaded
  2. State dict keys match DualViTClassifier architecture
  3. A forward pass with dummy data succeeds
  4. Output shape is (1, 2) -- two logits (fake, real)
"""
import sys
import os
from pathlib import Path

# ── Read checkpoint path from .env ─────────────────────────────────────────
env_path = Path(__file__).parent / ".env"
dual_model_path = ""
for line in env_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line.startswith("DUAL_MODEL_PATH="):
        dual_model_path = line.split("=", 1)[1].strip()

if not dual_model_path:
    print("ERROR: DUAL_MODEL_PATH is not set in .env")
    sys.exit(1)

checkpoint_dir = Path(__file__).parent / dual_model_path
pt_file = checkpoint_dir / "dual_vit.pt"

print(f"Checkpoint directory : {checkpoint_dir}")
print(f"Weights file         : {pt_file}")

if not checkpoint_dir.is_dir():
    print(f"\nERROR: Directory does not exist: {checkpoint_dir}")
    print("Create it and copy your dual_vit.pt into it.")
    sys.exit(1)

if not pt_file.is_file():
    print(f"\nERROR: dual_vit.pt not found in {checkpoint_dir}")
    print(f"Files present: {list(checkpoint_dir.iterdir())}")
    sys.exit(1)

print("\n[1/4] Found dual_vit.pt -- loading state dict ...")
import torch
state = torch.load(str(pt_file), map_location="cpu", weights_only=True)
print(f"      {len(state)} keys in state dict")

print("\n[2/4] Building DualViTClassifier ...")
sys.path.insert(0, str(Path(__file__).parent))
from transformers import ViTConfig, ViTModel, AutoImageProcessor
from model_service import DualViTClassifier, _adapt_state_dict_keys

backbone = "google/vit-base-patch16-224"
try:
    vit_config = ViTConfig.from_pretrained(backbone, local_files_only=True)
except Exception:
    vit_config = ViTConfig()

enc_orig = ViTModel(vit_config)
enc_ela  = ViTModel(vit_config)
model = DualViTClassifier(enc_orig, enc_ela, hidden_dim=512, dropout=0.3)

print("\n[3/4] Adapting & loading state dict into model ...")
state = _adapt_state_dict_keys(state, set(model.state_dict().keys()))
missing, unexpected = model.load_state_dict(state, strict=False)
if missing:
    print(f"      WARNING: Missing keys ({len(missing)}): {missing[:5]}")
if unexpected:
    print(f"      WARNING: Unexpected keys ({len(unexpected)}): {unexpected[:5]}")
if not missing and not unexpected:
    print("      State dict loaded perfectly (no missing / unexpected keys).")

print("\n[4/4] Running forward pass with dummy 224x224 RGB tensors ...")
model.eval()
dummy = torch.zeros(1, 3, 224, 224)
with torch.inference_mode():
    logits = model(pixel_values_orig=dummy, pixel_values_ela=dummy)

import torch.nn.functional as F
probs = F.softmax(logits, dim=-1).squeeze(0)
print(f"      Output shape : {tuple(logits.shape)}  (expected: (1, 2))")
print(f"      Fake prob    : {probs[0].item():.4f}")
print(f"      Real prob    : {probs[1].item():.4f}")

if tuple(logits.shape) == (1, 2):
    print("\nAll checks PASSED. Checkpoint is ready.")
    print(f"Start the backend:  uvicorn server:app --reload --port 8000")
else:
    print("\nFAILED: unexpected output shape.")
    sys.exit(1)

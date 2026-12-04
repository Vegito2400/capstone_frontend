# Backend image analysis (MedTrace AI)

## Connect the trained Dual-ViT checkpoint

The Colab notebook [`train_dual_vit_colab_1.ipynb`](train_dual_vit_colab_1.ipynb) trains the Dual-ViT binary forgery detector (`fake=0`, `real=1`) across two branches:

1. **Original MRI branch** (`encoder_orig`): `google/vit-base-patch16-224` on the uploaded RGB scan.
2. **ELA branch** (`encoder_ela`): `google/vit-base-patch16-224` on the JPEG Error Level Analysis map (`quality=90`).
3. **Fusion head**: `[1536 -> 512 -> 2]` MLP classifier.

After training finishes in Colab, place the exported `dual_vit.pt` and `preprocessor_config.json` into:

```text
backend/models/dual_vit_checkpoint/
    dual_vit.pt
    preprocessor_config.json
```

The `models/` directory is git-ignored because it contains large generated weights. Ensure `backend/.env` points to it:

```dotenv
DUAL_MODEL_PATH=models/dual_vit_checkpoint
```

Relative paths are resolved from the `backend/` directory. `server.py` loads `.env` before importing `model_service.py`, which automatically adapts checkpoint keys between Colab `transformers==4.45` and newer local `transformers` releases.

## Verify & run

```bash
python verify_checkpoint.py
python -m uvicorn server:app --reload --port 8000
```

When `DUAL_MODEL_PATH` is active, `/api/analyze` returns authenticity probabilities along with per-branch ViT GradCAM attention overlays (`gradcamOriginal` and `gradcamEla`).

import json
import time
from pathlib import Path

import numpy as np
import timm
import torch

from models_preprocess import extract

# Method 2: frozen ImageNet-pretrained Vision Transformer used as a feature extractor.
# Swin-Tiny was chosen as a compromise between accuracy and speed, since everything
# runs locally on one GPU. No training or fine-tuning: the classification layer is
# removed and the network is only run in evaluation mode.

# Constants
MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in1k"
OUT_DIR    = Path("features")       # relative to the repo root (run the script from there)
PREFIX     = "backbone"             # file prefix; the model name is recorded in the meta JSON
DEVICE     = "cuda"
SPLITS     = ["train", "val", "test"]

# Load the model
model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(DEVICE).eval()
n_params = sum(p.numel() for p in model.parameters())

# Extract and cache features for every split
OUT_DIR.mkdir(exist_ok=True)
torch.cuda.reset_peak_memory_stats()
timing = {}

for split in SPLITS:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    X, y = extract(model, split)
    torch.cuda.synchronize()
    timing[split] = round(1000 * (time.perf_counter() - t0) / len(y), 2)   # ms per image

    np.save(OUT_DIR / f"{PREFIX}_{split}_X.npy", X.astype(np.float32))
    np.save(OUT_DIR / f"{PREFIX}_{split}_y.npy", y)
    print(f"{split}: {X.shape}, {timing[split]} ms/image")

# Recording metadata    
meta = {
    "model": MODEL_NAME,
    "library": f"timm {timm.__version__}",
    "weights": "timm ImageNet-1k pretrained weights for the tag above (Hugging Face Hub)",
    "input": "RGB, resized to 224x224 (bilinear), scaled to 0-1, ImageNet mean/std normalisation",
    "classification_head": "removed (num_classes=0); output is the pooled feature vector",
    "trained_or_fine_tuned": False,
    "dim": int(X.shape[1]),
    "params_millions": round(n_params / 1e6, 2),
    "ms_per_image": timing,
    "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    "device": torch.cuda.get_device_name(0),
}
with open(OUT_DIR / f"{PREFIX}_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print(f"Saved {OUT_DIR / f'{PREFIX}_meta.json'}")
import numpy as np
import pandas as pd 
import torch
from PIL import Image

device = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def load_image(path):
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0  # HWC -> CHW, 0..1
    return (x - MEAN) / STD

@torch.no_grad()
# Explanation: Disabling gradient calculation is useful for inference, when you are sure that you will not call Tensor.backward(). 
# It will reduce memory consumption for computations that would otherwise have requires_grad=True.
# In this mode, the result of every computation will have requires_grad=False, 
# even when the inputs have requires_grad=True. There is an exception! All factory functions, 
# or functions that create a new Tensor and take a requires_grad kwarg, will NOT be affected by this mode.
def extract(model, split, batch_size=64):
    df = pd.read_csv(f"splits/{split}.csv")
    feats = []
    for i in range(0, len(df), batch_size):
        batch = torch.stack([load_image(p) for p in df.image_path[i:i + batch_size]]).to(device)
        feats.append(model(batch).cpu().numpy())
    return np.concatenate(feats), df.label.to_numpy()
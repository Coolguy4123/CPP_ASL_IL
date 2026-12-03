"""
Runs a frozen ImageNet ResNet18 over every image once and saves one 512-d vector per image.
The images themselves are only read, never changed.

  python features.py
  -> data/rgb_features.npy, data/thermal_features.npy   (one row per row of IL_ready.csv)
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

CSV = "data/IL_ready.csv"
BATCH = 64

device = "mps" if torch.backends.mps.is_available() else "cpu"

# ResNet18 without its classification layer -> 512-d vector after global average pooling
net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
net.fc = torch.nn.Identity()
net = net.eval().to(device)

prep = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@torch.no_grad()
def extract(paths):
    out = []
    for i in range(0, len(paths), BATCH):
        imgs = [prep(Image.open(p).convert("RGB")) for p in paths[i : i + BATCH]]
        out.append(net(torch.stack(imgs).to(device)).cpu().numpy())
        print(f"  {min(i + BATCH, len(paths))}/{len(paths)}", end="\r", flush=True)
    print()
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    for name, col in [("rgb", "rgb_image"), ("thermal", "thermal_image")]:
        print(f"{name}:")
        feats = extract(df[col].tolist())
        np.save(f"data/{name}_features.npy", feats)
        print(f"saved data/{name}_features.npy {feats.shape}")

"""Model construction, inference, checkpoint loading."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(arch: str, pretrained: bool = True) -> torch.nn.Module:
    """ImageNet-pretrained backbone with a single regression output (the DR severity score)."""
    return timm.create_model(arch, pretrained=pretrained, num_classes=1)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, tta: bool = False):
    model.eval()
    scores, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            s = model(x).float().squeeze(1)
            if tta:
                s = (s + model(x.flip(-1)).float().squeeze(1)) / 2
        scores.append(s.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels).astype(int)


def load_checkpoint(run_dir: str | Path, device: torch.device):
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["args"]["arch"], pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt

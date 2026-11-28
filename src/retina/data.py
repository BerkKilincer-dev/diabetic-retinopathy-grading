"""EyePACS fundus photos: download, fundus cropping, patient-level split, dataset."""
from __future__ import annotations

import argparse
import io
import os
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

HF_REPO = "youssefedweqd/Diabetic_Retinopathy_Detection"
HF_FILES = [
    "data/train-00000-of-00003.parquet",
    "data/train-00001-of-00003.parquet",
    "data/train-00002-of-00003.parquet",
    "data/validation-00000-of-00001.parquet",
    "data/test-00000-of-00001.parquet",
]
GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
REFERABLE = 2  # grade >= 2 (moderate or worse) is "referable DR" in screening programs
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def download(root: str | Path = "data", files: list[str] = HF_FILES) -> Path:
    raw = Path(root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in files:
        dst = raw / Path(f).name
        if dst.exists():
            continue
        print(f"Downloading {f} ...", flush=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{f}", tmp)
        tmp.rename(dst)
    return raw


def crop_fundus(img: Image.Image, size: int) -> Image.Image:
    """Crop the black border around the retina, pad to a square and resize."""
    arr = np.asarray(img.convert("RGB"))
    mask = arr.mean(-1) > 10
    if mask.any():
        rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
        arr = arr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    h, w = arr.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side, 3), np.uint8)
    canvas[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = arr
    return Image.fromarray(canvas).resize((size, size), Image.BICUBIC)


def _process(args):
    data, name, out_dir, size = args
    crop_fundus(Image.open(io.BytesIO(data)), size).save(Path(out_dir) / name, quality=95)


def prepare(root: str | Path = "data", size: int = 384, files: list[str] = HF_FILES) -> pd.DataFrame:
    """Download parquet shards, write cropped JPEGs to ``root/images_<size>`` and return the index."""
    import pyarrow.parquet as pq

    root = Path(root)
    index_path = root / f"index_{size}.csv"
    if index_path.exists():
        return pd.read_csv(index_path)
    raw = download(root, files)
    out_dir = root / f"images_{size}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for f in files:
            pf = pq.ParquetFile(raw / Path(f).name)
            print(f"Preprocessing {Path(f).name} ({pf.metadata.num_rows} images) ...", flush=True)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
                images, labels = batch.column("image").to_pylist(), batch.column("label").to_pylist()
                jobs = []
                for img, label in zip(images, labels):
                    name = Path(img["path"]).stem + ".jpg"
                    patient, eye = Path(img["path"]).stem.rsplit("_", 1)
                    rows.append({"file": name, "grade": int(label), "patient": patient, "eye": eye})
                    jobs.append((img["bytes"], name, str(out_dir), size))
                list(pool.map(_process, jobs, chunksize=16))
    df = pd.DataFrame(rows).drop_duplicates("file").reset_index(drop=True)
    df.to_csv(index_path, index=False)
    return df


def split_patients(df: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.2, seed: int = 42) -> dict:
    """Both eyes of a patient always land in the same split (left/right eyes are strongly correlated)."""
    patients = np.array(sorted(df["patient"].astype(str).unique()))
    np.random.default_rng(seed).shuffle(patients)
    n_test, n_val = round(len(patients) * test_frac), round(len(patients) * val_frac)
    groups = {
        "test": set(patients[:n_test]),
        "val": set(patients[n_test : n_test + n_val]),
        "train": set(patients[n_test + n_val :]),
    }
    pid = df["patient"].astype(str)
    return {k: df[pid.isin(v)].reset_index(drop=True) for k, v in groups.items()}


def load_splits(data_root: str | Path = "data", size: int = 384, seed: int = 42, limit: int | None = None) -> dict:
    df = prepare(data_root, size)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=seed)
    return split_patients(df, seed=seed)


def build_transforms(size: int, train: bool):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((size, size)), *norm])
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            *norm,
        ]
    )


class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: str | Path, size: int, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.tf = build_transforms(size, train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.image_dir / row["file"]).convert("RGB")
        return self.tf(img), torch.tensor(float(row["grade"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download EyePACS from Hugging Face and preprocess fundus images.")
    p.add_argument("--root", default="data")
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()
    s = load_splits(args.root, args.size)
    for k, v in s.items():
        dist = v["grade"].value_counts().sort_index().tolist()
        print(f"{k:5s}: {v['patient'].nunique():5d} patients, {len(v):5d} images, grades 0-4: {dist}")

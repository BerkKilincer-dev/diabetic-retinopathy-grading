"""Fine-tune an ImageNet CNN to grade diabetic retinopathy (0-4) as a regression problem.

    python -m retina.train --data-root data --out runs/effnet
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .data import FundusDataset, load_splits
from .metrics import qwk, to_grades
from .utils import build_model, get_device, predict, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="runs/effnet")
    p.add_argument("--arch", default="efficientnet_b2", help="any timm model name")
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="debug: use a random subset of N images")
    return p.parse_args(argv)


def plot_history(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [h["train_loss"] for h in history])
    a1.set(xlabel="epoch", ylabel="Smooth L1 loss", title="Training loss")
    a2.plot(ep, [h["val_qwk"] for h in history], color="tab:green")
    a2.set(xlabel="epoch", ylabel="quadratic weighted kappa", title="Validation QWK")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    s = load_splits(args.data_root, args.img_size, args.seed, args.limit)
    image_dir = Path(args.data_root) / f"images_{args.img_size}"
    for k, v in s.items():
        print(f"{k:5s}: {v['patient'].nunique()} patients, {len(v)} images")

    train_loader = DataLoader(
        FundusDataset(s["train"], image_dir, args.img_size, train=True), batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        FundusDataset(s["val"], image_dir, args.img_size), batch_size=64, num_workers=args.num_workers, pin_memory=True
    )

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    print(f"{args.arch}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warmup = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps))
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.SmoothL1Loss()

    history, best = [], -2.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(x).squeeze(1)
            loss = loss_fn(pred.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        train_loss = running / len(train_loader)

        scores, labels = predict(model, val_loader, device)
        val_qwk = qwk(labels, to_grades(scores))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_qwk": val_qwk})
        flag = ""
        if epoch == 1 or val_qwk > best:
            best, flag = val_qwk, "  *best*"
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_qwk": val_qwk, "args": vars(args)},
                       out / "best.pt")
        print(f"epoch {epoch:3d}/{args.epochs} | loss {train_loss:.4f} | val QWK {val_qwk:.4f} "
              f"| {time.time() - t0:.0f}s{flag}", flush=True)

    (out / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, out / "figures" / "training_curves.png")
    print(f"Best validation QWK: {best:.4f}  ->  {out / 'best.pt'}")


if __name__ == "__main__":
    main()

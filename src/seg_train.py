# src/seg_train.py
"""Train U-Net/ResNet34 on TRAIN, early-stop on VAL loss. TEST is never used.
Run:  python src/seg_train.py --run-name baseline --lr 3e-4 --epochs 30 --patience 5 --batch-size 16"""
import argparse, json, random, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from seg_data import PetSegDataset, REPO
from seg_model import build_model, save_checkpoint

SEED = 42
device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total = 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)          # logits [B,3,H,W] vs mask [B,H,W]; no softmax needed
            if training:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(x)
    return total / len(loader.dataset)


def train(run_name="baseline", lr=3e-4, epochs=30, batch_size=16, patience=5, num_workers=2):
    set_seed()
    out = REPO / "results/segmentation" / run_name
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(PetSegDataset("train", augment=True), batch_size,
                                               shuffle=True, num_workers=num_workers, generator=g)
    val_loader = torch.utils.data.DataLoader(PetSegDataset("val"), batch_size,
                                             shuffle=False, num_workers=num_workers)
    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    config = {"run_name": run_name, "lr": lr, "epochs": epochs, "batch_size": batch_size,
              "patience": patience, "seed": SEED, "encoder": "resnet34", "weights": "imagenet",
              "optimizer": "Adam", "loss": "CrossEntropyLoss", "augmentation": "horizontal flip (train only)",
              "image_size": 256, "classes": ["pet", "background", "border"],
              "train_size": len(train_loader.dataset), "val_size": len(val_loader.dataset),
              "params": n_params, "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    print(f"{run_name}: {n_params/1e6:.1f}M params on {device}")

    hist = {"train_loss": [], "val_loss": [], "epoch_time_s": []}
    best, best_epoch, bad, stopped_early = float("inf"), 0, 0, False
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, loss_fn, optimizer)
        va = run_epoch(model, val_loader, loss_fn)
        hist["train_loss"].append(tr); hist["val_loss"].append(va); hist["epoch_time_s"].append(time.time() - t0)
        print(f"epoch {epoch:02d}  train {tr:.4f}  val {va:.4f}  ({hist['epoch_time_s'][-1]:.0f}s)")
        if va < best:                                      # best checkpoint = lowest VAL loss
            best, best_epoch, bad = va, epoch, 0
            save_checkpoint(out / "best_model.pt", model, epoch, va, config)
        else:
            bad += 1
            if bad >= patience:
                stopped_early = True
                print(f"early stopping at epoch {epoch}; best epoch {best_epoch}")
                break
    train_time = time.time() - start

    plt.figure(figsize=(5.5, 3.8))
    plt.plot(range(1, len(hist["train_loss"]) + 1), hist["train_loss"], label="train")
    plt.plot(range(1, len(hist["val_loss"]) + 1), hist["val_loss"], label="VAL")
    plt.axvline(best_epoch, ls="--", c="gray", label=f"best epoch {best_epoch}")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.legend(); plt.grid(alpha=.3)
    plt.title(f"{run_name} (lr={lr})"); plt.tight_layout()
    plt.savefig(out / "loss_curves.png", dpi=150); plt.close()

    result = {"config": config, "best_epoch": best_epoch, "best_val_loss": best,
              "epochs_run": len(hist["train_loss"]), "stopped_early": stopped_early,
              "train_time_s": train_time, "history": hist,
              "checkpoint": str(out / "best_model.pt")}
    json.dump(result, open(out / "history.json", "w"), indent=2)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=5)
    a, unknown = ap.parse_known_args()
    train(a.run_name, a.lr, a.epochs, a.batch_size, a.patience)

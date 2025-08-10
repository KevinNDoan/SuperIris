from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, random_split

from .data import StampTripletDataset
from .model import SimpleTripletCNN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    manifest: str
    outdir: str
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    num_workers: int
    val_fraction: float


def make_dataloaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    dataset = StampTripletDataset(cfg.manifest, image_size=64)
    n = len(dataset)
    if n < 2:
        # Use the same single sample for both train and val to allow smoke tests
        train_ds, val_ds = dataset, dataset
    else:
        val_size = max(1, int(n * cfg.val_fraction))
        train_size = n - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    return train_loader, val_loader


def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    running_loss = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    losses = 0.0
    y_true = []
    y_prob = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.sigmoid(logits).squeeze(1).detach().cpu().numpy()
        y_prob.append(probs)
        y_true.append(y.squeeze(1).detach().cpu().numpy())
        losses += loss.item() * x.size(0)
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    try:
        ap = average_precision_score(y_true, y_prob)
    except Exception:
        ap = float("nan")
    return losses / len(loader.dataset), auc, ap


def main():
    parser = argparse.ArgumentParser(description="Train CNN on ZTF cutout triplets")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.outdir, exist_ok=True)

    global cv_cfg
    cv_cfg = TrainConfig(
        manifest=args.manifest,
        outdir=args.outdir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
    )

    train_loader, val_loader = make_dataloaders(cv_cfg)
    model = SimpleTripletCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cv_cfg.lr, weight_decay=cv_cfg.weight_decay)

    best_ap = -1.0
    best_path = os.path.join(cv_cfg.outdir, "best.pt")

    for epoch in range(cv_cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, device, optimizer, criterion)
        val_loss, val_auc, val_ap = evaluate(model, val_loader, device, criterion)
        print(f"epoch {epoch+1:03d} | train_loss {train_loss:.4f} val_loss {val_loss:.4f} AUC {val_auc:.4f} AP {val_ap:.4f}")

        if val_ap > best_ap:
            best_ap = val_ap
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "val_ap": val_ap,
                "val_auc": val_auc,
            }, best_path)

    print(f"Best AP: {best_ap:.4f}. Saved to {best_path}")


if __name__ == "__main__":
    main()


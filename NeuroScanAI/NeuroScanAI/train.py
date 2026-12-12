"""Train the classifier:  python train.py --data data"""
import argparse
import os

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from model import CHECKPOINT, build_model, eval_tf, train_tf


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = os.path.join(args.data, "Training")
    train_full = datasets.ImageFolder(folder, transform=train_tf)
    val_full = datasets.ImageFolder(folder, transform=eval_tf)
    train_idx, val_idx = train_test_split(
        range(len(train_full)), test_size=0.15,
        stratify=train_full.targets, random_state=42)

    train_dl = DataLoader(Subset(train_full, train_idx), args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(Subset(val_full, val_idx), args.batch, num_workers=2)

    model = build_model(len(train_full.classes), pretrained=True).to(device)
    loss_fn = nn.CrossEntropyLoss()

    # Stage 1: train only the new head for 3 epochs, then fine-tune everything.
    for param in model.features.parameters():
        param.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3)

    best = 0.0
    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
    for epoch in range(args.epochs):
        if epoch == 3:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        print(f"epoch {epoch+1}: train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": train_full.classes}, CHECKPOINT)
            print("  saved best model")


if __name__ == "__main__":
    main()

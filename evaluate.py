"""Test-set metrics and confusion matrix:  python evaluate.py --data data"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from torch.utils.data import DataLoader
from torchvision import datasets

from model import eval_tf, load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(device=device)
    ds = datasets.ImageFolder(os.path.join(args.data, "Testing"), transform=eval_tf)
    assert ds.classes == classes, "Test folders do not match the training classes"

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, 32):
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()

    print(classification_report(y_true, y_pred, target_names=classes, digits=4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes, cmap="Blues")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()

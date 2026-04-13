from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from data_utils import SignatureCSVDataset
from model import SiameseSignatureNet


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    with torch.no_grad():
        for image_a, image_b, labels in loader:
            image_a = image_a.to(device)
            image_b = image_b.to(device)
            labels = labels.to(device)

            logits, _ = model(image_a, image_b)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

            predictions = (torch.sigmoid(logits) >= 0.5).float()
            total_correct += (predictions == labels).sum().item()
            total_items += labels.numel()

    return total_loss / max(total_items, 1), total_correct / max(total_items, 1)


def train(args: argparse.Namespace) -> None:
    dataset_root = Path(args.dataset_root).resolve()
    train_csv = dataset_root / "train_data.csv"
    test_csv = dataset_root / "test_data.csv"
    train_root = dataset_root / "train"
    test_root = dataset_root / "test"
    output_model = Path(args.output).resolve()
    output_model.parent.mkdir(parents=True, exist_ok=True)

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError("train_data.csv or test_data.csv is missing in the dataset root.")
    if not train_root.exists() or not test_root.exists():
        raise FileNotFoundError("train/ or test/ folder is missing in the dataset root.")

    train_dataset = SignatureCSVDataset(train_csv, train_root, image_size=(args.height, args.width))
    test_dataset = SignatureCSVDataset(test_csv, test_root, image_size=(args.height, args.width))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseSignatureNet(embedding_dim=args.embedding_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)

    best_test_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for image_a, image_b, labels in train_loader:
            image_a = image_a.to(device)
            image_b = image_b.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits, _ = model(image_a, image_b)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            predictions = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (predictions == labels).sum().item()
            train_total += labels.numel()

        epoch_train_loss = train_loss / max(train_total, 1)
        epoch_train_acc = train_correct / max(train_total, 1)
        epoch_test_loss, epoch_test_acc = evaluate(model, test_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_train_loss,
                "train_accuracy": epoch_train_acc,
                "test_loss": epoch_test_loss,
                "test_accuracy": epoch_test_acc,
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={epoch_train_loss:.4f} train_acc={epoch_train_acc:.4f} | "
            f"test_loss={epoch_test_loss:.4f} test_acc={epoch_test_acc:.4f}"
        )

        if epoch_test_loss < best_test_loss:
            best_test_loss = epoch_test_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "embedding_dim": args.embedding_dim,
                    "image_height": args.height,
                    "image_width": args.width,
                    "best_test_loss": best_test_loss,
                    "history": history,
                    "dataset_root": str(dataset_root),
                },
                output_model,
            )

    metrics_path = output_model.with_suffix(".json")
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best model to: {output_model}")
    print(f"Saved training history to: {metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Siamese CNN for signature verification.")
    parser.add_argument("--dataset-root", default="data/sign_data", help="Folder containing train/, test/, train_data.csv, and test_data.csv")
    parser.add_argument("--output", default="models/siamese_signature_model.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--height", type=int, default=155)
    parser.add_argument("--width", type=int, default=220)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from data.dataloader import create_dataloaders
from models.cnn_model import CNNHybridDetector, ModelManager
from utils.metrics import binary_classification_metrics, format_metrics


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    epoch_loss = 0.0
    y_true_all = []
    y_prob_all = []

    for images, freq_feats, labels, _ in loader:
        images = images.to(device)
        freq_feats = freq_feats.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(images, freq_feats)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epoch_loss += loss.item() * images.size(0)
        y_true_all.extend(labels.detach().cpu().numpy().reshape(-1).astype(np.int64))
        y_prob_all.extend(probs.detach().cpu().numpy().reshape(-1))

    avg_loss = epoch_loss / len(loader.dataset)
    metrics = binary_classification_metrics(np.array(y_true_all), np.array(y_prob_all))
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="Train hybrid PyTorch deepfake detector")
    parser.add_argument("--dataset_root", type=str, default="dataset", help="Path containing train/ and val/")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--max_samples_per_class", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, class_to_idx = create_dataloaders(
        dataset_root=args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples_per_class=args.max_samples_per_class,
    )

    print(
        f"Train samples: {len(train_loader.dataset)} | "
        f"Val samples: {len(val_loader.dataset)}"
    )

    model = CNNHybridDetector(backbone=args.backbone, pretrained=True, freq_dim=16)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_f1 = -1.0
    save_path = os.path.join(args.model_dir, ModelManager.DEFAULT_MODEL_NAME)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)

        print("=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(format_metrics(train_metrics))
        print(f"Val Loss: {val_loss:.4f}")
        print(format_metrics(val_metrics))

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            ModelManager.save_checkpoint(
                model=model,
                save_path=save_path,
                class_to_idx=class_to_idx,
                backbone=args.backbone,
                freq_dim=16,
                epoch=epoch,
                val_f1=best_f1,
            )
            print(f"Saved best checkpoint: {save_path} (val_f1={best_f1:.4f})")

    print("Training complete.")


if __name__ == "__main__":
    main()

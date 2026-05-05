import argparse
import numpy as np
import torch
import torch.nn as nn

from data.dataloader import create_dataloaders
from models.cnn_model import ModelManager
from utils.metrics import binary_classification_metrics, format_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate hybrid deepfake detector")
    parser.add_argument("--dataset_root", type=str, default="dataset")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--model_path", type=str, default="models/deepfake_cnn_hybrid.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = ModelManager.load_checkpoint(args.model_path, device=device)

    _, val_loader, _ = create_dataloaders(
        dataset_root=args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    criterion = nn.BCEWithLogitsLoss()
    model.eval()

    val_loss = 0.0
    y_true_all = []
    y_prob_all = []

    with torch.no_grad():
        for images, freq_feats, labels, _ in val_loader:
            images = images.to(device)
            freq_feats = freq_feats.to(device)
            labels = labels.to(device)

            logits = model(images, freq_feats)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

            val_loss += loss.item() * images.size(0)
            y_true_all.extend(labels.detach().cpu().numpy().reshape(-1).astype(np.int64))
            y_prob_all.extend(probs.detach().cpu().numpy().reshape(-1))

    avg_val_loss = val_loss / len(val_loader.dataset)
    metrics = binary_classification_metrics(np.array(y_true_all), np.array(y_prob_all))

    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()

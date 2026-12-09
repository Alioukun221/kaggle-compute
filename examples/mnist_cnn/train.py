"""Multi-file PyTorch example executed directly on Kaggle's remote GPU compute."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from src.model import HAS_TORCH


def train_with_pytorch(epochs: int, lr: float, batch_size: int) -> dict:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from src.model import SimpleCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Active PyTorch device: {device}")
    if device.type == "cuda":
        print(f"[Train] GPU device: {torch.cuda.get_device_name(0)}")

    torch.manual_seed(42)
    x_train = torch.randn(256, 1, 28, 28)
    y_train = torch.randint(0, 10, (256,))
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)

    model = SimpleCNN(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bx.size(0)
            correct += (logits.argmax(dim=1) == by).sum().item()
            total += bx.size(0)

        avg_loss = total_loss / total
        acc = correct / total
        dt = time.time() - t0
        print(f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | acc={acc:.3f} | {dt:.2f}s")
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "acc": round(acc, 4)})

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
    return {"framework": "pytorch", "device": str(device), "history": history}


def train_fallback_simulation(epochs: int, lr: float) -> dict:
    print("[Train] Local smoke-test simulation OK — PyTorch will run on Kaggle GPU.")
    history = []
    loss = 1.60
    for epoch in range(1, epochs + 1):
        loss = max(0.04, loss * (0.68 - min(lr, 0.05)))
        acc = min(0.99, 1.0 - loss / 1.8)
        print(f"Epoch {epoch}/{epochs} | loss={loss:.4f} | acc={acc:.3f}")
        history.append({"epoch": epoch, "loss": round(loss, 4), "acc": round(acc, 4)})

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    (ckpt_dir / "model_placeholder.txt").write_text("Local smoke test OK\n", encoding="utf-8")
    return {"framework": "local-simulation", "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if HAS_TORCH:
        summary = train_with_pytorch(args.epochs, args.lr, args.batch_size)
    else:
        summary = train_fallback_simulation(args.epochs, args.lr)

    Path("metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[Train] Saved metrics to metrics.json")


if __name__ == "__main__":
    main()

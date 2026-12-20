from __future__ import annotations

import torch.nn as nn
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
import dataset

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()


        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )


        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

class AlexNetMini(nn.Module):

    def __init__(self):
        super().__init__()


        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )


        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

class VGGNetMini(nn.Module):

    def __init__(self):
        super().__init__()


        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )


        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 5

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 1e-3

MEAN, STD = 0.1307, 0.3081

def build_loaders(train: dict, test: dict, batch_size: int, seed: int):
    transform = transforms.Normalize((MEAN,), (STD,))

    def to_tensor(data: dict):
        x = torch.from_numpy(np.ascontiguousarray(data["images"], dtype=np.float32))
        y = torch.from_numpy(data["labels"].astype(np.int64))
        return transform(x), y

    x_tr, y_tr = to_tensor(train)
    x_te, y_te = to_tensor(test)
    tr_ds = TensorDataset(x_tr, y_tr)
    te_ds = TensorDataset(x_te, y_te)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(te_ds, batch_size=128, shuffle=False)
    return train_loader, test_loader

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        pred = model(images).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total

def train_one_model(name: str, model: nn.Module, train_loader: DataLoader,
                    test_loader: DataLoader, device: torch.device,
                    epochs: int, lr: float):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)


            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        avg_loss = total_loss / total
        acc = 100.0 * correct / total
        losses.append(avg_loss)
        print(f"[{name}] Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={acc:.2f}%")
    test_acc, ms = evaluate(model, test_loader, device)
    params = count_parameters(model)
    print(f"[{name}] 测试准确率={test_acc:.2f}%  参数量={params}  "
          f"单样本推理时延={ms:.4f} ms")
    return {"model": name, "test_accuracy": test_acc, "parameters": params,
            "ms_per_sample": ms, "losses": losses}

def main():
    ap = argparse.ArgumentParser(description="经典 CNN 图像分类架构对比基准评测")
    ap.add_argument("--train-size", type=int, default=dataset.DEFAULT_TRAIN_SIZE)
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: train={args.train_size} test={args.test_size} seed={args.seed} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.lr}")
    print(f"使用设备: {device}")

    train, test = dataset.load_benchmark(args.train_size, args.test_size, args.seed)
    train_loader, test_loader = build_loaders(train, test, args.batch_size, args.seed)

    models = {
        "LeNet": LeNet(),
        "AlexNetMini": AlexNetMini(),
        "VGGNetMini": VGGNetMini(),
    }

    results = []
    histories = {}
    for name, model in models.items():
        r = train_one_model(name, model, train_loader, test_loader, device,
                            args.epochs, args.lr)
        histories[name] = r.pop("losses")
        results.append(r)


    for r in results:
        p_million = r["parameters"] / 1e6
        r["efficiency_index"] = r["test_accuracy"] / (p_million * r["ms_per_sample"])


    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for _name, _model in models.items():
        torch.save(_model.state_dict(), RESULT_DIR / f"{_name}.pth")
    json_path = RESULT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "cnn_comparison_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=["model", "parameters",
                                               "test_accuracy", "ms_per_sample",
                                               "efficiency_index"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})


    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for name, losses in histories.items():
            plt.plot(range(1, args.epochs + 1), losses, marker="o", label=name)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("CNN Training Loss Comparison")
        plt.xticks(range(1, args.epochs + 1))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "cnn_loss_comparison.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    header = f"{'模型':<14}{'参数量':>12}{'准确率%':>10}{'时延ms':>12}{'效率指数':>12}"
    print(header)
    print("-" * 68)
    for r in results:
        print(f"{r['model']:<14}{r['parameters']:>12,}{r['test_accuracy']:>10.2f}"
              f"{r['ms_per_sample']:>12.4f}{r['efficiency_index']:>12.2f}")
    print("-" * 68)
    best = max(results, key=lambda r: r["test_accuracy"])
    print(f"最高测试准确率: {best['model']} = {best['test_accuracy']:.2f}%")
    print(f"结果已保存: {json_path}  /  {csv_path}")

if __name__ == "__main__":
    main()

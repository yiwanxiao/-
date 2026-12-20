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
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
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
        x = self.features(x)
        x = self.classifier(x)
        return x

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 10

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

MEAN, STD = 0.1307, 0.3081

NUM_CLASSES = 10

def build_tensors(data: dict):
    x = torch.from_numpy(np.ascontiguousarray(data["images"], dtype=np.float32))
    y = torch.from_numpy(data["labels"].astype(np.int64))
    return x, y

def make_augment_transform():


    return transforms.Compose([
        transforms.RandomAffine(
            degrees=10,
            translate=(0.1, 0.1),
            scale=(0.90, 1.10),
        ),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])

def make_test_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    class_correct = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_total = np.zeros(NUM_CLASSES, dtype=np.int64)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        labels_cpu = labels.cpu().numpy()
        preds_cpu = preds.cpu().numpy()
        for t, p in zip(labels_cpu, preds_cpu):
            class_total[t] += 1
            if t == p:
                class_correct[t] += 1
            cm[t, p] += 1
    elapsed = time.perf_counter() - start

    overall = 100.0 * correct / total
    class_acc = {i: (100.0 * class_correct[i] / class_total[i] if class_total[i] else 0.0)
                 for i in range(NUM_CLASSES)}
    return overall, class_acc, cm, elapsed * 1000.0 / total

def train_one(name: str, model: nn.Module, train_loader: DataLoader,
              device: torch.device, epochs: int, lr: float):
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
    return losses

def main():
    ap = argparse.ArgumentParser(description="数据增强对比基准评测")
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
    x_tr, y_tr = build_tensors(train)
    x_te, y_te = build_tensors(test)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


    test_ds = TensorDataset(x_te.sub(MEAN).div(STD), y_te)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)


    print("\n===== 训练基线模型（无数据增强）=====")
    base_ds = TensorDataset(x_tr.sub(MEAN).div(STD), y_tr)
    g = torch.Generator().manual_seed(args.seed)
    base_loader = DataLoader(base_ds, batch_size=args.batch_size, shuffle=True, generator=g)
    base_model = LeNet()
    base_losses = train_one("baseline", base_model, base_loader, device,
                            args.epochs, args.lr)
    torch.save(base_model.state_dict(), RESULT_DIR / "baseline_model.pth")
    print(f"[baseline] 模型已保存: {RESULT_DIR / 'baseline_model.pth'}")


    print("\n===== 训练数据增强模型 =====")

    from PIL import Image

    def pil_transform(x_np: np.ndarray, tfm):
        imgs = [Image.fromarray((img[0] * 255.0).astype(np.uint8), mode="L")
                for img in x_np]
        tensors = [tfm(img) for img in imgs]
        return torch.stack(tensors)

    aug_tfm = make_augment_transform()
    aug_x = pil_transform(x_tr.numpy(), aug_tfm)
    aug_ds = TensorDataset(aug_x, y_tr)
    g2 = torch.Generator().manual_seed(args.seed)
    aug_loader = DataLoader(aug_ds, batch_size=args.batch_size, shuffle=True, generator=g2)
    aug_model = LeNet()
    aug_losses = train_one("augmented", aug_model, aug_loader, device,
                           args.epochs, args.lr)
    torch.save(aug_model.state_dict(), RESULT_DIR / "augmented_model.pth")
    print(f"[augmented] 模型已保存: {RESULT_DIR / 'augmented_model.pth'}")


    print("\n===== 公平评测（同一份未增强测试集）=====")
    base_acc, base_cls, base_cm, base_ms = evaluate(base_model, test_loader, device)
    aug_acc, aug_cls, aug_cm, aug_ms = evaluate(aug_model, test_loader, device)
    diff = aug_acc - base_acc

    params = count_parameters(base_model)


    import csv
    with open(RESULT_DIR / "augmented_loss_history.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss"])
        for e, l in enumerate(aug_losses, start=1):
            w.writerow([e, f"{l:.6f}"])


    rows = [
        {"model": "baseline", "class": "overall", "accuracy": base_acc},
        {"model": "augmented", "class": "overall", "accuracy": aug_acc},
    ]
    for i in range(NUM_CLASSES):
        rows.append({"model": "baseline", "class": str(i), "accuracy": base_cls[i]})
        rows.append({"model": "augmented", "class": str(i), "accuracy": aug_cls[i]})
    with open(RESULT_DIR / "comparison_test_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "class", "accuracy"])
        w.writeheader()
        w.writerows(rows)

    results = {
        "model": "LeNet",
        "train_size": args.train_size, "test_size": args.test_size,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "parameters": params,
        "baseline": {"test_accuracy": base_acc, "class_accuracies": base_cls,
                     "ms_per_sample": base_ms,
                     "loss_history": base_losses, "confusion_matrix": base_cm.tolist()},
        "augmented": {"test_accuracy": aug_acc, "class_accuracies": aug_cls,
                      "ms_per_sample": aug_ms,
                      "loss_history": aug_losses, "confusion_matrix": aug_cm.tolist()},
        "accuracy_difference": diff,
    }
    with open(RESULT_DIR / "data_augmentation_results.json", "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(RESULT_DIR / "data_augmentation_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "baseline", "augmented"])
        w.writerow(["test_accuracy", f"{base_acc:.2f}", f"{aug_acc:.2f}"])
        w.writerow(["parameters", params, params])
        w.writerow(["ms_per_sample", f"{base_ms:.4f}", f"{aug_ms:.4f}"])
        for i in range(NUM_CLASSES):
            w.writerow([f"class_{i}_accuracy", f"{base_cls[i]:.2f}", f"{aug_cls[i]:.2f}"])


    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), aug_losses, marker="o")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("LeNet Training Loss with Data Augmentation")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "augmented_loss_curve.png", dpi=150)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), base_losses, marker="o",
                 label="Baseline (no augmentation)")
        plt.plot(range(1, args.epochs + 1), aug_losses, marker="s",
                 label="Augmented (RandomAffine)")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("LeNet Training Loss Comparison")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "comparison_loss_curve.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    print("\n" + "=" * 66)
    print("数据增强对比基准评测报告（Benchmark Results）")
    print("=" * 66)
    print(f"模型结构    : LeNet（参数量 {params:,}，两模型相同）")
    print(f"基线模型    : 测试准确率 {base_acc:.2f}%   时延 {base_ms:.4f} ms/样本")
    print(f"增强模型    : 测试准确率 {aug_acc:.2f}%   时延 {aug_ms:.4f} ms/样本")
    print(f"准确率差值  : {diff:+.2f} 个百分点")
    print("\n各类别准确率（基线 vs 增强）:")
    for i in range(NUM_CLASSES):
        print(f"  数字 {i}: {base_cls[i]:6.2f}%  vs  {aug_cls[i]:6.2f}%")
    print("\n基线模型混淆矩阵（行=真实，列=预测）:")
    print(base_cm)
    print("\n增强模型混淆矩阵（行=真实，列=预测）:")
    print(aug_cm)
    print("-" * 66)
    if diff > 0:
        print("结论：数据增强模型的测试准确率更高。")
    elif diff < 0:
        print("结论：本次实验中数据增强模型准确率略低，应结合增强强度、训练难度与随机因素分析。")
    else:
        print("结论：两个模型测试准确率相同。")
    print(f"结果已保存: {RESULT_DIR}")

if __name__ == "__main__":
    main()

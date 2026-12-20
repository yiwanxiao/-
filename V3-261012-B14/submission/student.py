from __future__ import annotations

import torch.nn as nn
import argparse
import glob
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import dataset

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

LOG_DIR = BASE_DIR / "runs" / "mnist_tensorboard"

MODEL_PATH = RESULT_DIR / "mnist_cnn.pth"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 10

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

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
    test_loader = DataLoader(te_ds, batch_size=256, shuffle=False)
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

def main():
    ap = argparse.ArgumentParser(description="PyTorch 训练流程与 TensorBoard 基准评测")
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

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


    writer = SummaryWriter(str(LOG_DIR))


    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    writer.add_graph(model, dummy_input)

    loss_history = []
    acc_history = []
    for epoch in range(1, args.epochs + 1):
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
        train_acc = 100.0 * correct / total

        test_acc, _ = evaluate(model, test_loader, device)
        loss_history.append(avg_loss)
        acc_history.append(test_acc)
        print(f"Epoch {epoch}/{args.epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={train_acc:.2f}%  TestAcc={test_acc:.2f}%")


        writer.add_scalar("Train/Loss", avg_loss, epoch)
        writer.add_scalar("Test/Accuracy", test_acc, epoch)
        for name, param in model.named_parameters():
            writer.add_histogram(name, param, epoch)


        sample_batch = next(iter(train_loader))
        writer.add_images("MNIST/Samples", sample_batch[0][:16], epoch)


    torch.save(model.state_dict(), MODEL_PATH)
    writer.close()
    print(f"[test] 模型已保存: {MODEL_PATH}")
    print(f"[test] TensorBoard 日志已保存: {LOG_DIR}")


    params = count_parameters(model)
    test_acc, ms = evaluate(model, test_loader, device)


    event_files = glob.glob(str(LOG_DIR / "events.out.tfevents*"))
    tb_complete = len(event_files) > 0

    results = {
        "model": "CNN",
        "train_size": args.train_size,
        "test_size": args.test_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "test_accuracy": test_acc,
        "parameters": params,
        "ms_per_sample": ms,
        "tensorboard_log_dir": str(LOG_DIR),
        "tensorboard_events_files": len(event_files),
        "tensorboard_log_complete": tb_complete,
        "loss_history": loss_history,
        "acc_history": acc_history,
    }

    json_path = RESULT_DIR / "pytorch_tensorboard_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "pytorch_tensorboard_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer_csv = csv.writer(f)
        writer_csv.writerow(["metric", "value"])
        writer_csv.writerow(["test_accuracy", test_acc])
        writer_csv.writerow(["parameters", params])
        writer_csv.writerow(["ms_per_sample", ms])
        writer_csv.writerow(["tensorboard_log_complete", tb_complete])
        for e, (l, a) in enumerate(zip(loss_history, acc_history), start=1):
            writer_csv.writerow([f"epoch_{e}_loss", l])
            writer_csv.writerow([f"epoch_{e}_test_acc", a])


    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o", label="Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("MNIST CNN Training Loss")
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    print("\n" + "=" * 60)
    print("PyTorch 训练流程与 TensorBoard 基准评测报告（Benchmark Results）")
    print("=" * 60)
    print(f"测试准确率  : {test_acc:.2f}%   （优秀≥97%，良好 95%~97%）")
    print(f"参数量      : {params:,}")
    print(f"推理时延    : {ms:.4f} ms/样本")
    print(f"TensorBoard : 日志目录 {LOG_DIR}，events 文件 {len(event_files)} 个，"
          f"完整性={tb_complete}")
    print(f"模型文件    : {MODEL_PATH}")
    print(f"结果已保存  : {json_path}  /  {csv_path}")
    print("提示: 运行 `tensorboard --logdir runs` 后浏览器访问 http://localhost:6006 "
          "查看训练过程。")

if __name__ == "__main__":
    main()

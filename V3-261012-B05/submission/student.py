from __future__ import annotations

import torch
import torch.nn as nn
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import dataset

SEQ_LEN = 20

INPUT_SIZE = 1

HIDDEN_SIZE = 64

NUM_CLASSES = 2

class RNNClassifier(nn.Module):

    def __init__(self):
        super().__init__()


        self.rnn = nn.RNN(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):


        output, hidden = self.rnn(x)
        return self.fc(hidden[-1])

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 30

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

DEFAULT_GRAD_CLIP = 1.0

SEQ_LEN = dataset.SEQ_LEN

def build_loaders(train: dict, test: dict, batch_size: int, seed: int):
    def to_tensor(data: dict):
        x = torch.from_numpy(np.ascontiguousarray(data["sequences"], dtype=np.float32))
        y = torch.from_numpy(data["labels"].astype(np.int64))
        return x.unsqueeze(-1), y

    x_tr, y_tr = to_tensor(train)
    x_te, y_te = to_tensor(test)
    tr_ds = TensorDataset(x_tr, y_tr)
    te_ds = TensorDataset(x_te, y_te)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    results = []
    start = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for p, t in zip(pred.cpu().tolist(), y.cpu().tolist()):
            results.append({"prediction": int(p), "label": int(t)})
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total, results

def train_one_model(name: str, model: nn.Module, train_loader: DataLoader,
                    test_loader: DataLoader, device: torch.device,
                    epochs: int, lr: float, grad_clip: float = DEFAULT_GRAD_CLIP):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)


            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)
        avg_loss = total_loss / total
        acc = 100.0 * correct / total
        losses.append(avg_loss)
        print(f"[{name}] Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={acc:.2f}%")
    test_acc, ms, pred_results = evaluate(model, test_loader, device)
    params = count_parameters(model)
    print(f"[{name}] 测试准确率={test_acc:.2f}%  参数量={params}  "
          f"单样本推理时延={ms:.4f} ms")
    return {"model": name, "test_accuracy": test_acc, "parameters": params,
            "ms_per_sample": ms, "losses": losses, "predictions": pred_results}

def main():
    ap = argparse.ArgumentParser(description="基础 RNN 实现基准评测")
    ap.add_argument("--train-size", type=int, default=dataset.DEFAULT_TRAIN_SIZE)
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP,
                    help="梯度裁剪范数（None 表示不裁剪）")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: train={args.train_size} test={args.test_size} seed={args.seed} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"grad_clip={args.grad_clip}")
    print(f"使用设备: {device}")

    train, test = dataset.load_benchmark(args.train_size, args.test_size, args.seed)
    train_loader, test_loader = build_loaders(train, test, args.batch_size, args.seed)

    model = RNNClassifier()
    r = train_one_model("RNNClassifier", model, train_loader, test_loader, device,
                        args.epochs, args.lr, args.grad_clip)
    losses = r.pop("losses")
    predictions = r.pop("predictions")


    p_million = r["parameters"] / 1e6
    r["efficiency_index"] = r["test_accuracy"] / (p_million * r["ms_per_sample"])


    RESULT_DIR.mkdir(parents=True, exist_ok=True)


    torch.save(model.state_dict(), RESULT_DIR / "rnn_model.pth")


    json_path = RESULT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)


    csv_path = RESULT_DIR / "rnn_test_results.csv"
    pd.DataFrame(predictions).to_csv(csv_path, index=False, encoding="utf-8-sig")


    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("RNN Training Loss")
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "rnn_loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    header = f"{'模型':<14}{'参数量':>12}{'准确率%':>10}{'时延ms':>12}{'效率指数':>12}"
    print(header)
    print("-" * 68)
    print(f"{r['model']:<14}{r['parameters']:>12,}{r['test_accuracy']:>10.2f}"
          f"{r['ms_per_sample']:>12.4f}{r['efficiency_index']:>12.2f}")
    print("-" * 68)
    print(f"参考评分线: 优秀>=95%  良好85-95%  合格70-85%")
    print(f"结果已保存: {json_path}  /  {csv_path}  /  rnn_model.pth  /  rnn_loss_curve.png")

if __name__ == "__main__":
    main()

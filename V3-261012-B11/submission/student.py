from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import dataset

class GraphConvolution(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.weight = nn.Parameter(
            torch.FloatTensor(input_dim, output_dim)
        )
        self.bias = nn.Parameter(
            torch.FloatTensor(output_dim)
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):


        support = torch.mm(x, self.weight)
        output = torch.mm(adj, support)
        return output + self.bias

class GCN(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.gc1 = GraphConvolution(input_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, output_dim)

    def forward(self, x, adj):


        x = self.gc1(x, adj)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.gc2(x, adj)
        return x

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 200

DEFAULT_HIDDEN_DIM = 16

DEFAULT_LR = 0.01

DEFAULT_WEIGHT_DECAY = 5e-4

TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.6, 0.2, 0.2

PASS_ACC = 0.75

GOOD_ACC = 0.85

def split_data(num_nodes, seed: int = DEFAULT_SEED):
    torch.manual_seed(seed)

    index = torch.randperm(num_nodes)

    train_size = int(num_nodes * TRAIN_RATIO)
    val_size = int(num_nodes * VAL_RATIO)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[index[:train_size]] = True
    val_mask[index[train_size:train_size + val_size]] = True
    test_mask[index[train_size + val_size:]] = True

    return train_mask, val_mask, test_mask

@torch.no_grad()
def test(model, x, adj, y, mask):
    model.eval()
    output = model(x, adj)
    pred = torch.argmax(output, dim=1)
    correct = (pred[mask] == y[mask]).sum()
    acc = correct.item() / mask.sum().item()
    return acc

def main():
    ap = argparse.ArgumentParser(description="GCN节点分类基准评测")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print("=" * 72)
    print("GCN节点分类实验（Benchmark 评测）")
    print("=" * 72)
    print(f"数据集: Cora citation network  节点: 2708  特征: 1433  类别: 7")
    print(f"划分: {int(TRAIN_RATIO * 100)}%/{int(VAL_RATIO * 100)}%/{int(TEST_RATIO * 100)}% "
          f"(seed={args.seed})")
    print(f"Epochs: {args.epochs}  Hidden: {args.hidden_dim}  "
          f"LR: {args.lr}  WeightDecay: {args.weight_decay}")
    print(f"Device: {device}")
    print("=" * 72)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    x, adj, y = dataset.load_cora()
    train_mask, val_mask, test_mask = split_data(x.shape[0], args.seed)
    print(f"数据加载成功: x={tuple(x.shape)} adj={tuple(adj.shape)} "
          f"y={tuple(y.shape)} 类别数={len(torch.unique(y))}")
    print(f"划分数量: train={int(train_mask.sum())} "
          f"val={int(val_mask.sum())} test={int(test_mask.sum())}")

    x, adj, y = x.to(device), adj.to(device), y.to(device)
    train_mask, val_mask, test_mask = (
        train_mask.to(device), val_mask.to(device), test_mask.to(device)
    )


    model = GCN(x.shape[1], args.hidden_dim, len(torch.unique(y))).to(device)
    params = count_parameters(model)
    print(f"GCN 参数量: {params}（gc1={count_parameters(model.gc1)}, "
          f"gc2={count_parameters(model.gc2)}）")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )


    loss_history = []
    test_acc_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()


        output = model(x, adj)
        loss = F.cross_entropy(output[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

        if epoch % 20 == 0 or epoch == args.epochs:
            acc = test(model, x, adj, y, test_mask)
            test_acc_history.append(acc)
            print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {loss.item():.4f} | "
                  f"Test Acc: {acc:.4f}")


    torch.save(model.state_dict(), output_dir / "gcn_model.pth")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, linewidth=1.5)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("GCN Training Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / "loss_curve.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    model.eval()
    with torch.no_grad():
        warmup = model(x, adj)
        t0 = time.perf_counter()
        for _ in range(10):
            model(x, adj)
        elapsed = (time.perf_counter() - t0) / 10 * 1000.0

    final_test_acc = test(model, x, adj, y, test_mask)
    final_val_acc = test(model, x, adj, y, val_mask)
    final_train_acc = test(model, x, adj, y, train_mask)

    metrics = {
        "test_accuracy": round(final_test_acc, 4),
        "val_accuracy": round(final_val_acc, 4),
        "train_accuracy": round(final_train_acc, 4),
        "parameters": params,
        "inference_ms_per_forward": round(elapsed, 4),
        "final_loss": round(loss_history[-1], 4),
        "min_loss": round(min(loss_history), 4),
        "pass_threshold_75": bool(final_test_acc >= PASS_ACC),
        "good_threshold_85": bool(final_test_acc >= GOOD_ACC),
        "num_nodes": int(x.shape[0]),
        "num_features": int(x.shape[1]),
        "num_classes": int(len(torch.unique(y))),
        "train_nodes": int(train_mask.sum().item()),
        "val_nodes": int(val_mask.sum().item()),
        "test_nodes": int(test_mask.sum().item()),
    }


    report = {
        "experiment": "GCN节点分类",
        "config": {
            "dataset": "Cora",
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "split": [TRAIN_RATIO, VAL_RATIO, TEST_RATIO],
            "seed": args.seed,
            "device": str(device),
        },
        "metrics": metrics,
    }
    json_path = output_dir / "gcn_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_path = output_dir / "gcn_metrics.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])


    print("\n" + "=" * 72)
    print("基准评测报告（Benchmark Results）")
    print("=" * 72)
    print(f"测试节点分类准确率:      {metrics['test_accuracy']:.4f}"
          f"（>=0.75 达标，>=0.85 优秀）")
    print(f"验证节点分类准确率:      {metrics['val_accuracy']:.4f}")
    print(f"训练节点分类准确率:      {metrics['train_accuracy']:.4f}")
    print(f"GCN 参数量:              {metrics['parameters']}")
    print(f"推理时延:                {metrics['inference_ms_per_forward']:.4f} ms/次(整图前向)")
    print(f"最终 Loss:               {metrics['final_loss']:.4f}（最低 {metrics['min_loss']:.4f}）")
    print(f"是否达到 75% 要求:       {metrics['pass_threshold_75']}")
    print(f"是否达到 85% 优秀:       {metrics['good_threshold_85']}")
    print("-" * 72)
    print(f"结果已保存: {output_dir.resolve()}")
    print(f"  gcn_model.pth / loss_curve.png")
    print(f"  {json_path.name} / {csv_path.name}")
    print("=" * 72)

if __name__ == "__main__":
    main()

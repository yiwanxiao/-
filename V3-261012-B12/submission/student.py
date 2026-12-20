from __future__ import annotations

import math
import torch
import torch.nn as nn
from dataset import (
    EMBED_DIM,
    HIDDEN_DIM,
    MAX_LEN,
    NUM_CLASSES,
    NUM_HEADS,
    NUM_LAYERS,
)
import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import dataset
from dataset import NUM_CLASSES

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim

        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size = x.size(0)

        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)


        attention = torch.matmul(Q, K.transpose(-2, -1))
        attention /= math.sqrt(self.head_dim)
        attention = nn.functional.softmax(attention, dim=-1)

        output = torch.matmul(attention, V)


        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.embed_dim)

        return self.out_linear(output)

class TransformerEncoderLayer(nn.Module):

    def __init__(self, embed_dim, num_heads, hidden_dim):
        super().__init__()

        self.attention = MultiHeadAttention(embed_dim, num_heads)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x):
        attn = self.attention(x)
        x = self.norm1(x + attn)

        output = self.ffn(x)
        x = self.norm2(x + output)

        return x

class TransformerEncoder(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()


        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.position_embedding = nn.Embedding(MAX_LEN, EMBED_DIM)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(EMBED_DIM, NUM_HEADS, HIDDEN_DIM)
            for _ in range(NUM_LAYERS)
        ])
        self.classifier = nn.Linear(EMBED_DIM, NUM_CLASSES)

    def forward(self, x):
        batch_size = x.size(0)


        positions = torch.arange(MAX_LEN, device=x.device).unsqueeze(0)
        x = self.embedding(x) + self.position_embedding(positions)
        for layer in self.layers:
            x = layer(x)
        x = x.mean(dim=1)
        return self.classifier(x)

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

PASS_ACC = 0.85

GOOD_ACC = 0.90

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        output = model(x)
        pred = torch.argmax(output, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total

def main():
    ap = argparse.ArgumentParser(description="Transformer编码器文本分类基准评测")
    ap.add_argument("--epochs", type=int, default=dataset.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=dataset.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=dataset.LR)
    ap.add_argument("--max-len", type=int, default=dataset.MAX_LEN)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()

    set_seed(args.seed)

    dev = (device if args.device == "auto" else torch.device(args.device))


    globals()["device"] = dev
    print("=" * 72)
    print("Transformer编码器文本分类实验（Benchmark 评测）")
    print("=" * 72)
    print(f"数据集: AG News（train 120,000 / test 7,600，4 类）")
    print(f"模型: Embedding {dataset.EMBED_DIM} + Position Embedding + "
          f"{dataset.NUM_LAYERS}×EncoderLayer({dataset.NUM_HEADS}头, hidden {dataset.HIDDEN_DIM})")
    print(f"Epochs: {args.epochs}  Batch: {args.batch_size}  LR: {args.lr}  "
          f"MaxLen: {args.max_len}")
    print(f"Seed: {args.seed}  Device: {dev}")
    print("=" * 72)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    train_loader, test_loader, vocab = dataset.load_data(
        batch_size=args.batch_size, seed=args.seed,
    )
    print(f"数据加载成功: train={len(train_loader.dataset)} "
          f"test={len(test_loader.dataset)} 词表大小={len(vocab)} 类别数={NUM_CLASSES}")


    model = TransformerEncoder(len(vocab)).to(dev)
    params = count_parameters(model)
    print(f"Transformer 编码器参数量: {params}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()


    loss_history = []
    acc_history = []
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)


            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        loss_history.append(avg_loss)

        acc = evaluate(model, test_loader)
        acc_history.append(acc)
        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {avg_loss:.4f} | "
              f"Test Acc: {acc:.4f}")
    train_elapsed = time.perf_counter() - train_start


    torch.save(model.state_dict(), output_dir / "transformer_encoder.pth")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o",
                 linewidth=1.5, label="Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Transformer Encoder Training Loss")
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "loss_curve.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    model.eval()
    total_samples = 0
    infer_start = time.perf_counter()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(dev)
            model(x)
            total_samples += x.size(0)
    infer_elapsed = (time.perf_counter() - infer_start) * 1000.0
    ms_per_sample = infer_elapsed / total_samples

    final_acc = acc_history[-1]
    metrics = {
        "test_accuracy": round(final_acc, 4),
        "best_test_accuracy": round(max(acc_history), 4),
        "final_loss": round(loss_history[-1], 4),
        "min_loss": round(min(loss_history), 4),
        "parameters": params,
        "vocab_size": len(vocab),
        "ms_per_sample": round(ms_per_sample, 4),
        "train_seconds": round(train_elapsed, 2),
        "pass_threshold_85": bool(final_acc >= PASS_ACC),
        "good_threshold_90": bool(final_acc >= GOOD_ACC),
        "epochs": args.epochs,
    }


    report = {
        "experiment": "Transformer编码器",
        "config": {
            "dataset": "AGNews",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_len": dataset.MAX_LEN,
            "embed_dim": dataset.EMBED_DIM,
            "num_heads": dataset.NUM_HEADS,
            "num_layers": dataset.NUM_LAYERS,
            "hidden_dim": dataset.HIDDEN_DIM,
            "num_classes": NUM_CLASSES,
            "seed": args.seed,
            "device": str(dev),
        },
        "metrics": metrics,
    }
    json_path = output_dir / "transformer_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_path = output_dir / "transformer_metrics.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])


    print("\n" + "=" * 72)
    print("基准评测报告（Benchmark Results）")
    print("=" * 72)
    print(f"测试分类准确率:          {metrics['test_accuracy']:.4f}"
          f"（>=0.85 达标，>=0.90 优秀）")
    print(f"训练过程最高准确率:      {metrics['best_test_accuracy']:.4f}")
    print(f"最终 Loss:               {metrics['final_loss']:.4f}"
          f"（最低 {metrics['min_loss']:.4f}）")
    print(f"Transformer 参数量:      {metrics['parameters']}（词表 {metrics['vocab_size']}）")
    print(f"推理时延:                {metrics['ms_per_sample']:.4f} ms/样本")
    print(f"训练耗时:                {metrics['train_seconds']:.1f} s")
    print(f"是否达到 85% 要求:       {metrics['pass_threshold_85']}")
    print(f"是否达到 90% 优秀:       {metrics['good_threshold_90']}")
    print("-" * 72)
    print(f"结果已保存: {output_dir.resolve()}")
    print(f"  transformer_encoder.pth / loss_curve.png")
    print(f"  {json_path.name} / {csv_path.name}")
    print("=" * 72)

if __name__ == "__main__":
    main()

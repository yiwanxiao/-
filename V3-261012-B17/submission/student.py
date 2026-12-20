from __future__ import annotations

import torch.nn as nn
from transformers import BertModel
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
import dataset

MODEL_NAME = "bert-base-uncased"

NUM_CLASSES = 4

class BertClassifier(nn.Module):
    def __init__(self):
        super().__init__()


        self.bert = BertModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, NUM_CLASSES)

    def forward(self, input_ids, attention_mask):


        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.pooler_output
        x = self.dropout(cls_output)
        logits = self.classifier(x)
        return logits

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

MODEL_PATH = RESULT_DIR / "bert_classifier.pth"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 2

DEFAULT_BATCH_SIZE = 16

DEFAULT_LR = 2e-5

MAX_LEN = 128

def set_seed(seed: int = DEFAULT_SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class AGNewsDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):


        text = self.texts[index]
        label = self.labels[index]
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    start = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        output = model(input_ids, mask)
        pred = torch.argmax(output, dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total

def main():
    ap = argparse.ArgumentParser(description="预训练 BERT 微调基准评测")
    ap.add_argument("--max-train-samples", type=int, default=dataset.DEFAULT_TRAIN_SIZE,
                    help="训练集抽样条数（0 表示全量 120,000）")
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    set_seed(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: max_train_samples={args.max_train_samples} "
          f"test={args.test_size} seed={args.seed} epochs={args.epochs} "
          f"batch={args.batch_size} lr={args.lr} max_len={args.max_len}")
    print(f"使用设备: {device}")


    train, test = dataset.load_benchmark(args.max_train_samples, args.test_size, args.seed)
    print(f"训练集 {len(train['texts'])} 条，测试集 {len(test['texts'])} 条")


    print(f"[model] 加载 Tokenizer: {MODEL_NAME} ...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = AGNewsDataset(train["texts"], train["labels"], tokenizer)
    test_dataset = AGNewsDataset(test["texts"], test["labels"], tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)


    print(f"[model] 加载预训练 BERT: {MODEL_NAME} ...")
    model = BertClassifier().to(device)
    params = count_parameters(model)
    print(f"[model] 参数量: {params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    loss_history = []
    acc_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)


            optimizer.zero_grad()
            output = model(input_ids, mask)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        avg_loss = total_loss / len(train_dataset)
        test_acc, _ = evaluate(model, test_loader, device)
        loss_history.append(avg_loss)
        acc_history.append(test_acc)
        print(f"Epoch {epoch}/{args.epochs}  Loss={avg_loss:.4f}  "
              f"TestAcc={test_acc:.2f}%")


    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[test] 模型已保存: {MODEL_PATH}")


    test_acc, ms = evaluate(model, test_loader, device)
    results = {
        "model": "BertClassifier (bert-base-uncased)",
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "max_len": args.max_len,
        "test_accuracy": test_acc,
        "parameters": params,
        "ms_per_sample": ms,
        "loss_history": loss_history,
        "acc_history": acc_history,
    }

    json_path = RESULT_DIR / "bert_finetune_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "bert_finetune_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["test_accuracy", test_acc])
        w.writerow(["parameters", params])
        w.writerow(["ms_per_sample", ms])
        for e, (l, a) in enumerate(zip(loss_history, acc_history), start=1):
            w.writerow([f"epoch_{e}_loss", l])
            w.writerow([f"epoch_{e}_test_acc", a])


    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("BERT Fine-tuning Loss (AG News)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")


    print("\n" + "=" * 60)
    print("预训练 BERT 微调基准评测报告（Benchmark Results）")
    print("=" * 60)
    print(f"模型结构  : BertModel(bert-base-uncased) + Dropout(0.3) + Linear(768, 4)")
    print(f"测试准确率: {test_acc:.2f}%   （达标≥90%，优秀≥93%）")
    print(f"参数量    : {params:,}  （BERT-base 约 1.1 亿）")
    print(f"推理时延  : {ms:.4f} ms/样本")
    print(f"模型文件  : {MODEL_PATH}")
    print(f"结果已保存: {json_path}  /  {csv_path}")
    print("提示: 首次运行需联网下载预训练权重；若下载极慢，可设置环境变量 "
          "HF_ENDPOINT=https://hf-mirror.com 后重试。")

if __name__ == "__main__":
    main()

"""B07 · DCGAN 手写数字生成。推理接口保持题设结构。main 用于基线训练，优化版重训见单独的实验脚本。"""

from __future__ import annotations

import torch
import torch.nn as nn
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import dataset

NOISE_DIM = 100

class Generator(nn.Module):
    """生成器：噪声 -> 28x28 图像。

    特征图尺寸演化（输入 (B,100,1,1)）：
        1x1 --ConvTranspose2d(100,256,7)--> 7x7 --ConvTranspose2d(256,128,4,2,1)--> 14x14
        --ConvTranspose2d(128,64,4,2,1)--> 28x28 --Conv2d(64,1,3,1,1)--> 1x28x28
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(NOISE_DIM, 256, 7),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)

class Discriminator(nn.Module):
    """判别器：图像 -> 真假概率。

    特征图尺寸演化（输入 (B,1,28,28)）：
        28x28 --Conv2d(1,64,4,2,1)--> 14x14 --Conv2d(64,128,4,2,1)--> 7x7
        --Conv2d(128,1,7)--> 1x1 --sigmoid--> 标量概率
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, 7),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).view(-1)

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 20

DEFAULT_BATCH_SIZE = 128

DEFAULT_LR = 0.0002

def build_loader(images: np.ndarray, batch_size: int, seed: int):
    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
    ds = TensorDataset(x, torch.zeros(x.size(0), dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_image_grid(images: torch.Tensor, path: Path, nrow: int = 8):
    """将 [-1,1] 的图像张量保存为 PNG 网格图。"""
    from torchvision.utils import save_image
    save_image(images.detach().cpu(), str(path), nrow=nrow, normalize=True)

def main():
    ap = argparse.ArgumentParser(description="DCGAN 图像生成基准评测")
    ap.add_argument("--n-samples", type=int, default=dataset.DEFAULT_N_SAMPLES)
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
    print(f"基准配置: n_samples={args.n_samples} seed={args.seed} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"noise_dim={NOISE_DIM}")
    print(f"使用设备: {device}")

    train = dataset.load_benchmark(args.n_samples, args.seed)
    loader = build_loader(train["images"], args.batch_size, args.seed)

    G = Generator().to(device)
    D = Discriminator().to(device)
    g_params = count_parameters(G)
    d_params = count_parameters(D)
    print(f"[DCGAN] Generator 参数量={g_params}  Discriminator 参数量={d_params}")

    criterion = nn.BCELoss()
    optG = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, NOISE_DIM, 1, 1, device=device)

    g_loss, d_loss = [], []
    epoch_seconds = []
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        epoch_g, epoch_d = [], []
        for img, _ in loader:
            img = img.to(device)
            n = img.size(0)
            real = torch.ones(n, device=device)
            fake = torch.zeros(n, device=device)

            # 训练 D 时隔断通往 G 的梯度，保留原图供下一步使用。
            optD.zero_grad(set_to_none=True)
            z = torch.randn(n, NOISE_DIM, 1, 1, device=device)
            fake_img = G(z)
            lossD = criterion(D(img), real) + criterion(D(fake_img.detach()), fake)
            lossD.backward()
            optD.step()

            # 通过更新后的 D 反传至 G。
            optG.zero_grad(set_to_none=True)
            lossG = criterion(D(fake_img), real)
            lossG.backward()
            optG.step()

            epoch_g.append(lossG.item())
            epoch_d.append(lossD.item())

        avg_g = float(np.mean(epoch_g))
        avg_d = float(np.mean(epoch_d))
        g_loss.append(avg_g)
        d_loss.append(avg_d)
        secs = time.perf_counter() - t0
        epoch_seconds.append(secs)
        print(f"[DCGAN] Epoch {epoch}/{args.epochs}  G={avg_g:.4f}  "
              f"D={avg_d:.4f}  ({secs:.1f}s)")

        # 每个 epoch 保存一次生成图像网格（查看训练过程）
        G.eval()
        with torch.no_grad():
            save_image_grid(G(fixed_noise), RESULT_DIR / f"epoch_{epoch:02d}.png")
        G.train()

    # 指标
    ms_per_epoch = float(np.mean(epoch_seconds)) * 1000.0
    d_std = float(np.std(d_loss))        # 判别器损失震荡幅度（标准差）
    d_range = float(np.max(d_loss) - np.min(d_loss))  # 判别器损失极差

    # 保存模型
    torch.save(G.state_dict(), RESULT_DIR / "generator.pth")
    torch.save(D.state_dict(), RESULT_DIR / "discriminator.pth")

    # 最终生成图像（64 张，8x8 网格）
    G.eval()
    with torch.no_grad():
        save_image_grid(G(fixed_noise), RESULT_DIR / "generated_images.png")

    # 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), g_loss, marker="o", label="Generator")
        plt.plot(range(1, args.epochs + 1), d_loss, marker="s", label="Discriminator")
        plt.xlabel("Epoch")
        plt.ylabel("BCE Loss")
        plt.title("DCGAN Training Loss")
        plt.xticks(range(1, args.epochs + 1))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # JSON + CSV
    result = {
        "model": "DCGAN",
        "generator_parameters": g_params,
        "discriminator_parameters": d_params,
        "g_loss_per_epoch": [round(v, 4) for v in g_loss],
        "d_loss_per_epoch": [round(v, 4) for v in d_loss],
        "d_loss_std": round(d_std, 4),
        "d_loss_range": round(d_range, 4),
        "ms_per_epoch": round(ms_per_epoch, 1),
        "config": {"epochs": args.epochs, "batch_size": args.batch_size,
                   "lr": args.lr, "noise_dim": NOISE_DIM, "seed": args.seed},
    }
    with open(RESULT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "dcgan_loss.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["epoch", "g_loss", "d_loss"])
        for i in range(args.epochs):
            writer.writerow([i + 1, round(g_loss[i], 6), round(d_loss[i], 6)])

    # 可读报告
    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    print(f"Generator 参数量: {g_params:,}")
    print(f"Discriminator 参数量: {d_params:,}")
    print(f"训练时延: {ms_per_epoch:.1f} ms/epoch")
    print(f"G 损失（最后 epoch）: {g_loss[-1]:.4f}   D 损失（最后 epoch）: {d_loss[-1]:.4f}")
    print(f"D 损失震荡幅度: 标准差={d_std:.4f}  极差={d_range:.4f}")
    print("-" * 68)
    print("生成图像质量（定性）：请打开 results/generated_images.png 检查")
    print("是否出现明显的数字轮廓；若仅见噪声或模糊块，可增加训练轮数。")
    print(f"结果已保存: {RESULT_DIR}")

    return 0

if __name__ == "__main__":
    main()

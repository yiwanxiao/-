"""B08 · 全连接 GAN 的三种训练策略。推理接口保持题设结构。main 用于基线训练，优化版重训见单独的实验脚本。"""

from __future__ import annotations

import torch
import torch.nn as nn
import argparse
import json
import time
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import dataset

LATENT_DIM = 100

IMAGE_SIZE = 28

class Generator(nn.Module):
    """生成器：噪声向量 -> 28x28 图像（全连接上采样）。"""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, IMAGE_SIZE * IMAGE_SIZE),
            nn.Tanh(),  # 输出映射到 [-1,1]
        )

    def forward(self, z):
        x = self.model(z)
        return x.view(z.size(0), 1, IMAGE_SIZE, IMAGE_SIZE)

class Discriminator(nn.Module):
    """判别器：图像 -> 真假概率（全连接下采样）。"""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IMAGE_SIZE * IMAGE_SIZE, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),  # 输出真假概率 [0,1]
        )

    def forward(self, img):
        img = img.view(img.size(0), -1)
        return self.model(img)

def gradient_penalty(D, real, fake, device=None):
    """计算梯度惩罚项。

    在真实图像与生成图像之间按随机系数 alpha 线性插值得到插值样本，
    要求判别器对该样本的输出关于输入的梯度范数尽量接近 1（1-Lipschitz 约束），
    惩罚项为 (||grad||_2 - 1)^2 的均值。计算时插值样本需设置
    requires_grad_(True)，并用 autograd.grad 求梯度（create_graph=True）。
    """
    if device is None:
        device = real.device

    batch_size = real.size(0)

    # 每个样本独立抽取一个系数，所有像素共享该系数。
    shape = (batch_size,) + (1,) * (real.ndim - 1)
    alpha = torch.rand(shape, device=device, dtype=real.dtype)
    with torch.inference_mode(False), torch.enable_grad():
        interpolated = (alpha * real + (1 - alpha) * fake).detach().requires_grad_(True)
        scores = D(interpolated)
        gradients, = torch.autograd.grad(
            outputs=scores, inputs=interpolated,
            grad_outputs=torch.ones_like(scores), create_graph=True,
        )
        norms = gradients.reshape(batch_size, -1).norm(2, dim=1)
        gp = (norms - 1).square().mean()
    return gp

def train_gan(method, train_loader, epochs=50, lr=0.0002, latent_dim=LATENT_DIM,
              device=None, seed=42, grad_penalty_weight=10.0, label_smooth=0.9):
    """按指定 method 训练 GAN，返回 (G, D, G_losses, D_losses, D_cls_losses)。

    method 取值：
        "Vanilla"          —— 标准对抗损失（标签 1/0）
        "Label Smoothing"  —— 真实标签平滑为 0.9（缓解判别器过自信）
        "Gradient Penalty" —— 判别器损失加入梯度惩罚项（强制 1-Lipschitz）

    D_losses 为判别器总损失（含惩罚项）；D_cls_losses 为其中"纯分类损失"
    （不含梯度惩罚项），便于跨策略公平比较训练稳定性。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)

    G = Generator().to(device)
    D = Discriminator().to(device)

    criterion = nn.BCELoss()
    capture = torch.device(device).type == "cuda" and hasattr(torch.cuda, "CUDAGraph")
    options = dict(capturable=True, fused=True) if capture else {}
    optimizer_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999), **options)
    optimizer_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999), **options)

    G_losses, D_losses, D_cls_losses = [], [], []

    def train_step(real):
        batch_size = real.size(0)

        real_label = torch.ones(batch_size, 1, device=device)
        fake_label = torch.zeros(batch_size, 1, device=device)

        # ---------------- 训练判别器 ----------------
        z = torch.randn(batch_size, latent_dim, device=device)
        fake = G(z)

        output_real = D(real)
        output_fake = D(fake.detach())

        if method == "Label Smoothing":
            real_label = real_label * label_smooth
        loss_D_cls = 0.5 * (criterion(output_real, real_label)
                            + criterion(output_fake, fake_label))
        loss_D = loss_D_cls
        if method == "Gradient Penalty":
            gp = gradient_penalty(D, real, fake.detach(), device=device)
            loss_D = loss_D_cls + grad_penalty_weight * gp

        optimizer_D.zero_grad(set_to_none=True)
        loss_D.backward()
        optimizer_D.step()

        # ---------------- 训练生成器 ----------------
        z = torch.randn(batch_size, latent_dim, device=device)
        fake = G(z)
        output = D(fake)
        # 按题目约定，标签平滑时生成器的目标也为 0.9。
        loss_G = criterion(output, real_label)

        optimizer_G.zero_grad(set_to_none=True)
        loss_G.backward()
        optimizer_G.step()

        return torch.stack((loss_G.detach(), loss_D.detach(), loss_D_cls.detach()))

    # CUDA 上重复使用相同批形状的计算图。CPU 和尾批仍逐步执行。
    graph = None
    for epoch in range(epochs):
        records = []
        for i, (real, _) in enumerate(train_loader):
            real = real.to(device)
            if capture and graph is None and i == 5:
                buffer = real.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    metrics = train_step(buffer)
            if graph is not None and real.shape == buffer.shape:
                buffer.copy_(real)
                graph.replay()
                records.append(metrics.clone())
            else:
                records.append(train_step(real))

        # 与题目模板一致，G 用最后一批，D 用全轮均值。
        losses = torch.stack(records).cpu()
        G_losses.append(losses[-1, 0].item())
        D_losses.append(losses[:, 1].mean().item())
        D_cls_losses.append(losses[:, 2].mean().item())
        print(f"Epoch {epoch + 1}/{epochs}  D:{D_losses[-1]:.4f}  "
              f"G:{G_losses[-1]:.4f}")

    return G, D, G_losses, D_losses, D_cls_losses

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 50

DEFAULT_BATCH_SIZE = 128

DEFAULT_LR = 0.0002

LABEL_SMOOTH = 0.9          # 标签平滑后的真实标签值

GP_WEIGHT = 10.0            # 梯度惩罚系数

METHODS = ["Vanilla", "Label Smoothing", "Gradient Penalty"]

def build_loader(images: np.ndarray, batch_size: int, seed: int):
    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
    ds = TensorDataset(x, torch.zeros(x.size(0), dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    # 直接按整批索引，避免逐张构造 Python 对象。
    sampler = torch.utils.data.RandomSampler(ds, generator=g)
    batches = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=False)
    return DataLoader(ds, batch_size=None, sampler=batches, generator=g)

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_image_grid(images: torch.Tensor, path: Path, nrow: int = 8):
    from torchvision.utils import save_image
    save_image(images.detach().cpu(), str(path), nrow=nrow, normalize=True)

def main():
    ap = argparse.ArgumentParser(description="GAN 训练稳定性对比基准评测")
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
          f"latent_dim={LATENT_DIM}")
    print(f"使用设备: {device}")

    train = dataset.load_benchmark(args.n_samples, args.seed)

    # 参数量（三种策略共用同一 G/D 结构）
    g_params = count_parameters(Generator())
    d_params = count_parameters(Discriminator())
    print(f"[GAN] Generator 参数量={g_params}  Discriminator 参数量={d_params}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    all_g_losses, all_d_losses = {}, {}

    for method in METHODS:
        print(f"\n===== 训练策略: {method} =====")
        # 每种策略使用独立的 DataLoader（各自从 seed 打乱的同一数据顺序开始），
        # 保证三种策略的数据顺序完全一致、对比公平，且运行可复现。
        loader = build_loader(train["images"], args.batch_size, args.seed)
        t0 = time.perf_counter()
        G, D, g_loss, d_loss, d_cls_loss = train_gan(
            method, loader, epochs=args.epochs, lr=args.lr,
            device=device, seed=args.seed,
            grad_penalty_weight=GP_WEIGHT, label_smooth=LABEL_SMOOTH,
        )
        secs = time.perf_counter() - t0
        ms_per_epoch = secs * 1000.0 / args.epochs

        # 损失震荡幅度（标准差与极差）
        g_std, d_std = float(np.std(g_loss)), float(np.std(d_loss))
        g_range = float(np.max(g_loss) - np.min(g_loss))
        d_range = float(np.max(d_loss) - np.min(d_loss))
        # 纯分类损失（不含梯度惩罚项）的震荡幅度，用于跨策略公平比较稳定性
        d_cls_std = float(np.std(d_cls_loss))
        d_cls_range = float(np.max(d_cls_loss) - np.min(d_cls_loss))

        # 保存模型（文件名与材料 Test_code.py 检查清单一致）
        torch.save(G.state_dict(), RESULT_DIR / f"{method}_generator.pth")
        torch.save(D.state_dict(), RESULT_DIR / f"{method}_discriminator.pth")

        # 生成图像（固定噪声，便于对比）
        torch.manual_seed(args.seed)
        z = torch.randn(64, LATENT_DIM, device=device)
        G.eval()
        with torch.no_grad():
            save_image_grid(G(z), RESULT_DIR / f"{method}.png")

        all_g_losses[method] = g_loss
        all_d_losses[method] = d_loss
        results.append({
            "method": method,
            "g_loss_per_epoch": [round(v, 4) for v in g_loss],
            "d_loss_per_epoch": [round(v, 4) for v in d_loss],
            "g_loss_std": round(g_std, 4),
            "d_loss_std": round(d_std, 4),
            "g_loss_range": round(g_range, 4),
            "d_loss_range": round(d_range, 4),
            "d_cls_loss_std": round(d_cls_std, 4),
            "d_cls_loss_range": round(d_cls_range, 4),
            "ms_per_epoch": round(ms_per_epoch, 1),
            "final_g_loss": round(g_loss[-1], 4),
            "final_d_loss": round(d_loss[-1], 4),
        })
        print(f"[{method}] 每 epoch 时延={ms_per_epoch:.1f} ms  "
              f"D总损失 std={d_std:.4f} 极差={d_range:.4f}  "
              f"D纯分类损失 std={d_cls_std:.4f} 极差={d_cls_range:.4f}  "
              f"G损失 std={g_std:.4f} 极差={g_range:.4f}")

    # 对比图：三种方法生成图像横向拼接（与材料 comparison.png 一致）
    try:
        from torchvision.utils import make_grid
        grids = []
        for method in METHODS:
            torch.manual_seed(args.seed)
            G = Generator().to(device)
            G.load_state_dict(torch.load(RESULT_DIR / f"{method}_generator.pth",
                                         map_location=device, weights_only=True))
            G.eval()
            with torch.no_grad():
                z = torch.randn(64, LATENT_DIM, device=device)
                grids.append(make_grid(G(z).detach().cpu(), nrow=8, normalize=True))
        comparison = torch.cat(grids, dim=2)  # 横向拼接三种方法
        from torchvision.utils import save_image
        save_image(comparison, str(RESULT_DIR / "comparison.png"))
    except Exception as exc:
        print(f"[test] comparison.png 生成失败（不影响其他结果）: {exc}")

    # 损失曲线（三个生成器损失曲线，与材料 loss_curve.png 一致）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for method in METHODS:
            plt.plot(range(1, args.epochs + 1), all_g_losses[method],
                     label=method)
        plt.xlabel("Epoch")
        plt.ylabel("Generator Loss")
        plt.title("GAN Training Stability Comparison (Generator Loss)")
        plt.xticks(range(1, args.epochs + 1, max(1, args.epochs // 10)))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] loss_curve.png 绘制失败（不影响其他结果）: {exc}")

    # JSON + CSV
    summary = {
        "generator_parameters": g_params,
        "discriminator_parameters": d_params,
        "label_smooth": LABEL_SMOOTH,
        "gp_weight": GP_WEIGHT,
        "methods": results,
        "config": {"epochs": args.epochs, "batch_size": args.batch_size,
                   "lr": args.lr, "latent_dim": LATENT_DIM, "seed": args.seed},
    }
    with open(RESULT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "gan_comparison.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["method", "final_g_loss", "final_d_loss",
                         "g_loss_std", "d_loss_std", "d_cls_loss_std",
                         "g_loss_range", "d_loss_range", "d_cls_loss_range",
                         "ms_per_epoch"])
        for r in results:
            writer.writerow([r["method"], r["final_g_loss"], r["final_d_loss"],
                             r["g_loss_std"], r["d_loss_std"],
                             r["d_cls_loss_std"],
                             r["g_loss_range"], r["d_loss_range"],
                             r["d_cls_loss_range"],
                             r["ms_per_epoch"]])

    # 可读报告
    print("\n" + "=" * 88)
    print("基准评测报告（Benchmark Results）")
    print("=" * 88)
    print(f"Generator 参数量: {g_params:,}   Discriminator 参数量: {d_params:,}")
    print("-" * 88)
    header = (f"{'策略':<18}{'最终G损失':>10}{'最终D损失':>10}"
              f"{'D损失std':>10}{'D分类std':>10}{'D损失极差':>10}{'ms/epoch':>10}")
    print(header)
    print("-" * 88)
    for r in results:
        print(f"{r['method']:<18}{r['final_g_loss']:>10.4f}"
              f"{r['final_d_loss']:>10.4f}{r['d_loss_std']:>10.4f}"
              f"{r['d_cls_loss_std']:>10.4f}{r['d_loss_range']:>10.4f}"
              f"{r['ms_per_epoch']:>10.1f}")
    print("-" * 88)
    print("D损失std 为判别器总损失震荡幅度；D分类std 为纯分类损失（不含")
    print("梯度惩罚项）的震荡幅度，用于跨策略公平比较训练稳定性。")
    print("损失震荡幅度越小，训练越稳定。")
    print("生成图像质量（定性）：请打开 comparison.png 对比三种策略的生成效果。")
    print(f"结果已保存: {RESULT_DIR}")

    return 0

if __name__ == "__main__":
    main()

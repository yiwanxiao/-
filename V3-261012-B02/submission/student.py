from __future__ import annotations

import torch
import argparse
import json
import time
from pathlib import Path
import numpy as np
import dataset

ALPHA = 0.01

def sigmoid(x: torch.Tensor) -> torch.Tensor:


    return 1.0 / (1.0 + torch.exp(-x))

def tanh(x: torch.Tensor) -> torch.Tensor:


    e_pos = torch.exp(x)
    e_neg = torch.exp(-x)
    return (e_pos - e_neg) / (e_pos + e_neg)

def relu(x: torch.Tensor) -> torch.Tensor:


    return torch.where(x > 0, x, torch.zeros_like(x))

def leaky_relu(x: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:


    return torch.where(x > 0, x, alpha * x)

ACTIVATIONS = {
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "LeakyReLU": leaky_relu,
}

def compute_gradient(activation_function, x_values: torch.Tensor) -> torch.Tensor:
    x = x_values.clone().detach().requires_grad_(True)
    y = activation_function(x)
    return torch.autograd.grad(y, x, torch.ones_like(y))[0]

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

ERROR_TOLERANCE = 1e-4

CSV_COLUMNS = ["x", "sigmoid", "sigmoid_grad", "tanh", "tanh_grad",
               "relu", "relu_grad", "leaky_relu", "leaky_relu_grad"]

COLUMN_BASE = {"Sigmoid": "sigmoid", "Tanh": "tanh",
               "ReLU": "relu", "LeakyReLU": "leaky_relu"}

def theory_value(name: str, x: torch.Tensor) -> torch.Tensor:
    from torch.nn import functional as F

    if name == "Sigmoid":
        return torch.sigmoid(x)
    if name == "Tanh":
        return torch.tanh(x)
    if name == "ReLU":
        return F.relu(x)
    if name == "LeakyReLU":
        return F.leaky_relu(x, ALPHA)
    raise ValueError(name)

def theory_gradient(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "Sigmoid":
        s = 1.0 / (1.0 + torch.exp(-x))
        return s * (1.0 - s)
    if name == "Tanh":
        t = (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x))
        return 1.0 - t * t
    if name == "ReLU":
        return (x > 0).to(x.dtype)
    if name == "LeakyReLU":
        return torch.where(x > 0, torch.ones_like(x), torch.full_like(x, ALPHA))
    raise ValueError(name)

def main():
    ap = argparse.ArgumentParser(description="激活函数对比可视化基准评测")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"使用设备: {device}")

    x_grid, x_check, sample_x = dataset.load_benchmark()
    x_grid, x_check, sample_x = x_grid.to(device), x_check.to(device), sample_x.to(device)

    start = time.perf_counter()


    per_activation = {}
    overall_max_f, overall_max_g = 0.0, 0.0
    for name, fn in ACTIVATIONS.items():
        f_comp = fn(x_check)
        g_comp = compute_gradient(fn, x_check)
        f_theory = theory_value(name, x_check)
        g_theory = theory_gradient(name, x_check)
        max_f = float((f_comp - f_theory).abs().max().item())
        max_g = float((g_comp - g_theory).abs().max().item())
        per_activation[name] = {"max_err_f": max_f, "max_err_g": max_g}
        overall_max_f = max(overall_max_f, max_f)
        overall_max_g = max(overall_max_g, max_g)
        print(f"[{name:<10}] 函数值最大绝对误差={max_f:.3e}  "
              f"梯度最大绝对误差={max_g:.3e}")

    runtime = time.perf_counter() - start


    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        for name, fn in ACTIVATIONS.items():
            plt.plot(x_grid.cpu().numpy(), fn(x_grid).detach().cpu().numpy(), label=name)
        plt.axhline(0, linewidth=0.8, color="gray")
        plt.axvline(0, linewidth=0.8, color="gray")
        plt.xlabel("Input x")
        plt.ylabel("Activation f(x)")
        plt.title("Activation Function Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "activation_function_curve.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        for name, fn in ACTIVATIONS.items():
            grad = compute_gradient(fn, x_grid)
            plt.plot(x_grid.cpu().numpy(), grad.detach().cpu().numpy(), label=name)
        plt.axhline(0, linewidth=0.8, color="gray")
        plt.axvline(0, linewidth=0.8, color="gray")
        plt.xlabel("Input x")
        plt.ylabel("Gradient df(x)/dx")
        plt.title("Activation Function Gradient Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "gradient_curve.png", dpi=200)
        plt.close()
    except Exception as exc:
        print(f"[test] 曲线绘制失败（不影响指标计算）: {exc}")


    sample_x_cpu = sample_x.cpu()
    rows = {"x": sample_x_cpu.tolist()}
    for name, fn in ACTIVATIONS.items():
        base = COLUMN_BASE[name]
        rows[base] = fn(sample_x).detach().cpu().tolist()
        rows[base + "_grad"] = compute_gradient(fn, sample_x).detach().cpu().tolist()
    import pandas as pd
    df = pd.DataFrame(rows)[CSV_COLUMNS]
    df.to_csv(RESULT_DIR / "activation_values.csv", index=False)


    passed = overall_max_f < ERROR_TOLERANCE and overall_max_g < ERROR_TOLERANCE
    result = {
        "benchmark": "激活函数对比可视化",
        "input_range": [dataset.X_MIN, dataset.X_MAX],
        "leaky_relu_alpha": ALPHA,
        "check_points": dataset.N_CHECK,
        "overall_max_err_f": overall_max_f,
        "overall_max_err_g": overall_max_g,
        "tolerance": ERROR_TOLERANCE,
        "numerical_correct": passed,
        "runtime_seconds": runtime,
        "per_activation": per_activation,
    }

    with open(RESULT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(RESULT_DIR / "activation_comparison_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["activation", "max_err_f", "max_err_g", "max_err_f<1e-4", "max_err_g<1e-4"])
        for name, m in per_activation.items():
            writer.writerow([name, f"{m['max_err_f']:.3e}", f"{m['max_err_g']:.3e}",
                             m["max_err_f"] < ERROR_TOLERANCE, m["max_err_g"] < ERROR_TOLERANCE])


    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    for name, m in per_activation.items():
        print(f"{name:<10} 函数值最大误差={m['max_err_f']:.3e}  梯度最大误差={m['max_err_g']:.3e}")
    print("-" * 68)
    print(f"总体函数值最大绝对误差: {overall_max_f:.3e}")
    print(f"总体梯度最大绝对误差:   {overall_max_g:.3e}")
    print(f"容差阈值: {ERROR_TOLERANCE}  数值正确性: {'通过' if passed else '未通过'}")
    print(f"运行时间: {runtime:.3f} s")
    print("-" * 68)
    print(f"结果已保存: {RESULT_DIR / 'benchmark_results.json'}")
    print(f"          {RESULT_DIR / 'activation_comparison_results.csv'}")
    print(f"          {RESULT_DIR / 'activation_values.csv'}")
    print(f"          {RESULT_DIR / 'activation_function_curve.png'}")
    print(f"          {RESULT_DIR / 'gradient_curve.png'}")

if __name__ == "__main__":
    main()

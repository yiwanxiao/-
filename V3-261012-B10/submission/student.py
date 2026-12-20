from __future__ import annotations

import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import csv
import json
import time
from pathlib import Path
import dataset

ENV_NAME = "CartPole-v1"

EPISODES = 300

BATCH_SIZE = 64

GAMMA = 0.99

LR = 1e-3

MEMORY_SIZE = 10000

TARGET_UPDATE = 10

EPS_START = 1.0

EPS_END = 0.05

EPS_DECAY = 200

MODEL_PATH = "results/dqn_model.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

class DQN(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_dim)

        )

    def forward(self, x):

        return self.network(x)

class ReplayMemory:

    def __init__(self, capacity):

        self.memory = deque(
            maxlen=capacity
        )

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    def sample(self, batch_size):

        batch = random.sample(
            self.memory,
            batch_size
        )

        state, action, reward, next_state, done = zip(*batch)

        return (
            np.array(state),
            np.array(action),
            np.array(reward),
            np.array(next_state),
            np.array(done)
        )

    def __len__(self):

        return len(self.memory)

steps_done = 0

def select_action(
    state,
    policy_net,
    action_dim,
):

    global steps_done


    eps_threshold = EPS_END + (EPS_START - EPS_END) * np.exp(-steps_done / EPS_DECAY)
    steps_done += 1
    if random.random() < eps_threshold:
        return random.randrange(action_dim), eps_threshold
    state_tensor = (
        torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    )
    with torch.no_grad():
        q_values = policy_net(state_tensor)
    return q_values.argmax().item(), eps_threshold

def optimize_model(
    memory,
    policy_net,
    target_net,
    optimizer,
):

    if len(memory) < BATCH_SIZE:

        return None

    states, actions, rewards, next_states, dones = \
        memory.sample(BATCH_SIZE)

    states = torch.tensor(
        states,
        dtype=torch.float32
    ).to(device)

    actions = torch.tensor(
        actions,
        dtype=torch.long
    ).unsqueeze(1).to(device)

    rewards = torch.tensor(
        rewards,
        dtype=torch.float32
    ).to(device)

    next_states = torch.tensor(
        next_states,
        dtype=torch.float32
    ).to(device)

    dones = torch.tensor(
        dones,
        dtype=torch.float32
    ).to(device)


    q_values = policy_net(states).gather(1, actions).squeeze()


    with torch.no_grad():
        next_q_values = target_net(next_states).max(1)[0]
        target_values = rewards + GAMMA * next_q_values * (1 - dones)


    loss = nn.MSELoss()(q_values, target_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPISODES = 300

DEFAULT_BATCH_SIZE = 64

DEFAULT_GAMMA = 0.99

DEFAULT_LR = 1e-3

DEFAULT_MEMORY_SIZE = 10000

DEFAULT_EPS_START = 1.0

DEFAULT_EPS_END = 0.05

DEFAULT_EPS_DECAY = 200

DEFAULT_EVAL_EPISODES = 10

GOOD_REWARD_THRESHOLD = 200.0

EXCELLENT_REWARD_THRESHOLD = 400.0

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train_dqn(
    env,
    state_dim: int,
    action_dim: int,
    device: torch.device,
    episodes: int,
    batch_size: int,
    gamma: float,
    lr: float,
    memory_size: int,
    target_update: int,
    eps_start: float,
    eps_end: float,
    eps_decay: float,
    output_dir: Path,
    seed: int,
):

    global steps_done
    steps_done = 0


    globals()["device"] = device

    policy_net = DQN(state_dim, action_dim).to(device)
    target_net = DQN(state_dim, action_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    memory = ReplayMemory(memory_size)

    reward_history = []
    loss_history = []

    for episode in range(1, episodes + 1):
        state, _ = env.reset(seed=seed + episode)
        total_reward = 0
        episode_loss_sum = 0.0
        episode_loss_cnt = 0
        done = False

        while not done:
            action, _eps = select_action(state, policy_net, action_dim)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            memory.push(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            loss = optimize_model(memory, policy_net, target_net, optimizer)
            if loss is not None:
                episode_loss_sum += loss
                episode_loss_cnt += 1

        reward_history.append(float(total_reward))
        loss_history.append(episode_loss_sum / max(episode_loss_cnt, 1))

        if episode % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if episode == 1 or episode % 50 == 0 or episode == episodes:
            last50 = np.mean(reward_history[-50:]) if len(reward_history) >= 50 \
                else np.mean(reward_history)
            print(f"Episode {episode:3d}/{episodes} | Reward: {total_reward:6.1f} | "
                  f"Last50Mean: {last50:6.1f} | Epsilon: {_eps:.4f} | "
                  f"MemSize: {len(memory)}")


    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(policy_net.state_dict(), output_dir / "dqn_model.pth")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        window = 20
        ma = np.convolve(reward_history, np.ones(window) / window, mode="valid")
        plt.figure(figsize=(9, 5))
        plt.plot(range(1, len(reward_history) + 1), reward_history,
                 alpha=0.35, label="Episode Reward")
        plt.plot(range(window, len(reward_history) + 1), ma,
                 linewidth=2, label=f"Moving Average ({window})")
        plt.axhline(GOOD_REWARD_THRESHOLD, color="green", linestyle="--",
                    linewidth=1, label="Reward=200")
        plt.axhline(EXCELLENT_REWARD_THRESHOLD, color="red", linestyle="--",
                    linewidth=1, label="Reward=400")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("DQN CartPole Training Reward")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / "reward_curve.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[test] 奖励曲线绘制失败（不影响指标计算）: {exc}")

    return reward_history, loss_history, policy_net

@torch.no_grad()
def evaluate_policy(
    env,
    policy_net: nn.Module,
    device: torch.device,
    eval_episodes: int,
    seed: int,
):
    policy_net.eval()
    rewards = []
    total_steps = 0
    infer_start = time.perf_counter()

    for episode in range(1, eval_episodes + 1):
        state, _ = env.reset(seed=seed + 1000 + episode)
        total_reward = 0
        done = False

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32) \
                .unsqueeze(0).to(device)
            q_values = policy_net(state_tensor)
            action = q_values.argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state = next_state
            total_reward += reward
            total_steps += 1

        rewards.append(float(total_reward))
        print(f"Test Episode {episode:2d}/{eval_episodes}: Reward={total_reward:.0f}")

    infer_elapsed = (time.perf_counter() - infer_start) * 1000.0
    ms_per_step = infer_elapsed / max(total_steps, 1)
    return rewards, ms_per_step

def main():
    ap = argparse.ArgumentParser(description="DQN CartPole 基准评测")
    ap.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--memory-size", type=int, default=DEFAULT_MEMORY_SIZE)
    ap.add_argument("--target-update", type=int, default=TARGET_UPDATE)
    ap.add_argument("--eps-start", type=float, default=DEFAULT_EPS_START)
    ap.add_argument("--eps-end", type=float, default=DEFAULT_EPS_END)
    ap.add_argument("--eps-decay", type=float, default=DEFAULT_EPS_DECAY)
    ap.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()

    set_seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print("=" * 72)
    print("DQN CartPole 实验（Benchmark 评测）")
    print("=" * 72)
    print(f"环境: {dataset.ENV_NAME}  状态维度: {dataset.STATE_DIM}  "
          f"动作维度: {dataset.ACTION_DIM}")
    print(f"Episodes: {args.episodes}  Batch Size: {args.batch_size}  "
          f"LR: {args.lr}  Gamma: {args.gamma}")
    print(f"ReplayMemory: {args.memory_size}  TargetUpdate: {args.target_update}")
    print(f"Epsilon: {args.eps_start} -> {args.eps_end} (decay {args.eps_decay})")
    print(f"Seed: {args.seed}  Device: {device}")
    print("=" * 72)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = dataset.create_env(seed=args.seed)


    reward_history, loss_history, policy_net = train_dqn(
        env=env,
        state_dim=dataset.STATE_DIM,
        action_dim=dataset.ACTION_DIM,
        device=device,
        episodes=args.episodes,
        batch_size=args.batch_size,
        gamma=args.gamma,
        lr=args.lr,
        memory_size=args.memory_size,
        target_update=args.target_update,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay=args.eps_decay,
        output_dir=output_dir,
        seed=args.seed,
    )


    eval_rewards, ms_per_step = evaluate_policy(
        env=env,
        policy_net=policy_net,
        device=device,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )
    env.close()


    avg_reward = float(np.mean(eval_rewards))
    max_reward = float(np.max(eval_rewards))
    min_reward = float(np.min(eval_rewards))
    success_ratio = 100.0 * float(np.mean([r >= GOOD_REWARD_THRESHOLD for r in eval_rewards]))
    params = count_parameters(policy_net)
    train_last100 = float(np.mean(reward_history[-100:])) if len(reward_history) >= 100 \
        else float(np.mean(reward_history))

    metrics = {
        "avg_eval_reward": round(avg_reward, 2),
        "max_eval_reward": round(max_reward, 2),
        "min_eval_reward": round(min_reward, 2),
        "success_ratio_pct": round(success_ratio, 2),
        "eval_episodes": args.eval_episodes,
        "train_mean_reward_last100": round(train_last100, 2),
        "train_mean_reward_last50": round(float(np.mean(reward_history[-50:])), 2),
        "parameters": params,
        "ms_per_step": round(ms_per_step, 4),
        "learned_effective_policy": bool(avg_reward >= GOOD_REWARD_THRESHOLD),
        "good_control": bool(avg_reward >= EXCELLENT_REWARD_THRESHOLD),
    }


    report = {
        "experiment": "DQN CartPole",
        "config": {
            "env_name": dataset.ENV_NAME,
            "episodes": args.episodes,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "lr": args.lr,
            "memory_size": args.memory_size,
            "target_update": args.target_update,
            "eps_start": args.eps_start,
            "eps_end": args.eps_end,
            "eps_decay": args.eps_decay,
            "seed": args.seed,
            "device": str(device),
        },
        "metrics": metrics,
        "eval_rewards": [round(r, 2) for r in eval_rewards],
    }
    json_path = output_dir / "dqn_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_path = output_dir / "dqn_metrics.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])


    print("\n" + "=" * 72)
    print("基准评测报告（Benchmark Results）")
    print("=" * 72)
    print(f"测试平均 Reward:          {metrics['avg_eval_reward']:.2f}"
          f"（>=200 学到有效策略，>=400 控制效果较好）")
    print(f"测试最高 Reward:          {metrics['max_eval_reward']:.2f}")
    print(f"测试 Reward>=200 比例:    {metrics['success_ratio_pct']:.2f}%")
    print(f"训练末 100 轮平均 Reward: {metrics['train_mean_reward_last100']:.2f}")
    print(f"DQN 参数量:               {metrics['parameters']}")
    print(f"推理时延:                 {metrics['ms_per_step']:.4f} ms/步")
    print(f"是否学到有效策略:         {metrics['learned_effective_policy']}")
    print(f"是否控制效果较好:         {metrics['good_control']}")
    print("-" * 72)
    print(f"结果已保存: {output_dir.resolve()}")
    print(f"  dqn_model.pth / reward_curve.png")
    print(f"  {json_path.name} / {csv_path.name}")
    print("=" * 72)

if __name__ == "__main__":
    main()

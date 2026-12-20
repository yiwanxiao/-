from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np
import dataset
import argparse
import csv
import json

FREE = 0

WALL = 1

START = 2

GOAL = 3

UP = 0

RIGHT = 1

DOWN = 2

LEFT = 3

ACTION_NAMES = {
    UP: "UP",
    RIGHT: "RIGHT",
    DOWN: "DOWN",
    LEFT: "LEFT",
}

ACTION_SYMBOLS = {
    UP: "↑",
    RIGHT: "→",
    DOWN: "↓",
    LEFT: "←",
}

ACTION_DELTAS = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}

def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

class MazeEnv:

    def __init__(
        self,
        maze: np.ndarray,
        step_reward: float = -1.0,
        wall_penalty: float = -5.0,
        goal_reward: float = 100.0,
    ) -> None:
        self.maze = np.array(maze, dtype=np.int64)
        self.rows, self.cols = self.maze.shape
        self.step_reward = float(step_reward)
        self.wall_penalty = float(wall_penalty)
        self.goal_reward = float(goal_reward)

        self.start_position = self._find_unique_cell(START, "起点")
        self.goal_position = self._find_unique_cell(GOAL, "终点")

        self.position = self.start_position

    def _find_unique_cell(self, value: int, name: str) -> Tuple[int, int]:
        positions = np.argwhere(self.maze == value)
        if len(positions) != 1:
            raise ValueError(f"迷宫中必须且只能包含一个{name}，当前数量为{len(positions)}。")
        row, col = positions[0]
        return int(row), int(col)

    @property
    def num_states(self) -> int:
        return self.rows * self.cols

    @property
    def num_actions(self) -> int:
        return len(ACTION_DELTAS)

    def reset(self) -> int:
        self.position = self.start_position
        return self.position_to_state(self.position)

    def position_to_state(self, position: Tuple[int, int]) -> int:
        row, col = position
        return row * self.cols + col

    def state_to_position(self, state: int) -> Tuple[int, int]:
        row = state // self.cols
        col = state % self.cols
        return int(row), int(col)

    def is_valid_position(self, row: int, col: int) -> bool:
        if row < 0 or row >= self.rows:
            return False
        if col < 0 or col >= self.cols:
            return False
        return self.maze[row, col] != WALL

    def step(self, action: int) -> Tuple[int, float, bool, Dict[str, bool]]:
        if action not in ACTION_DELTAS:
            raise ValueError(f"非法动作：{action}")

        current_row, current_col = self.position
        delta_row, delta_col = ACTION_DELTAS[action]

        next_row = current_row + delta_row
        next_col = current_col + delta_col

        hit_wall = not self.is_valid_position(next_row, next_col)

        if hit_wall:
            next_position = self.position
            reward = self.wall_penalty
        else:
            next_position = (next_row, next_col)
            reward = self.step_reward

        self.position = next_position
        done = self.position == self.goal_position

        if done:
            reward = self.goal_reward

        next_state = self.position_to_state(self.position)
        info = {"hit_wall": hit_wall}

        return next_state, reward, done, info

class QLearningAgent:

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
    ) -> None:
        self.num_states = int(num_states)
        self.num_actions = int(num_actions)

        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)

        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)

        self.q_table = np.zeros(
            (self.num_states, self.num_actions),
            dtype=np.float64,
        )

    def choose_action(self, state: int, training: bool = True) -> int:


        if training and np.random.random() < self.epsilon:
            return int(np.random.randint(self.num_actions))
        q_values = self.q_table[state]
        max_value = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_value))
        return int(np.random.choice(best_actions))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:


        current_q = self.q_table[state, action]
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state])
        self.q_table[state, action] = current_q + self.learning_rate * (target_q - current_q)

    def decay_epsilon(self) -> None:


        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

def train_agent(
    env: MazeEnv,
    agent: QLearningAgent,
    episodes: int,
    max_steps: int,
    log_interval: int = 100,
) -> Tuple[List[float], List[int], List[int]]:
    episode_rewards: List[float] = []
    episode_steps: List[int] = []
    success_history: List[int] = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        success = 0
        steps_taken = max_steps

        for step in range(1, max_steps + 1):
            action = agent.choose_action(state, training=True)
            next_state, reward, done, _ = env.step(action)

            agent.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
            )

            state = next_state
            total_reward += reward

            if done:
                success = 1
                steps_taken = step
                break

        agent.decay_epsilon()

        episode_rewards.append(total_reward)
        episode_steps.append(steps_taken)
        success_history.append(success)

        if episode == 1 or episode % log_interval == 0:
            recent_start = max(0, len(success_history) - log_interval)
            recent_success = success_history[recent_start:]
            success_rate = 100.0 * np.mean(recent_success)

            recent_rewards = episode_rewards[recent_start:]
            mean_reward = float(np.mean(recent_rewards))

            print(
                f"Episode {episode:4d}/{episodes} | "
                f"Reward: {total_reward:7.2f} | "
                f"Steps: {steps_taken:3d} | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"Recent Success: {success_rate:6.2f}% | "
                f"Recent Mean Reward: {mean_reward:7.2f}"
            )

    return episode_rewards, episode_steps, success_history

def extract_greedy_path(
    env: MazeEnv,
    agent: QLearningAgent,
    max_steps: int,
) -> Tuple[List[Tuple[int, int]], List[int], bool]:
    state = env.reset()
    path = [env.position]
    actions: List[int] = []
    visited_counts: Dict[int, int] = {state: 1}

    for _ in range(max_steps):
        action = agent.choose_action(state, training=False)
        next_state, _, done, _ = env.step(action)

        actions.append(action)
        path.append(env.position)

        if done:
            return path, actions, True

        visited_counts[next_state] = visited_counts.get(next_state, 0) + 1


        if visited_counts[next_state] > 4:
            return path, actions, False

        state = next_state

    return path, actions, False

def moving_average(values: Sequence[float], window_size: int = 50) -> np.ndarray:
    values_array = np.asarray(values, dtype=np.float64)

    if len(values_array) < window_size:
        return values_array

    kernel = np.ones(window_size, dtype=np.float64) / window_size
    return np.convolve(values_array, kernel, mode="valid")

def save_training_curves(
    episode_rewards: Sequence[float],
    episode_steps: Sequence[int],
    output_dir: Path,
) -> None:
    reward_average = moving_average(episode_rewards, window_size=50)
    reward_offset = len(episode_rewards) - len(reward_average)

    plt.figure(figsize=(9, 5))
    plt.plot(
        range(1, len(episode_rewards) + 1),
        episode_rewards,
        alpha=0.35,
        label="Episode Reward",
    )
    plt.plot(
        range(1 + reward_offset, len(episode_rewards) + 1),
        reward_average,
        linewidth=2,
        label="Moving Average (50)",
    )
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Q-Learning Training Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "reward_curve.png", dpi=150)
    plt.close()

    steps_average = moving_average(episode_steps, window_size=50)
    steps_offset = len(episode_steps) - len(steps_average)

    plt.figure(figsize=(9, 5))
    plt.plot(
        range(1, len(episode_steps) + 1),
        episode_steps,
        alpha=0.35,
        label="Episode Steps",
    )
    plt.plot(
        range(1 + steps_offset, len(episode_steps) + 1),
        steps_average,
        linewidth=2,
        label="Moving Average (50)",
    )
    plt.xlabel("Episode")
    plt.ylabel("Steps")
    plt.title("Q-Learning Episode Steps")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "steps_curve.png", dpi=150)
    plt.close()

def save_policy(
    env: MazeEnv,
    agent: QLearningAgent,
    output_path: Path,
) -> None:
    lines: List[str] = []

    for row in range(env.rows):
        symbols: List[str] = []

        for col in range(env.cols):
            cell = env.maze[row, col]

            if cell == WALL:
                symbol = "■"
            elif cell == START:
                symbol = "S"
            elif cell == GOAL:
                symbol = "G"
            else:
                state = env.position_to_state((row, col))
                action = int(np.argmax(agent.q_table[state]))
                symbol = ACTION_SYMBOLS[action]

            symbols.append(symbol)

        lines.append(" ".join(symbols))

    output_path.write_text("\n".join(lines), encoding="utf-8")

def save_best_path(
    path: Sequence[Tuple[int, int]],
    actions: Sequence[int],
    success: bool,
    output_path: Path,
) -> None:
    lines = [
        f"Success: {success}",
        f"Path length: {max(0, len(path) - 1)}",
        "",
        "Positions:",
    ]

    for index, position in enumerate(path):
        lines.append(f"{index:03d}: {position}")

    lines.append("")
    lines.append("Actions:")

    for index, action in enumerate(actions):
        lines.append(f"{index:03d}: {ACTION_NAMES[action]}")

    output_path.write_text("\n".join(lines), encoding="utf-8")

def save_maze_solution(
    env: MazeEnv,
    path: Sequence[Tuple[int, int]],
    success: bool,
    output_path: Path,
) -> None:
    display = np.ones((env.rows, env.cols, 3), dtype=np.float64)

    for row in range(env.rows):
        for col in range(env.cols):
            cell = env.maze[row, col]

            if cell == WALL:
                display[row, col] = [0.1, 0.1, 0.1]
            elif cell == START:
                display[row, col] = [0.2, 0.7, 0.2]
            elif cell == GOAL:
                display[row, col] = [0.9, 0.2, 0.2]
            else:
                display[row, col] = [0.95, 0.95, 0.95]

    plt.figure(figsize=(7, 7))
    plt.imshow(display)

    if len(path) > 1:
        path_rows = [position[0] for position in path]
        path_cols = [position[1] for position in path]
        plt.plot(
            path_cols,
            path_rows,
            marker="o",
            linewidth=2,
            markersize=4,
            label="Greedy Path",
        )

    plt.text(
        env.start_position[1],
        env.start_position[0],
        "S",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )
    plt.text(
        env.goal_position[1],
        env.goal_position[0],
        "G",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )

    plt.xticks(range(env.cols))
    plt.yticks(range(env.rows))
    plt.grid(True, linewidth=0.6)
    plt.title(
        f"Q-Learning Maze Solution | "
        f"Success={success} | Steps={max(0, len(path) - 1)}"
    )
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPISODES = 2000

DEFAULT_MAX_STEPS = 200

DEFAULT_LR = 0.1

DEFAULT_GAMMA = 0.95

DEFAULT_EPSILON = 1.0

DEFAULT_EPSILON_MIN = 0.05

DEFAULT_EPSILON_DECAY = 0.995

METRIC_WINDOW = 100

def _mean(x):
    return float(np.mean(x)) if len(x) > 0 else 0.0

def compute_metrics(episode_rewards, episode_steps, success_history,
                    agent, env, path, actions, greedy_success):
    n = len(success_history)
    w = METRIC_WINDOW
    last = slice(max(0, n - w), n)
    first = slice(0, min(w, n))


    success_steps = [s for s, ok in zip(episode_steps, success_history) if ok]
    best_path_length = min(success_steps) if success_steps else None

    metrics = {
        "episodes": n,
        "max_steps": DEFAULT_MAX_STEPS,
        "final_epsilon": round(float(agent.epsilon), 6),
        "success_rate_last100_pct": round(100.0 * _mean(success_history[last]), 2),
        "success_rate_overall_pct": round(100.0 * _mean(success_history), 2),
        "mean_reward_last100": round(_mean(episode_rewards[last]), 2),
        "mean_reward_first100": round(_mean(episode_rewards[first]), 2),
        "mean_steps_last100": round(_mean(episode_steps[last]), 2),
        "mean_steps_first100": round(_mean(episode_steps[first]), 2),
        "mean_steps_success_last100": round(
            _mean([s for s, ok in zip(episode_steps[last], success_history[last]) if ok]), 2),
        "greedy_path_success": bool(greedy_success),
        "greedy_path_length": max(0, len(path) - 1),
        "best_path_length": best_path_length,
        "q_table_shape": list(agent.q_table.shape),
        "q_table_nonzero": int(np.count_nonzero(agent.q_table)),
    }
    return metrics

def main():
    ap = argparse.ArgumentParser(description="Q-Learning走迷宫基准评测")
    ap.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    ap.add_argument("--discount-factor", type=float, default=DEFAULT_GAMMA)
    ap.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    ap.add_argument("--epsilon-min", type=float, default=DEFAULT_EPSILON_MIN)
    ap.add_argument("--epsilon-decay", type=float, default=DEFAULT_EPSILON_DECAY)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()

    set_random_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Q-Learning走迷宫实验（Benchmark 评测）")
    print("=" * 72)
    print(f"迷宫: 12×12（内置 DEFAULT_MAZE，与题目材料一致）")
    print(f"Episodes: {args.episodes}  Max Steps: {args.max_steps}")
    print(f"Learning Rate: {args.learning_rate}  Discount Factor: {args.discount_factor}")
    print(f"Epsilon: {args.epsilon} -> min {args.epsilon_min} (decay {args.epsilon_decay})")
    print(f"Seed: {args.seed}  Output: {output_dir}")
    print("=" * 72)


    maze = dataset.load_benchmark()
    env = MazeEnv(maze)
    print(f"状态数: {env.num_states}  动作数: {env.num_actions}  "
          f"起点: {env.start_position}  终点: {env.goal_position}")


    agent = QLearningAgent(
        num_states=env.num_states,
        num_actions=env.num_actions,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        epsilon=args.epsilon,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
    )
    print(f"Q 表尺寸: {agent.q_table.shape}（参数量 {agent.q_table.size}）")


    rewards, steps, success_history = train_agent(
        env=env,
        agent=agent,
        episodes=args.episodes,
        max_steps=args.max_steps,
    )


    path, actions, greedy_success = extract_greedy_path(
        env=env, agent=agent, max_steps=args.max_steps,
    )


    metrics = compute_metrics(
        rewards, steps, success_history, agent, env,
        path, actions, greedy_success,
    )


    np.save(output_dir / "q_table.npy", agent.q_table)
    save_policy(env, agent, output_dir / "policy.txt")
    save_best_path(path, actions, greedy_success, output_dir / "best_path.txt")
    save_training_curves(rewards, steps, output_dir)
    save_maze_solution(env, path, greedy_success, output_dir / "maze_solution.png")


    report = {
        "experiment": "Q-Learning走迷宫",
        "config": {
            "maze_size": [env.rows, env.cols],
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "learning_rate": args.learning_rate,
            "discount_factor": args.discount_factor,
            "epsilon": args.epsilon,
            "epsilon_min": args.epsilon_min,
            "epsilon_decay": args.epsilon_decay,
            "seed": args.seed,
        },
        "metrics": metrics,
    }
    json_path = output_dir / "qlearning_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


    csv_path = output_dir / "qlearning_metrics.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])


    print("\n" + "=" * 72)
    print("基准评测报告（Benchmark Results）")
    print("=" * 72)
    print(f"最终探索率:                {metrics['final_epsilon']:.4f}")
    print(f"最近{METRIC_WINDOW}轮到达终点成功率:    {metrics['success_rate_last100_pct']:.2f}%")
    print(f"全程到达终点成功率:        {metrics['success_rate_overall_pct']:.2f}%")
    print(f"最近{METRIC_WINDOW}轮平均累计奖励:      {metrics['mean_reward_last100']:.2f}"
          f"（前{METRIC_WINDOW}轮 {metrics['mean_reward_first100']:.2f}）")
    print(f"最近{METRIC_WINDOW}轮平均步数:          {metrics['mean_steps_last100']:.2f}"
          f"（前{METRIC_WINDOW}轮 {metrics['mean_steps_first100']:.2f}）")
    print(f"训练中成功回合最短路径:    {metrics['best_path_length']} 步")
    print(f"贪心路径是否到达终点:      {metrics['greedy_path_success']}")
    print(f"贪心路径长度:              {metrics['greedy_path_length']} 步")
    print(f"Q 表:                      {metrics['q_table_shape']}，非零项 {metrics['q_table_nonzero']}")
    print("-" * 72)
    print(f"结果已保存: {output_dir.resolve()}")
    print(f"  q_table.npy / policy.txt / best_path.txt")
    print(f"  reward_curve.png / steps_curve.png / maze_solution.png")
    print(f"  {json_path.name} / {csv_path.name}")
    print("=" * 72)

if __name__ == "__main__":
    main()

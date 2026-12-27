from pathlib import Path

import csv
import numpy as np

from qlearning.maze_env import GridMazeEnv
from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "reports" / "experiments" / "reward_experiments.csv"


# ============================================================
# CONFIGURATION
# ============================================================

num_episodes = 5000
max_steps = 100

num_eval_episodes = 100
num_trials = 3


# ============================================================
# REWARD STRUCTURES
# ============================================================

reward_configs = [
    ("Baseline", -1, -5, 20),
    ("Mild collision penalty", -1, -1, 20),
    ("Strong collision penalty", -1, -10, 20),
    ("No movement penalty", 0, -5, 20),
    ("Larger goal reward", -1, -5, 50),
]


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_agent(env, seed):

    np.random.seed(seed)
    env.action_space.seed(seed)

    agent = QLearningAgent(
        num_states=env.observation_space.n,
        num_actions=env.action_space.n,
    )

    for episode in range(num_episodes):

        state, _ = env.reset()

        for step in range(max_steps):

            action = agent.choose_action(
                state,
                env.action_space,
            )

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            agent.update(
                state,
                action,
                reward,
                next_state,
                terminated,
            )

            state = next_state

            if terminated or truncated:
                break

        agent.decay_epsilon()

    return agent


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_agent(env, agent):

    episode_rewards = []
    episode_successes = []
    successful_steps = []

    for episode in range(num_eval_episodes):

        state, _ = env.reset()

        total_reward = 0
        success = False

        for step in range(max_steps):

            # Greedy policy: no exploration
            action = int(np.argmax(agent.q_table[state]))

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            total_reward += reward
            state = next_state

            if terminated:
                success = True
                successful_steps.append(step + 1)

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)
        episode_successes.append(int(success))

    return {
        "avg_reward": np.mean(episode_rewards),
        "success_rate": np.mean(episode_successes) * 100,
        "successful_avg_steps": (
            np.mean(successful_steps)
            if successful_steps
            else 0
        ),
    }


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = []

print("REWARD STRUCTURE EXPERIMENTS")
print("=" * 65)

for name, step_reward, collision_reward, goal_reward in reward_configs:

    trial_results = []

    print(f"\nTesting: {name}")

    for trial in range(num_trials):

        seed = 42 + trial

        env = GridMazeEnv(
            step_reward=step_reward,
            collision_reward=collision_reward,
            goal_reward=goal_reward,
        )

        # Train
        agent = train_agent(env, seed)

        # Evaluate
        evaluation = evaluate_agent(env, agent)

        trial_results.append(evaluation)

        print(
            f"Trial {trial + 1}/{num_trials} | "
            f"Success: {evaluation['success_rate']:.2f}% | "
            f"Avg Reward: {evaluation['avg_reward']:.2f} | "
            f"Successful Steps: "
            f"{evaluation['successful_avg_steps']:.2f}"
        )

        env.close()

    # Aggregate results across trials
    result = {
        "configuration": name,
        "step_reward": step_reward,
        "collision_reward": collision_reward,
        "goal_reward": goal_reward,

        "success_rate": np.mean([
            trial["success_rate"]
            for trial in trial_results
        ]),

        "avg_reward": np.mean([
            trial["avg_reward"]
            for trial in trial_results
        ]),

        "successful_avg_steps": np.mean([
            trial["successful_avg_steps"]
            for trial in trial_results
        ]),
    }

    results.append(result)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n\nFINAL RESULTS")
print("=" * 90)

print(
    f"{'Configuration':<25}"
    f"{'Success %':>12}"
    f"{'Avg Reward':>14}"
    f"{'Success Steps':>16}"
)

print("-" * 90)

for result in results:

    print(
        f"{result['configuration']:<25}"
        f"{result['success_rate']:>12.2f}"
        f"{result['avg_reward']:>14.2f}"
        f"{result['successful_avg_steps']:>16.2f}"
    )

print("=" * 90)


# ============================================================
# SAVE RESULTS
# ============================================================

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys(),
    )

    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to {CSV_PATH}")

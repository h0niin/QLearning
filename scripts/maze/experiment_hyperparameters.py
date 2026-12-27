from pathlib import Path

import csv
import numpy as np

from qlearning.maze_env import GridMazeEnv
from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "reports" / "experiments" / "hyperparameter_experiments.csv"


# ============================================================
# CONFIGURATION
# ============================================================

num_episodes = 3000
max_steps = 100

num_eval_episodes = 100
num_trials = 3


# ============================================================
# HYPERPARAMETER CONFIGURATIONS
# ============================================================

hyperparameter_configs = [
    ("Alpha 0.1", 0.1, 0.95, 0.9995),
    ("Alpha 0.5", 0.5, 0.95, 0.9995),
    ("Alpha 0.9", 0.9, 0.95, 0.9995),

    ("Gamma 0.80", 0.9, 0.80, 0.9995),
    ("Gamma 0.95", 0.9, 0.95, 0.9995),
    ("Gamma 0.99", 0.9, 0.99, 0.9995),

    ("Epsilon decay 0.99", 0.9, 0.95, 0.99),
    ("Epsilon decay 0.995", 0.9, 0.95, 0.995),
    ("Epsilon decay 0.9995", 0.9, 0.95, 0.9995),
]


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_agent(env, alpha, gamma, epsilon_decay, seed):

    np.random.seed(seed)
    env.action_space.seed(seed)

    agent = QLearningAgent(
        num_states=env.observation_space.n,
        num_actions=env.action_space.n,

        learning_rate=alpha,
        discount_factor=gamma,

        epsilon=1.0,
        epsilon_decay=epsilon_decay,
        min_epsilon=0.01,
    )

    episode_successes = []

    for episode in range(num_episodes):

        state, _ = env.reset()

        success = False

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

            if terminated:
                success = True

            if terminated or truncated:
                break

        agent.decay_epsilon()

        episode_successes.append(int(success))

    training_success_rate = (
        np.mean(episode_successes[-100:]) * 100
    )

    return agent, training_success_rate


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

        "success_rate": (
            np.mean(episode_successes) * 100
        ),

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

print("HYPERPARAMETER EXPERIMENTS")
print("=" * 70)

for name, alpha, gamma, epsilon_decay in hyperparameter_configs:

    trial_results = []

    print(f"\nTesting: {name}")

    for trial in range(num_trials):

        seed = 42 + trial

        env = GridMazeEnv()

        # Train
        agent, training_success_rate = train_agent(
            env,
            alpha,
            gamma,
            epsilon_decay,
            seed,
        )

        # Evaluate
        evaluation = evaluate_agent(env, agent)

        evaluation["training_success_rate"] = training_success_rate

        trial_results.append(evaluation)

        print(
            f"Trial {trial + 1}/{num_trials} | "
            f"Training Success: {training_success_rate:.2f}% | "
            f"Evaluation Success: {evaluation['success_rate']:.2f}%"
        )

        env.close()

    # Average results across trials
    result = {
        "configuration": name,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_decay": epsilon_decay,

        "training_success_rate": np.mean([
            trial["training_success_rate"]
            for trial in trial_results
        ]),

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
print("=" * 105)

print(
    f"{'Configuration':<23}"
    f"{'Train %':>10}"
    f"{'Eval %':>10}"
    f"{'Avg Reward':>14}"
    f"{'Success Steps':>16}"
)

print("-" * 105)

for result in results:

    print(
        f"{result['configuration']:<23}"
        f"{result['training_success_rate']:>10.2f}"
        f"{result['success_rate']:>10.2f}"
        f"{result['avg_reward']:>14.2f}"
        f"{result['successful_avg_steps']:>16.2f}"
    )

print("=" * 105)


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

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qlearning.maze_env import GridMazeEnv
from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
Q_TABLE_PATH = ROOT / "artifacts" / "q_tables" / "maze_q_table.npy"
FIGURE_PATH = ROOT / "reports" / "figures" / "agent_comparison.png"

num_eval_episodes = 100
max_steps = 100

np.random.seed(42)

env = GridMazeEnv()

env.action_space.seed(42)

agent = QLearningAgent(
    num_states=env.observation_space.n,
    num_actions=env.action_space.n,
)

agent.load(Q_TABLE_PATH)

def evaluate_agent(policy_name):

    episode_rewards = []
    episode_steps = []
    episode_successes = []

    for episode in range(num_eval_episodes):

        state, _ = env.reset()

        total_reward = 0
        success = False

        for step in range(max_steps):

            if policy_name == "Random":
                action = env.action_space.sample()

            elif policy_name == "Q-Learning":
                action = int(np.argmax(agent.q_table[state]))

            else:
                raise ValueError("Unknown policy")

            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            state = next_state

            if terminated:
                success = True

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)
        episode_steps.append(step + 1)
        episode_successes.append(int(success))

    return {
        "rewards": episode_rewards,
        "steps": episode_steps,
        "successes": episode_successes,

        "avg_reward": np.mean(episode_rewards),
        "avg_steps": np.mean(episode_steps),

        "success_rate": (
            np.mean(episode_successes) * 100
        ),

        "successful_avg_steps": (
            np.mean([
                steps
                for steps, success in zip(
                    episode_steps,
                    episode_successes,
                )
                if success
            ])
            if sum(episode_successes) > 0
            else 0
        ),
    }



print("Evaluating Random Agent...")
random_results = evaluate_agent("Random")

print("Evaluating Q-Learning Agent...")
q_learning_results = evaluate_agent("Q-Learning")



print("AGENT COMPARISON\n")

print(f"{'Metric':<25} {'Random':>12} {'Q-Learning':>12}")


metrics = [
    ("Average reward", "avg_reward"),
    ("Average steps", "avg_steps"),
    ("Success rate (%)", "success_rate"),
    ("Successful episode steps", "successful_avg_steps"),
]

for label, key in metrics:

    print(
        f"{label:<25}"
        f"{random_results[key]:>12.2f}"
        f"{q_learning_results[key]:>12.2f}"
    )

# VISUALIZE COMPARISON

labels = ["Random", "Q-Learning"]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

success_rates = [
    random_results["success_rate"],
    q_learning_results["success_rate"],
]

axes[0, 0].bar(labels, success_rates)
axes[0, 0].set_title("Success Rate")
axes[0, 0].set_ylabel("Success (%)")
axes[0, 0].set_ylim(0, 105)


avg_rewards = [
    random_results["avg_reward"],
    q_learning_results["avg_reward"],
]

axes[0, 1].bar(labels, avg_rewards)
axes[0, 1].axhline(
    y=0,
    color="black",
    linewidth=1,
    linestyle="--",
)
axes[0, 1].set_title("Average Episode Reward")
axes[0, 1].set_ylabel("Reward")


avg_steps = [
    random_results["avg_steps"],
    q_learning_results["avg_steps"],
]

axes[1, 0].bar(labels, avg_steps)
axes[1, 0].set_title("Average Episode Steps")
axes[1, 0].set_ylabel("Steps")


successful_steps = [
    random_results["successful_avg_steps"],
    q_learning_results["successful_avg_steps"],
]

axes[1, 1].bar(labels, successful_steps)
axes[1, 1].set_title("Steps in Successful Episodes")
axes[1, 1].set_ylabel("Steps")


plt.tight_layout()

FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURE_PATH, dpi=150)

plt.show()

env.close()

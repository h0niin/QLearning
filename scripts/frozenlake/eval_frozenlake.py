from pathlib import Path

import gymnasium as gym
import numpy as np

from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
Q_TABLE_PATH = ROOT / "artifacts" / "q_tables" / "frozenlake_q_table.npy"

env = gym.make("FrozenLake-v1", is_slippery=False)

agent = QLearningAgent(num_states=env.observation_space.n, num_actions=env.action_space.n)

agent.load(Q_TABLE_PATH)

num_eval_episodes = 5
max_steps = 100

eval_rewards = []
eval_successes = []
eval_steps = []

print("EVALUATION...")

for episode in range(num_eval_episodes):

    state, _ = env.reset()

    total_reward = 0
    success = False

    print(f"\nEpisode {episode}")

    for step in range(max_steps):

        action = np.argmax(agent.q_table[state, :])

        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        state = next_state

        if terminated and reward > 0:
            success = True

        if terminated or truncated:
            break

    eval_rewards.append(total_reward)
    eval_successes.append(int(success))
    eval_steps.append(step + 1)

    print(
        f"Episode {episode} "
        f"Total reward: {total_reward} "
        f"Steps: {step + 1} "
        f"Success: {success}"
    )

print("\nRESULTS")
print(f"Average reward: {np.mean(eval_rewards):.2f}")
print(f"Average steps: {np.mean(eval_steps):.2f}")
print(f"Success rate: {np.mean(eval_successes) * 100:.2f}%")

env.close()

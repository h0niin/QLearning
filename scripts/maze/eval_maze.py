from pathlib import Path

import numpy as np

from qlearning.maze_env import GridMazeEnv
from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
Q_TABLE_PATH = ROOT / "artifacts" / "q_tables" / "maze_q_table.npy"

env = GridMazeEnv(render_mode="human")

agent = QLearningAgent(num_states=env.observation_space.n,num_actions=env.action_space.n)

agent.load(Q_TABLE_PATH)

num_eval_episodes = 5
max_steps = 100

action_names = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
}

eval_rewards = []
eval_successes = []
eval_steps = []

print("EVALUATION...")

for episode in range(num_eval_episodes):

    state, _ = env.reset()

    total_reward = 0
    success = False

    print(f"\nEpisode {episode}")
    # print("Initial maze:")
    env.render()

    for step in range(max_steps):

        action = np.argmax(agent.q_table[state, :])

        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        print(
            # f"Action: {action_names[action]} "
            # f"Position: {info['position']} "
            f"Reward: {reward}\n"
        )

        state = next_state

        if terminated:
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

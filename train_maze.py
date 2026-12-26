import numpy as np

from maze_env import GridMazeEnv
from q_learning import QLearningAgent

env = GridMazeEnv()

agent = QLearningAgent(num_states=env.observation_space.n, num_actions=env.action_space.n)


num_episodes = 5000
max_steps = 100

episode_rewards = []
episode_successes = []

print("TRAINING...")

for episode in range(num_episodes):
    state, _ = env.reset()

    total_reward = 0
    success = False

    for step in range(max_steps):
        action = agent.choose_action(state, env.action_space)

        next_state, reward, terminated, truncated, info = env.step(action)

        agent.update(state, action, reward, next_state, terminated)

        state = next_state
        total_reward += reward

        if terminated:
            success = True

        if terminated or truncated:
            break

    agent.decay_epsilon()

    episode_rewards.append(total_reward)
    episode_successes.append(int(success))

    if (episode + 1) % 500 == 0:
        print(
            f"Episode: {episode + 1}/{num_episodes} "
            f"Avg Reward: {np.mean(episode_rewards[-100:]):.2f} "
            f"Success Rate: "
            f"{np.mean(episode_successes[-100:]) * 100:.2f}% "
            f"Epsilon: {agent.epsilon:.4f}"
        )

agent.save("maze_q_table.npy")

env.close()

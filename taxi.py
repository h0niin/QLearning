# Q(s,a) = Q(s,a) + alpha * (reward + gamma * max(Q(s',a')) - Q(s,a))

import random

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

env = gym.make("Taxi-v4")

# HYPERPARAMETERS
alpha = 0.9 # LR
gamma = 0.95    # discount factor
epsilon, epsilon_decay, min_epsilon = 1.0, 0.9995, 0.01 # exploration rate
num_episodes = 5000
max_steps = 100

window = 100

# 5x5 grid -> 25 positions * 5 * 4 = 500 states
q_table = np.zeros((env.observation_space.n, env.action_space.n))
# q[state, action] -> future reward expectation

# EPISLON-GREEDY strategy
def choose_action(state):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()    # explore
    else:
        return np.argmax(q_table[state, :]) # exploit

# TRAINING

episode_rewards = []
episode_steps = []
episode_success = []

print("TRAINING...")
for episode in range(num_episodes):
    state, _ = env.reset()

    total_reward = 0
    success = False

    for step in range(max_steps):

        action = choose_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        old_value = q_table[state, action]

        if terminated:
            next_max = 0
        else:
            next_max = np.max(q_table[next_state, :])

        # bellman eqn / update qLearning
        q_table[state, action] = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)

        state = next_state

        if terminated or truncated:
            if terminated:
                success = True
            break

    episode_rewards.append(total_reward)
    episode_steps.append(step + 1)
    episode_success.append(int(success))

    # explore -> exploit
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

    if (episode + 1) % 500 == 0:
        print(
            f"Episode: {episode + 1}/{num_episodes} "
            f"Avg Reward: {np.mean(episode_rewards[-window:])} "
            f"Avg Steps: {np.mean(episode_steps[-window:])} "
            f"Success Rate: {np.mean(episode_success[-window:]) * 100}% "
            f"Epsilon: {epsilon}"
        )

env.close()

# EVALUATION
print("EVALUATION...")

env = gym.make("Taxi-v4", render_mode='human')# fickle_passenger=True, fickle_probability=0.67)

num_eval_episodes = 5
eval_rewards = []
eval_successes = []

for episode in range(num_eval_episodes):
    state, _ = env.reset()

    total_reward = 0
    success = False

    for step in range(max_steps):

        action = np.argmax(q_table[state, :])

        next_state, reward, terminated, truncated, info = env.step(action)

        env.render()

        total_reward += reward

        state = next_state

        if terminated or truncated:
            if terminated:
                success = True

            print(
                f"Episode {episode + 1} "
                f"Total reward: {total_reward} "
                f"Steps: {step + 1} "
                f"Success: {success}"
            )
            break

    eval_rewards.append(total_reward)
    eval_successes.append(int(success))

print(f"Average reward: {np.mean(eval_rewards)}")
print(f"Success rate: {np.mean(eval_successes) * 100}%")

env.close()

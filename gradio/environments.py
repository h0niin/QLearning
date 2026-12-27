import gymnasium as gym
from maze_env import GridMazeEnv


def make_env(config, render_mode=None):
    env_name = config["env_name"]
    max_steps = config["max_steps"]

    if env_name == "Maze":
        env = GridMazeEnv(
            render_mode=render_mode,
            step_reward=config["step_reward"],
            collision_reward=config["collision_reward"],
            goal_reward=config["goal_reward"],
        )

        return gym.wrappers.TimeLimit(
            env,
            max_episode_steps=max_steps,
        )

    if env_name == "Taxi":
        return gym.make(
            "Taxi-v4",
            render_mode=render_mode,
            max_episode_steps=max_steps,
        )

    if env_name == "FrozenLake":
        return gym.make(
            "FrozenLake-v1",
            render_mode=render_mode,
            is_slippery=False,
            max_episode_steps=max_steps,
        )


def is_success(env_name, terminated, reward):
    if env_name == "FrozenLake":
        return terminated and reward > 0

    return terminated


def get_config(
    env_name,
    num_episodes,
    max_steps,
    learning_rate,
    discount_factor,
    epsilon_decay,
    seed,
    step_reward,
    collision_reward,
    goal_reward,
):
    return {
        "env_name": env_name,
        "num_episodes": int(num_episodes),
        "max_steps": int(max_steps),
        "learning_rate": float(learning_rate),
        "discount_factor": float(discount_factor),
        "epsilon_decay": float(epsilon_decay),
        "seed": int(seed),
        "step_reward": int(step_reward),
        "collision_reward": int(collision_reward),
        "goal_reward": int(goal_reward),
    }

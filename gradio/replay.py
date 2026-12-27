import os
import tempfile

import imageio.v2 as imageio
import numpy as np
from environments import get_config, is_success, make_env
from PIL import Image, ImageOps

import gradio as gr


def run_episode(env, q_table, env_name, max_steps, seed, capture_frames=False):
    state, _ = env.reset(seed=seed)
    frames = []

    if capture_frames:
        frames.append(env.render())

    total_reward = 0
    success = False

    for step in range(max_steps):
        action = int(np.argmax(q_table[state]))

        next_state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward
        state = next_state

        if is_success(env_name, terminated, reward):
            success = True

        if capture_frames:
            frames.append(env.render())

        if terminated or truncated:
            break

    return {
        "seed": seed,
        "reward": total_reward,
        "steps": step + 1,
        "success": success,
        "frames": frames,
    }


def create_replay_video(config, q_table, seed):
    env = make_env(config, render_mode="rgb_array")

    try:
        result = run_episode(
            env,
            q_table,
            config["env_name"],
            config["max_steps"],
            seed,
            capture_frames=True,
        )
    finally:
        env.close()

    fd, video_path = tempfile.mkstemp(
        prefix="qlearning_replay_",
        suffix=".mp4",
    )
    os.close(fd)

    resized_frames = []

    for frame in result["frames"]:
        image = Image.fromarray(frame)
        image = ImageOps.pad(image, (480, 360))
        resized_frames.append(np.asarray(image))

    imageio.mimsave(
        video_path,
        resized_frames,
        fps=4,
        codec="libx264",
        macro_block_size=2,
    )

    return video_path, result


def evaluate_agent(
    env_name,
    num_episodes,
    num_eval_episodes,
    max_steps,
    learning_rate,
    discount_factor,
    epsilon_decay,
    seed,
    step_reward,
    collision_reward,
    goal_reward,
    trained_agent,
    progress=gr.Progress(),
):
    if trained_agent is None:
        return "train an agent first.", None

    current_config = get_config(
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
    )

    if current_config != trained_agent["config"]:
        return (
            "settings have changed since training. train the agent again before evaluating it.",
            None,
        )

    env = make_env(current_config)

    episode_rewards = []
    episode_steps = []
    episode_successes = []

    best_episode = None
    best_fallback = None

    q_table = trained_agent["q_table"]

    try:
        for episode in range(int(num_eval_episodes)):
            episode_seed = current_config["seed"] + 10000 + episode

            result = run_episode(
                env,
                q_table,
                env_name,
                current_config["max_steps"],
                episode_seed,
            )

            episode_rewards.append(result["reward"])
            episode_steps.append(result["steps"])
            episode_successes.append(int(result["success"]))

            if result["success"] and (best_episode is None or result["steps"] < best_episode["steps"]):
                best_episode = result

            if (
                best_fallback is None
                or (result["reward"], -result["steps"])
                > (best_fallback["reward"], -best_fallback["steps"])
            ):
                best_fallback = result

            if (episode + 1) % max(1, int(num_eval_episodes) // 20) == 0:
                progress(
                    (episode + 1) / int(num_eval_episodes),
                    desc=f"evaluating episode {episode + 1}/{int(num_eval_episodes)}",
                )

    finally:
        env.close()

    selected_episode = best_episode if best_episode is not None else best_fallback

    video_path, replay_result = create_replay_video(
        current_config,
        q_table,
        selected_episode["seed"],
    )

    successful_steps = [
        steps
        for steps, success in zip(episode_steps, episode_successes)
        if success
    ]

    summary = (
        f"Evaluation complete!\n\n"
        f"Environment: {env_name}\n"
        f"Episodes: {num_eval_episodes}\n"
        f"Avg reward: {np.mean(episode_rewards):.2f}\n"
        f"Avg steps: {np.mean(episode_steps):.2f}\n"
        f"Successful episode steps: {np.mean(successful_steps) if successful_steps else 0:.2f}\n"
        f"Success rate: {np.mean(episode_successes) * 100:.2f}%\n\n"
        f"Replay selected: {'successful episode' if replay_result['success'] else 'best available episode'}\n"
        f"Replay reward: {replay_result['reward']}\n"
        f"Replay steps: {replay_result['steps']}"
    )

    return summary, video_path


def clear_agent():
    return None, "trained agent cleared!", "", None

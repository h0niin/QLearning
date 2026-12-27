import gradio as gr
import numpy as np
from environments import get_config, is_success, make_env
from q_learning import QLearningAgent


def train_agent(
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
    progress=gr.Progress(),
):
    config = get_config(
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

    np.random.seed(config["seed"])

    env = make_env(config)
    env.action_space.seed(config["seed"])

    agent = QLearningAgent(
        num_states=env.observation_space.n,
        num_actions=env.action_space.n,
        learning_rate=config["learning_rate"],
        discount_factor=config["discount_factor"],
        epsilon=1.0,
        epsilon_decay=config["epsilon_decay"],
        min_epsilon=0.01,
    )

    episode_rewards = []
    episode_steps = []
    episode_successes = []

    try:
        for episode in range(config["num_episodes"]):
            reset_seed = config["seed"] if episode == 0 else None
            state, _ = env.reset(seed=reset_seed)

            total_reward = 0
            success = False

            for step in range(config["max_steps"]):
                action = agent.choose_action(state, env.action_space)

                next_state, reward, terminated, truncated, _ = env.step(action)

                agent.update(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                )

                state = next_state
                total_reward += reward

                if is_success(env_name, terminated, reward):
                    success = True

                if terminated or truncated:
                    break

            agent.decay_epsilon()

            episode_rewards.append(total_reward)
            episode_steps.append(step + 1)
            episode_successes.append(int(success))

            if (episode + 1) % max(1, config["num_episodes"] // 100) == 0:
                progress(
                    (episode + 1) / config["num_episodes"],
                    desc=f"training episode {episode + 1}/{config['num_episodes']}",
                )

    finally:
        env.close()

    window = min(100, len(episode_rewards))

    trained_agent = {
        "env_name": env_name,
        "q_table": agent.q_table.copy(),
        "config": config,
    }

    summary = (
        f"Training complete!\n\n"
        f"Environment: {env_name}\n"
        f"Episodes: {config['num_episodes']}\n"
        f"Avg reward (last {window}): {np.mean(episode_rewards[-window:]):.2f}\n"
        f"Avg steps (last {window}): {np.mean(episode_steps[-window:]):.2f}\n"
        f"Final epsilon: {agent.epsilon:.4f}\n"
        f"Q-table shape: {agent.q_table.shape}\n"
        f"\nSuccess rate (last {window}): {np.mean(episode_successes[-window:]) * 100:.2f}%\n"
    )

    return (
        trained_agent,
        summary,
        "training finished\n evaluation pending...",
        None,
    )

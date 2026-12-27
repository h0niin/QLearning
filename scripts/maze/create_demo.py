
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from qlearning.maze_env import GridMazeEnv
from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
Q_TABLE_PATH = ROOT / "artifacts" / "q_tables" / "maze_q_table.npy"
DEMO_DIR = ROOT / "reports" / "demos"

NUM_STATES = 36
NUM_ACTIONS = 4
MAX_STEPS = 100
SEED = 67


def run_episode(agent=None):
    env = GridMazeEnv(render_mode="rgb_array")
    rng = np.random.default_rng(SEED)

    state, _ = env.reset(seed=SEED)

    frames = [env.render()]
    total_reward = 0
    success = False

    for step in range(MAX_STEPS):

        if agent is None:
            action = int(rng.integers(NUM_ACTIONS))
        else:
            action = int(np.argmax(agent.q_table[state]))

        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        state = next_state

        frames.append(env.render())

        if terminated:
            success = True

        if terminated or truncated:
            break

    env.close()

    return {
        "frames": frames,
        "reward": total_reward,
        "steps": step + 1,
        "success": success,
    }


def save_demo(result, filename):
    path = DEMO_DIR / filename

    imageio.mimsave(
        path,
        result["frames"],
        duration=0.12,
        loop=0,
    )

    print(f"Saved: {path}")


def print_results(name, result):
    print(f"\n{name}")
    print(f"Success: {result['success']}")
    print(f"Steps: {result['steps']}")
    print(f"Reward: {result['reward']}")


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    if not Q_TABLE_PATH.exists():
        raise FileNotFoundError(f"Q-table not found: {Q_TABLE_PATH}")

    env = GridMazeEnv()

    agent = QLearningAgent(
        num_states=env.observation_space.n,
        num_actions=env.action_space.n,
    )

    agent.load(Q_TABLE_PATH)
    env.close()

    print("Generating before-training demonstration...")

    random_result = run_episode()

    save_demo(random_result, "before_training.gif")
    print_results("Before training (Random agent)", random_result)

    print("\nGenerating after-training demonstration...")

    trained_result = run_episode(agent)

    save_demo(trained_result, "after_training.gif")
    print_results("After training (Q-Learning agent)", trained_result)


if __name__ == "__main__":
    main()

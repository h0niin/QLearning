from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from qlearning.maze_env import GridMazeEnv
from qlearning.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parents[2]
Q_TABLE_PATH = ROOT / "artifacts" / "q_tables" / "maze_q_table.npy"
FIGURE_PATH = ROOT / "reports" / "figures" / "maze_learned_path.png"

env = GridMazeEnv()

max_steps = 100

agent = QLearningAgent(num_states=env.observation_space.n, num_actions=env.action_space.n)

agent.load(Q_TABLE_PATH)


# TRAINED AGENT

state, info = env.reset(seed=67)

path = [info["position"]]
actions = []

total_reward = 0
success = False

action_names = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
}

for step in range(max_steps):

    action = int(np.argmax(agent.q_table[state]))

    actions.append(action)

    next_state, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    state = next_state

    path.append(info["position"])

    if terminated:
        success = True

    if terminated or truncated:
        break

print("EVALUATION RESULTS")
print("Success:", success)
print("Steps:", len(actions))
print("Total reward:", total_reward)

print("\nLearned action sequence:")
print(" -> ".join(action_names[action] for action in actions))

print("\nVisited positions:")
for idx, pos in enumerate(path):
    print(f"Step {idx}: {pos}")


# MAZE GRID

grid = np.zeros((env.rows, env.cols), dtype=int)
for row, col in env.obstacles:
    grid[row, col] = 1

# VISUALIZE

fig, ax = plt.subplots(figsize=(8, 8))

ax.imshow(
    grid,
    cmap=ListedColormap(["white", "black"]),
    vmin=0,
    vmax=1,
    origin="upper",
)

ax.set_xticks(
    np.arange(-0.5, env.cols, 1),
    minor=True,
)

ax.set_yticks(
    np.arange(-0.5, env.rows, 1),
    minor=True,
)

ax.grid(
    which="minor",
    color="gray",
    linewidth=1,
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False,
)

ax.set_xticks(range(env.cols))
ax.set_yticks(range(env.rows))

ax.set_xlabel("Column")
ax.set_ylabel("Row")

path_rows = [position[0] for position in path]
path_cols = [position[1] for position in path]

ax.plot(
    path_cols,
    path_rows,
    color="royalblue",
    marker="o",
    linewidth=2.5,
    markersize=8,
    label="Learned path",
)

ax.scatter(
    env.start[1],
    env.start[0],
    color="green",
    s=180,
    marker="s",
    label="Start",
    zorder=3,
)

ax.scatter(
    env.goal[1],
    env.goal[0],
    color="red",
    s=180,
    marker="*",
    label="Goal",
    zorder=3,
)

for index, (row, col) in enumerate(path):
    if index == 0:
        continue

    ax.text(
        col,
        row,
        str(index),
        ha="center",
        va="center",
        fontsize=9,
        color="navy",
    )

ax.set_title(
    f"Q-Learning Maze Solution\n"
    f"Success: {success} "
    f"Steps: {len(actions)} "
    f"Reward: {total_reward}"
)

ax.legend()
ax.set_aspect("equal")

plt.tight_layout()
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURE_PATH, dpi=150)
plt.show()

env.close()

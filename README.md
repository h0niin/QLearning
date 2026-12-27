# Q-Learning

Q-Learning through a custom maze, plus the Taxi and FrozenLake environments from Gymnasium. It also includes a Gradio playground hosted on huggingface spaces.

**Live demo:** [Q-Learning Playground on Hugging Face Spaces](https://huggingface.co/spaces/h0niin/QLearning)

## Project overview

The agent learns to reach the goal using trial and error, rewards, penalties, and epsilon-greedy exploration.

The 2 extra environments from Gymnasium's Toy Text collection:

- **Taxi-v4** — the agent picks up a passenger and drops them at the requested destination.
- **FrozenLake-v1** — the agent navigates from the start to the goal while avoiding holes.

`src/qlearning/` contains the reusable Q-Learning agent and custom Maze environment.

The `gradio/` directory is self-contained, uploaded directly to Hugging Face Spaces without depending on the rest of this repository.

## Installation

Run commands from the repository root.

```bash
uv sync
```

Run project commands with `uv run`, as shown below.

or, using pip

Create and activate a virtual environment, then install the dependencies and the local package:

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
```

### Maze

```bash
# Train the Maze agent and save its Q-table/results
uv run python -m scripts.maze.train_maze

# Evaluate the saved Maze Q-table
uv run python -m scripts.maze.eval_maze
```
<!--additionally, 
```bash
# Compare a random agent with the trained agent
uv run python -m scripts.maze.compare_agents

# Run reward-structure experiments
uv run python -m scripts.maze.experiment_rewards

# Run hyperparameter experiments
uv run python -m scripts.maze.experiment_hyperparameters

# Visualize the learned Maze path
uv run python -m scripts.maze.visualize_maze
```-->

### Taxi

```bash
# Train the Taxi agent
uv run python -m scripts.taxi.train_taxi

# Evaluate the saved Taxi Q-table
uv run python -m scripts.taxi.eval_taxi
```

### FrozenLake

```bash
# Train the FrozenLake agent
uv run python -m scripts.frozenlake.train_frozenlake

# Evaluate the saved FrozenLake Q-table
uv run python -m scripts.frozenlake.eval_frozenlake
```

### Where generated files go

The scripts are configured to keep generated files organized:

- Q-tables: `artifacts/q_tables/`
<!--- Experiment CSV files: `reports/experiments/`
- Figures: `reports/figures/`
- Demonstration GIFs, when generated: `reports/demos/`-->

## Gradio app 

The Gradio app is separate from the standalone scripts. It is self-contained inside `gradio/`.

Checkout the gradio [README](gradio/README.md) for running the app locally or visit the deployed one here:

**[Open the live Q-Learning Playground](https://huggingface.co/spaces/h0niin/QLearning)**


## Reports and results

The `reports/` directory contains the write-up and experiment outputs:

Checkout [`reports/technical_report.md`](reports/technical_report.md) explaining Q-Learning, the reward system, algorithm implementation, hyperparameter choices, experiments and observations.

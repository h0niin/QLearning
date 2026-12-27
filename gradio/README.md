# Q-Learning Playground

An interactive Q-Learning demo built with Gradio.

**Live Space:** [h0niin/QLearning](https://huggingface.co/spaces/h0niin/QLearning)

## Environments

- **Maze**: custom 6×6 grid maze.
- **Taxi-v4**: Gymnasium's Taxi environment.
- **FrozenLake-v1**: Gymnasium's FrozenLake environment.

## What you can do

- Choose Maze, Taxi, or FrozenLake.
- Set the number of training episodes and maximum steps per episode.
- Change the learning rate, discount factor, epsilon decay, and random seed.
- Configure the Maze movement, collision, and goal rewards.
- Train a fresh Q-Learning agent.
- Evaluate the trained policy.
- Generate an MP4 replay from the newly trained Q-table.
- View training and evaluation summaries.

## Files

- `app.py` - Gradio interface and event handlers.
- `training.py` - training loop.
- `replay.py` - evaluation and replay generation.
- `environments.py` - environment creation and helper functions.
- `q_learning.py` - Q-Learning agent.
- `maze_env.py` - custom Maze environment.

## Run locally

```bash
uv sync
uv run app.py
```

or, using pip

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt

python app.py
```

Open the URL printed by Gradio, usually http://127.0.0.1:7860

## Use the hosted Space

Open the deployed app:

**[https://huggingface.co/spaces/h0niin/QLearning](https://huggingface.co/spaces/h0niin/QLearning)**

Choose an environment, adjust the settings, click **train**, then use **evaluate & generate replay** to evaluate the newly trained agent and create a replay.

For the Maze environment, the reward settings are available in the Maze reward settings accordion.

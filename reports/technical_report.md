# Technical Report: Q-Learning for Maze Navigation

## Introduction

Can an AI agent learn to navigate a maze without being explicitly told which path to take? The agent starts without knowledge of the correct path. It observes its current state, selects an action, receives a reward or penalty, and updates its estimates of future rewards.

The main task is a fixed, grid-based maze. Q-Learning is used to learn a policy that reaches the goal while avoiding obstacles and unnecessary movement. Training behaviour is examined through episode rewards, episode lengths, success rates, and a visualization of the learned path. Additional experiments examine the effect of changing the reward structure and selected hyperparameters.

The repository also contains Taxi and FrozenLake demonstrations. The experiments and visualizations discussed in this report focus on the custom Maze environment.

## Maze Environment

### Grid and state representation

The custom environment is a fixed 6 × 6 grid. Each cell corresponds to one discrete state. The start is at `(0, 0)` and the goal is at `(5, 5)`.

A cell at row `r` and column `c` is mapped to a state number using:

```math
s = r * cols + c
```

Since there are 6 rows and 6 columns, the environment has 36 possible state identifiers, from 0 to 35.

### Maze layout

```text
S  .  #  .  #  .
.  .  #  .  .  .
.  .  #  .  #  .
.  .  #  .  #  .
.  .  .  .  #  .
.  .  #  .  #  G
```

- `S`: starting cell `(0, 0)`
- `G`: goal cell `(5, 5)`
- `#`: obstacle
- `.`: traversable cell

The environment has 26 traversable cells, including the start and goal. The maze is deterministic: an action in a given cell always has the same outcome.

### Action space

The agent has four possible actions:

| Action | Movement | Change in position |
|---:|---|---|
| 0 | Up | `(-1, 0)` |
| 1 | Down | `(+1, 0)` |
| 2 | Left | `(0, -1)` |
| 3 | Right | `(0, +1)` |

If an action would move the agent outside the grid or into an obstacle, the agent remains in its current cell and receives the collision penalty.

### Reward system

| Event | Reward |
|---|---:|
| Valid movement that does not reach the goal | -1 |
| Collision with an obstacle or outer boundary | -5 |
| Reaching the goal | +20 |

The negative movement reward encourages the agent to avoid taking unnecessarily long routes. The collision penalty discourages actions that attempt to move into obstacles or outside the grid. The positive goal reward encourages successful navigation.

For the 16-step path shown in the learned-path visualization, the agent receives 15 ordinary movement rewards and one goal reward:

```math
15(-1) + 20 = 5
```

This matches the reward of `5` shown in that visualization.

## Q-Learning Algorithm

Q-Learning is a model-free reinforcement learning algorithm. It learns an estimate of the expected future return for taking an action in a particular state. These estimates are stored in a Q-table.

For this maze, the Q-table has 36 rows, one for each state, and 4 columns, one for each action.

Initially, all Q-values are zero. As the agent interacts with the environment, the values are updated using the observed reward and the estimated value of the next state.

### Q-value update

The update rule is:

```math
Q(s,a) = Q(s,a) + alpha * (r + gamma * max(Q(s',a')) - Q(s,a))
```

Where:

- s: current state
- a: action taken
- r: reward received
- s': next state
- alpha: learning rate
- gamma: discount factor
- max(Q(s',a')): highest estimated value among the actions available from the next state

The learning rate controls how much a new update changes the previous estimate. 
The discount factor controls the importance of future rewards relative to immediate rewards.

### Epsilon-greedy action selection

The agent uses epsilon-greedy action selection to balance exploration and exploitation.

- With probability (epsilon), the agent selects a random action. This is exploration.
- With probability (1-epsilon), it selects the action with the highest Q-value for the current state. This is exploitation.

At the beginning of training, epsilon is set to 1.0, so the agent explores. Epsilon is reduced after episodes according to:

```python
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

As epsilon decreases, the agent increasingly uses what it has learned. The minimum epsilon prevents exploration from being eliminated completely.

## Training Configuration

The supplied training-results plot shows a 5,000-episode training run. The principal settings represented by the project configuration are:

| Parameter | Value |
|---|---:|
| Training episodes | 5,000 |
| Maximum steps per episode | 100 |
| Learning rate (\(\alpha\)) | 0.9 |
| Discount factor (\(\gamma\)) | 0.95 |
| Initial epsilon | 1.0 |
| Epsilon decay | 0.9995 |
| Minimum epsilon | 0.01 |
| Movement reward | -1 |
| Collision reward | -5 |
| Goal reward | +20 |

The training plot shows epsilon decreasing from 1.0 to approximately 0.08 over the 5,000 episodes. The agent therefore continues to have some probability of exploring at the end of the displayed run.

During training, episode reward, steps taken, and whether the goal was reached are recorded. The plotted reward and step curves include a 100-episode moving average to make the overall trend easier to see.

## Training Results and Learning Behaviour

The supplied [`training_results`](#training-results) figure contains four plots: episode rewards, steps per episode, success rate over a 100-episode window, and epsilon.

### Episode rewards

At the beginning of training, episode rewards are strongly negative and highly variable. This is expected when the agent is exploring without a learned route. It can spend many steps moving inefficiently or attempting invalid actions.

As training progresses, the 100-episode moving average improves. It rises from a strongly negative value towards positive rewards. This indicates that the agent is learning behaviour that reaches the goal with fewer unnecessary actions and collisions.

### Steps per episode

The moving-average number of steps decreases as training progresses. Early episodes often approach the 100-step limit. Later episodes generally require far fewer actions, with the curve settling around the mid-teens.

This is consistent with the learned route shown in the maze visualization, which reaches the goal in 16 steps.

### Success rate

The 100-episode-window success-rate curve rises sharply during early training and reaches 100% at approximately the first thousand episodes. It remains at 100% for the remainder of the displayed run.

This suggests that the agent learns a reliable route well before all 5,000 training episodes are completed.

### Exploration rate

Epsilon decreases smoothly during training. The reduction in random action selection allows the agent to transition from broad exploration to more frequent use of its learned Q-values.

### Interpretation

Together, the plots show the expected learning pattern for this task:

1. Early training has poor and variable returns because actions are mostly exploratory.
2. Rewards improve as useful state-action values are learned.
3. Episode lengths decrease as the agent finds more direct routes.
4. The rolling success rate reaches 100% and remains there in the displayed training run.

The supplied plots support the conclusion that the agent learned an effective policy for this fixed, deterministic maze.

## Evaluation: Random Agent vs Q-Learning Agent

The supplied [`agent_comparison`](#agent-comparison) figure compares a random policy with the trained Q-Learning policy using four metrics:

- Success rate
- Average episode reward
- Average episode steps
- Steps in successful episodes

The chart indicates the following approximate values.
| Metric | Random agent | Q-Learning agent |
|---|---:|---:|
| Success rate | 1% | 100% |
| Average episode reward | -240 | +5 |
| Average episode steps | 100 | 16 |
| Steps in successful episodes | 90 | 16 |

The random agent rarely reaches the goal and generally uses most of the available steps. The trained agent reaches the goal consistently and follows a 16-step route.

This comparison illustrates the difference between selecting actions without a learned policy and selecting actions using the learned Q-table.

## Learned Maze Path

The supplied [`maze_learned_path`](#learned-maze-path-figure) figure shows a successful evaluation episode:

- Success: `True`
- Steps: `16`
- Total reward: `5`

The route starts at `(0, 0)`, travels down the first column, moves right along row 4, travels upward through column 3, moves right along row 1, and then travels down the last column to the goal at `(5, 5)`.

The path avoids all obstacles. Its reward is consistent with the baseline reward structure: 15 movement steps at -1 and a final goal transition at +20.

The route is an example of the greedy policy extracted from the learned Q-table by selecting the action with the largest Q-value in each visited state.

## Reward Structure Experiments

Five reward configurations were included in `experiments/reward_experiments.csv`. The recorded results are:

| Configuration | Movement reward | Collision reward | Goal reward | Success rate | Average reward | Successful average steps |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | -1 | -5 | 20 | 100% | 5 | 16 |
| Mild collision penalty | -1 | -1 | 20 | 100% | 5 | 16 |
| Strong collision penalty | -1 | -10 | 20 | 100% | 5 | 16 |
| No movement penalty | 0 | -5 | 20 | 100% | 20 | 16 |
| Larger goal reward | -1 | -5 | 50 | 100% | 35 | 16 |

### Collision penalty

Changing the collision penalty from -1 to -10 did not change the recorded evaluation results. Every configuration achieved a 100% success rate, with an average of 16 steps in successful episodes and an average reward of 5.

This is likely because the learned successful route does not collide with obstacles or boundaries. The collision reward therefore does not contribute to the return along that route. This does not mean collision penalties are generally irrelevant; they can still affect learning while the agent is exploring or when it follows a route that contains collisions.

### Movement penalty

Removing the movement penalty changed the average reward from 5 to 20 while the successful route remained 16 steps.

With zero reward for ordinary movement and +20 for reaching the goal, a successful 16-step route receives +20. The success rate and successful episode length did not change in this experiment.

### Goal reward

Increasing the goal reward from +20 to +50 changed the average reward from 5 to 35. The route length remained 16 steps.

The increase is consistent with the reward calculation: 15 ordinary movement steps at -1 and a final goal reward of +50 produce a total of 35.

### Reward experiment conclusion

For the tested configurations, all agents achieved the same recorded success rate and successful path length. The experiments therefore show a clear effect on the numerical return but do not show a change in final navigation performance.

The collision penalty experiment is also limited by the fact that the evaluated successful route avoids collisions.

## Hyperparameter Experiments

The supplied `hyperparameter_experiments.csv` contains nine configurations. The experiments vary one parameter at a time while keeping the other two at their baseline values.

### Tested configurations

| Parameter varied | Tested values | Other settings held constant |
|---|---|---|
| Learning rate (alpha) | 0.1, 0.5, 0.9 | gamma=0.95, epsilon decay = 0.9995 |
| Discount factor (gamma) | 0.80, 0.95, 0.99 | alpha=0.9, epsilon decay = 0.9995 |
| Epsilon decay | 0.9900, 0.9950, 0.9995 | alpha=0.9, gamma=0.95 |

### Recorded results

All nine configurations recorded the same metrics:

| Metric | Result for every configuration |
|---|---:|
| Training success rate | 100% |
| Evaluation success rate | 100% |
| Average reward | 5 |
| Successful average steps | 16 |

### Interpretation

Within the tested ranges and under the recorded experimental conditions, changing the learning rate, discount factor, or epsilon decay did not change the final recorded evaluation metrics.

This indicates that the task was solvable across all tested configurations. It does not establish that these hyperparameters are interchangeable in general. The maze is deterministic, the agent has a relatively small discrete state-action space, and the training run is long enough for all tested configurations to reach the same measured outcome.

The results also do not show whether the configurations learned at the same speed. The CSV records final training and evaluation metrics, rather than a separate learning curve for every configuration. A comparison of learning speed would require episode-level results for each configuration.

## Hyperparameter Choices

The main training configuration uses:

- **Learning rate = 0.9:** A high learning rate gives new experience substantial influence on the Q-values. It was retained as the baseline because it achieved the recorded successful result.
- **Discount factor = 0.95:** This gives significant weight to future rewards, which is useful because reaching the goal is more valuable than the immediate movement reward.
- **Epsilon decay = 0.9995:** This gradually reduces random exploration over the 5,000-episode training run.
- **Initial epsilon = 1.0:** The agent begins by exploring rather than relying on uninitialized Q-values.
- **Minimum epsilon = 0.01:** A small exploration probability is retained as a lower bound.

The experiment results show that other tested values also reached the same final metrics lol.

## 15. Conclusion

So yes, a Q-Learning agent CAN learn to navigate a fixed grid maze through trial and error using uses a discrete state representation, 4 movement actions, an epsilon-greedy exploration strategy, and a reward system that penalizes movement and collisions while rewarding goal completion.

The training visualization shows episode rewards improving, episode lengths decreasing, and the rolling success rate reaching 100%. The learned-path visualization records a successful 16-step route with a total reward of 5 under the baseline reward settings.

The random-agent comparison also shows a large performance difference between random actions and the learned greedy policy. Reward experiments show that changing the movement and goal rewards changes the numerical return.

Overall, the results support the conclusion that Q-Learning successfully learned an effective policy for this fixed, deterministic maze. The experiments also show why evaluation should consider not only final success, but learning speed, consistency across seeds, and performance on different environments.

---

## Figures

### Agent comparison

![Random agent versus Q-Learning agent comparison](figures/agent_comparison.png)

### Learned maze path figure

![Learned 16-step maze path](figures/maze_learned_path.png)

### Training results

![Episode rewards, steps, success rate, and epsilon](figures/training_results.png)

### Before Training (Random Agent)

- no learned knowledge of the maze.
- selects actions randomly and does not have a strategy for reaching the goal.

![Before training](demos/before_training.gif)

### After Training (Q-Learning Agent)

- uses the learned Q-table to select actions.
- follows the learned policy to navigate the maze and reach the target.

![After training](demos/after_training.gif)

## Experimental data files

The numerical experiment tables are retained separately:

- `experiments/reward_experiments.csv`
- `experiments/hyperparameter_experiments.csv`

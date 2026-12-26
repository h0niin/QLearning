
import gymnasium as gym
from gymnasium import spaces


class GridMazeEnv(gym.Env):
    """
    fixed grid maze environment.

    Actions:
        0 = Up
        1 = Down
        2 = Left
        3 = Right
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None, step_reward=-1, collision_reward=-5, goal_reward=20):
        super().__init__()

        self.rows = 6
        self.cols = 6
        self.start = (0, 0)
        self.goal = (5, 5)
        self.obstacles = {
            (0, 2),
            (1, 2),
            (2, 2),
            (2, 4),
            (3, 1),
            (3, 2),
            (4, 4)
        }

        self.step_reward = step_reward
        self.collision_reward = collision_reward
        self.goal_reward = goal_reward

        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Discrete(self.rows * self.cols)

        # MAP -> action : movement
        self._action_to_direction = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }

        self.position = self.start
        self.steps = 0

    # NEXT STATE
    def _get_obs(self):
        row, col = self.position
        return row * self.cols + col

    # INFO
    def _get_info(self):
        row, col = self.position
        goal_row, goal_col = self.goal
        return {
            "position": self.position,
            "goal": self.goal,
            "steps": self.steps,
            "distance_to_goal": (abs(row - goal_row) + abs(col - goal_col))
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.position = self.start
        self.steps = 0
        return self._get_obs(), self._get_info()

    # Execute an action
    def step(self, action):

        # calculate next pos!
        action = int(action)
        row, col = self.position
        dr, dc = self._action_to_direction[action]
        next_row = row + dr ; next_col = col + dc
        next_position = (next_row, next_col)

        self.steps += 1

        # check wall/obstacles!
        outside_grid = (
            next_row < 0
            or next_row >= self.rows
            or next_col < 0
            or next_col >= self.cols
        )
        hit_obstacle = next_position in self.obstacles
        collision = outside_grid or hit_obstacle

        # reward?!
        reward = self.step_reward
        if collision:
            reward = self.collision_reward
        else:
            self.position = next_position
        terminated = self.position == self.goal
        if terminated:
            reward = self.goal_reward

        # TimeLimit wrapper handles truncation
        truncated = False

        info = self._get_info()
        info["collision"] = collision
        info["reached_goal"] = terminated

        if self.render_mode == "human":
            self.render()

        return (self._get_obs(), reward, terminated, truncated, info)

    def render(self):
        grid = [
            ["." for _ in range(self.cols)]
            for _ in range(self.rows)
        ]

        for row, col in self.obstacles:
            grid[row][col] = "#"

        start_row, start_col = self.start
        grid[start_row][start_col] = "S"

        goal_row, goal_col = self.goal
        grid[goal_row][goal_col] = "G"

        agent_row, agent_col = self.position
        grid[agent_row][agent_col] = "A"

        output = "\n".join(" ".join(row) for row in grid)

        if self.render_mode == "human":
            print(output)
            print()

    def close(self):
        pass

import gymnasium as gym
import numpy as np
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

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, step_reward=-1, collision_reward=-5, goal_reward=20):
        super().__init__()

        self.rows = 6
        self.cols = 6
        self.start = (0, 0)
        self.goal = (5, 5)
        self.obstacles = {
            (0, 2),
            (0, 4),
            (1, 2),
            (2, 2),
            (2, 4),
            (3, 2),
            (3, 4),
            (4, 4),
            (5, 2),
            (5, 4)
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

    # rgb frame for video recording
    def _render_frame(self):
        frame_size = 480
        cell_size = 70
        gap = 6
        margin = (frame_size - (self.rows * cell_size + (self.rows - 1) * gap)) // 2

        background = (248, 250, 252)
        empty_cell = (226, 232, 240)
        obstacle_cell = (51, 65, 85)
        start_cell = (187, 247, 208)
        goal_cell = (253, 230, 138)
        agent_color = (37, 99, 235)
        white = (255, 255, 255)

        frame = np.full(
            (frame_size, frame_size, 3),
            background,
            dtype=np.uint8,
        )

        for row in range(self.rows):
            for col in range(self.cols):
                x1 = margin + col * (cell_size + gap)
                y1 = margin + row * (cell_size + gap)
                x2 = x1 + cell_size
                y2 = y1 + cell_size

                color = empty_cell

                if (row, col) in self.obstacles:
                    color = obstacle_cell
                elif (row, col) == self.start:
                    color = start_cell
                elif (row, col) == self.goal:
                    color = goal_cell

                frame[y1:y2, x1:x2] = color

        # agent => white ring with blue centre
        row, col = self.position
        center_x = margin + col * (cell_size + gap) + cell_size // 2
        center_y = margin + row * (cell_size + gap) + cell_size // 2

        y_coords, x_coords = np.ogrid[:frame_size, :frame_size]
        distance = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2

        frame[distance <= 22 ** 2] = white
        frame[distance <= 16 ** 2] = agent_color

        return frame

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

        if self.render_mode == "human":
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
            print(output)
            print()

    def close(self):
        pass

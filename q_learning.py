import numpy as np


class QLearningAgent:
    def __init__(self,
        num_states, num_actions,
        learning_rate=0.9, discount_factor=0.95,
        epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01,
        seed=None
    ):
        self.num_states = num_states
        self.num_actions = num_actions

        self.alpha = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.rng = np.random.default_rng(seed) if seed is not None else None

        self.q_table = np.zeros((num_states, num_actions))

    def choose_action(self, state, action_space):
        random_value = self.rng.random() if self.rng is not None else np.random.random()
        if random_value < self.epsilon:
            return action_space.sample()
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, terminated):
        old_value = self.q_table[state, action]

        if terminated:
            next_max = 0
        else:
            next_max = np.max(self.q_table[next_state])

        new_value = reward + self.gamma * next_max

        self.q_table[state, action] = ((1 - self.alpha) * old_value + self.alpha * new_value)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save(self, filename):
        np.save(filename, self.q_table)

    def load(self, filename):
        self.q_table = np.load(filename)

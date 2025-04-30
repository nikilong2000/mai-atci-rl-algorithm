# replay_buffer.py
import random
import collections
import numpy as np
import torch
from config import DEVICE


class ReplayBuffer:
    """Standard uniform replay buffer"""

    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        # Store transition elements as numpy arrays for memory efficiency
        state = np.array(state, dtype=np.float32)
        next_state = np.array(next_state, dtype=np.float32)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors
        states = torch.tensor(np.array(states), dtype=torch.float32).to(DEVICE)
        actions = (
            torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(DEVICE)
        )  # Actions need shape [batch_size, 1] for gather
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(
            DEVICE
        )
        dones = (
            torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        )  # Use float for multiplication

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)

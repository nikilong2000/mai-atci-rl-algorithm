# replay_buffer.py
import random
import collections
import numpy as np
import torch
from config import DEVICE


class ReplayBuffer:
    """Standard uniform replay buffer, optimized for image data."""

    def __init__(self, capacity):
        # Use object dtype for the deque to store numpy arrays efficiently
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        # Store states as uint8 to save memory
        state = np.array(state, dtype=np.uint8)
        next_state = np.array(next_state, dtype=np.uint8)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to numpy arrays first
        states_np = np.array(states, dtype=np.uint8)
        next_states_np = np.array(next_states, dtype=np.uint8)
        actions_np = np.array(actions, dtype=np.int64)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=np.float32)  # Use float for multiplication

        # Convert to tensors, normalize image data (uint8 -> float32 and scale)
        states_tensor = torch.tensor(states_np, dtype=torch.float32).to(DEVICE) / 255.0
        next_states_tensor = (
            torch.tensor(next_states_np, dtype=torch.float32).to(DEVICE) / 255.0
        )
        actions_tensor = (
            torch.tensor(actions_np, dtype=torch.long).unsqueeze(1).to(DEVICE)
        )
        rewards_tensor = (
            torch.tensor(rewards_np, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        )
        dones_tensor = (
            torch.tensor(dones_np, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        )

        return (
            states_tensor,
            actions_tensor,
            rewards_tensor,
            next_states_tensor,
            dones_tensor,
        )

    def __len__(self):
        return len(self.buffer)

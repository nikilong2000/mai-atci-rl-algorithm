# per_buffer.py
import random
import numpy as np
import torch
from config import DEVICE, PER_EPSILON, PER_ALPHA, PER_BETA_START, PER_BETA_FRAMES


class SumTree:
    """SumTree for PER, adapted for potentially large state objects."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)  # Stores priorities
        # Use object dtype to store arbitrary Python objects (like numpy arrays)
        self.data = np.zeros(capacity, dtype=object)
        self.write_ptr = 0
        self.n_entries = 0
        self.pending_idx = set()

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        idx = self.write_ptr + self.capacity - 1
        self.pending_idx.add(idx)
        self.data[self.write_ptr] = (
            data  # Store the transition data (tuple of numpy arrays)
        )
        self.update(idx, priority)
        self.write_ptr += 1
        if self.write_ptr >= self.capacity:
            self.write_ptr = 0
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, priority):
        if idx in self.pending_idx:
            self.pending_idx.remove(idx)
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        # Check if data exists (handle potential race condition or empty slots)
        if isinstance(self.data[data_idx], int) and self.data[data_idx] == 0:
            # print(f"Warning: Attempted to retrieve data from empty slot {data_idx} (tree idx {idx})")
            return (idx, self.tree[idx], None)  # Indicate data not found
        return (idx, self.tree[idx], self.data[data_idx])


class PrioritizedReplayBuffer:
    """Prioritized Replay Buffer using SumTree, optimized for image data."""

    def __init__(
        self,
        capacity,
        alpha=PER_ALPHA,
        beta_start=PER_BETA_START,
        beta_frames=PER_BETA_FRAMES,
    ):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta = beta_start
        self.beta_increment = (1.0 - beta_start) / beta_frames if beta_frames > 0 else 0
        self.max_priority = 1.0
        self.beta_steps = 0  # Counter for annealing beta

    def _get_priority(self, td_error):
        return (np.abs(td_error) + PER_EPSILON) ** self.alpha

    def add(self, state, action, reward, next_state, done):
        # Store states as uint8
        state = np.array(state, dtype=np.uint8)
        next_state = np.array(next_state, dtype=np.uint8)
        data = (state, action, reward, next_state, done)
        priority = self.max_priority  # Use max priority for new samples
        self.tree.add(priority, data)

    def sample(self, batch_size):
        batch_data = []
        idxs = []
        priorities = []
        segment = self.tree.total() / batch_size

        # Anneal beta based on number of sampling steps
        self.beta = np.min(
            [1.0, self.beta_start + self.beta_steps * self.beta_increment]
        )
        self.beta_steps += 1

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            (idx, p, data) = self.tree.get(s)

            # Handle cases where data might be None (e.g., buffer not full)
            retry_count = 0
            max_retries = 5  # Avoid infinite loops
            while data is None and retry_count < max_retries:
                s_retry = random.uniform(0, self.tree.total())
                (idx, p, data) = self.tree.get(s_retry)
                retry_count += 1

            if data is None:
                # If still None after retries, something is wrong or buffer too empty
                print(
                    f"Warning: Could not find valid sample after {max_retries} retries. Buffer size: {self.tree.n_entries}"
                )
                # Option 1: Skip this sample (might lead to smaller batch)
                continue
                # Option 2: Sample uniformly (might be complex to implement here)
                # Option 3: Raise error
                # raise RuntimeError("Failed to sample valid data from PER buffer.")

            priorities.append(p)
            batch_data.append(data)
            idxs.append(idx)

        # Recalculate batch size if some samples were skipped
        actual_batch_size = len(batch_data)
        if actual_batch_size == 0:
            return None  # Cannot form a batch

        sampling_probabilities = np.array(priorities) / self.tree.total()
        sampling_probabilities = np.maximum(
            sampling_probabilities, 1e-8
        )  # Avoid division by zero

        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        is_weights /= is_weights.max()  # Normalize weights

        # Unpack batch data
        states, actions, rewards, next_states, dones = zip(*batch_data)

        # Convert to numpy arrays first
        states_np = np.array(states, dtype=np.uint8)
        next_states_np = np.array(next_states, dtype=np.uint8)
        actions_np = np.array(actions, dtype=np.int64)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=np.float32)

        # Convert to tensors, normalize images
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
        weights_tensor = (
            torch.tensor(is_weights, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        )

        return (
            states_tensor,
            actions_tensor,
            rewards_tensor,
            next_states_tensor,
            dones_tensor,
            idxs,
            weights_tensor,
        )

    def update_priorities(self, batch_indices, td_errors):
        priorities = self._get_priority(td_errors)
        if isinstance(priorities, torch.Tensor):
            priorities = priorities.detach().cpu().numpy().flatten()

        for idx, priority in zip(batch_indices, priorities):
            # Ensure priority is a scalar float
            priority_scalar = float(priority)
            self.max_priority = max(self.max_priority, priority_scalar)
            self.tree.update(idx, priority_scalar)

    def __len__(self):
        return self.tree.n_entries

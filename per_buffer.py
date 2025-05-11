import random
import numpy as np
import torch
from config import DEVICE, PER_EPSILON, PER_ALPHA, PER_BETA_START, PER_BETA_FRAMES


class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)  # priorities
        self.data = np.zeros(capacity, dtype=object)  # transitions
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

        if left >= len(self.tree):  # leaf node
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        idx = self.write_ptr + self.capacity - 1
        self.pending_idx.add(idx)  # needing initial priority calc

        self.data[self.write_ptr] = data
        self.update(idx, priority)  # init with max priority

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
        return (idx, self.tree[idx], self.data[data_idx])


class PrioritizedReplayBuffer:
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
        self.beta_increment = (1.0 - beta_start) / beta_frames
        self.max_priority = 1.0

    def _get_priority(self, td_error):
        return (np.abs(td_error) + PER_EPSILON) ** self.alpha

    def add(self, state, action, reward, next_state, done):
        state = np.array(state, dtype=np.float32)
        next_state = np.array(next_state, dtype=np.float32)
        data = (state, action, reward, next_state, done)

        priority = self.max_priority  # Use max priority for new samples
        self.tree.add(priority, data)

    def sample(self, batch_size):
        batch_data = []
        idxs = []
        priorities = []
        segment = self.tree.total() / batch_size

        self.beta = np.min([1.0, self.beta + self.beta_increment])  # beta annealing

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            (idx, p, data) = self.tree.get(s)

            if data == 0:
                s_retry = random.uniform(0, self.tree.total())
                (idx, p, data) = self.tree.get(s_retry)
                if data == 0:
                    print(
                        f"Warning: Could not find valid sample even after retry. Buffer size: {self.tree.n_entries}"
                    )
                    continue

            priorities.append(p)
            batch_data.append(data)
            idxs.append(idx)

        sampling_probabilities = np.array(priorities) / self.tree.total()
        # clamp probabilities to avoid div by 0 or invalid weights
        sampling_probabilities = np.maximum(sampling_probabilities, 1e-8)

        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        is_weights /= is_weights.max()  # Normalize weights

        states, actions, rewards, next_states, dones = zip(*batch_data)
        states = torch.tensor(np.array(states), dtype=torch.float32).to(DEVICE)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(DEVICE)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(
            DEVICE
        )
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        weights = torch.tensor(is_weights, dtype=torch.float32).unsqueeze(1).to(DEVICE)

        return states, actions, rewards, next_states, dones, idxs, weights

    def update_priorities(self, batch_indices, td_errors):
        priorities = self._get_priority(td_errors)
        if isinstance(priorities, torch.Tensor):
            priorities = priorities.detach().cpu().numpy().flatten()

        for idx, priority in zip(batch_indices, priorities):
            self.max_priority = max(self.max_priority, priority)
            self.tree.update(idx, priority)

    def __len__(self):
        return self.tree.n_entries

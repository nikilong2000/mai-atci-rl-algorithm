# dqn_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random

from network import QNetwork
from replay_buffer import ReplayBuffer
from per_buffer import PrioritizedReplayBuffer
from config import (
    DEVICE,
    GAMMA,
    LR,
    TARGET_UPDATE_FREQ,
    BATCH_SIZE,
    BUFFER_CAPACITY,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY_STEPS,
    PER_ALPHA,
    PER_BETA_START,
    PER_BETA_FRAMES,
    FRAME_STACK,
    LEARNING_STARTS,
)  # Added LEARNING_STARTS


class DQNAgent:
    def __init__(
        self, input_shape, action_dim, use_per=True
    ):  # Changed state_dim to input_shape
        self.input_shape = input_shape
        self.action_dim = action_dim
        self.use_per = use_per

        # Networks (using input_shape for CNN)
        self.q_network = QNetwork(input_shape, action_dim).to(DEVICE)
        self.target_network = QNetwork(input_shape, action_dim).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(), lr=LR, eps=1.5e-4
        )  # Added epsilon for Adam stability (common in Atari)

        # Replay Buffer
        if self.use_per:
            # Pass beta_frames from config
            self.buffer = PrioritizedReplayBuffer(
                BUFFER_CAPACITY,
                alpha=PER_ALPHA,
                beta_start=PER_BETA_START,
                beta_frames=PER_BETA_FRAMES,
            )
        else:
            self.buffer = ReplayBuffer(BUFFER_CAPACITY)

        # Epsilon-greedy strategy parameters
        self.epsilon = EPSILON_START
        self.epsilon_end = EPSILON_END
        # Calculate decay rate based on total steps
        self.epsilon_decay_rate = (EPSILON_START - EPSILON_END) / EPSILON_DECAY_STEPS

        # Counters
        self.learn_step_counter = 0  # Counts learning steps
        self.total_steps = 0  # Counts environment steps

    def select_action(self, state, evaluation=False):
        """Select action using epsilon-greedy policy. Input state is numpy array."""
        self.total_steps += 1  # Increment total steps here or in main loop

        # Epsilon decay (linear decay per step)
        self.epsilon = max(
            self.epsilon_end,
            EPSILON_START
            - self.epsilon_decay_rate * max(0, self.total_steps - LEARNING_STARTS),
        )

        if evaluation or random.random() > self.epsilon:
            with torch.no_grad():
                # Convert state (numpy uint8) to normalized float tensor
                state_np = np.array(state, dtype=np.float32)
                state_tensor = (
                    torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                    / 255.0
                )
                q_values = self.q_network(state_tensor)
                action = q_values.argmax(dim=1).item()
        else:
            action = random.randrange(self.action_dim)
        return action

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in the replay buffer. State/next_state are numpy arrays."""
        self.buffer.add(state, action, reward, next_state, done)

    # No need for separate update_epsilon if decay happens in select_action based on total_steps

    def learn(self):
        """Sample batch, compute loss, update Q-network, and update priorities for PER."""
        # Only start learning after collecting enough random samples
        if self.total_steps < LEARNING_STARTS or len(self.buffer) < BATCH_SIZE:
            return None  # Return None or 0 loss if not learning

        # Sample batch from buffer
        if self.use_per:
            sample_result = self.buffer.sample(BATCH_SIZE)
            # Handle case where sampling might fail (e.g., buffer issues)
            if sample_result is None:
                print("Learning step skipped: Failed to sample from PER buffer.")
                return None
            states, actions, rewards, next_states, dones, indices, weights = (
                sample_result
            )
        else:
            states, actions, rewards, next_states, dones = self.buffer.sample(
                BATCH_SIZE
            )
            weights = torch.ones_like(rewards).to(DEVICE)  # Uniform weights

        # --- Calculate Target Q values (Double DQN) ---
        with torch.no_grad():
            next_q_values_current_net = self.q_network(next_states)
            best_next_actions = next_q_values_current_net.argmax(1).unsqueeze(1)
            next_q_values_target_net = self.target_network(next_states)
            next_q_values = next_q_values_target_net.gather(1, best_next_actions)
            target_q_values = rewards + (GAMMA * next_q_values * (1 - dones))

        # --- Calculate Current Q values ---
        current_q_values = self.q_network(states).gather(1, actions)

        # --- Compute Loss (using Huber loss often preferred for stability) ---
        td_errors = target_q_values - current_q_values
        # loss = (weights * F.mse_loss(current_q_values, target_q_values, reduction='none')).mean()
        loss = (
            weights
            * F.smooth_l1_loss(
                current_q_values, target_q_values, reduction="none", beta=1.0
            )
        ).mean()  # Huber loss

        # --- Optimize the Q-Network ---
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping (important for stability in Atari)
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        # --- Update Priorities (for PER) ---
        if self.use_per:
            abs_td_errors = td_errors.abs().detach().cpu().numpy()
            self.buffer.update_priorities(indices, abs_td_errors)

        # --- Update Target Network ---
        self.learn_step_counter += 1
        if self.learn_step_counter % TARGET_UPDATE_FREQ == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()  # Return loss value for logging

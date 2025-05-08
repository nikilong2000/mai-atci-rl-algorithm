# dqn_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import os
import datetime
import glob

from network import QNetwork
from replay_buffer import ReplayBuffer
from per_buffer import PrioritizedReplayBuffer
from config import (
    ENV_NAME,
    DEVICE,
    GAMMA,
    LR_STANDARD,
    LR_PER,
    TARGET_UPDATE_FREQ,
    BATCH_SIZE,
    BUFFER_CAPACITY,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY_STEPS,
    USE_PER,
    PER_ALPHA,
    PER_BETA_START,
    PER_BETA_FRAMES,
)


class DQNAgent:
    def __init__(self, state_dim, action_dim, use_per=USE_PER):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_per = use_per

        # Networks
        self.q_network = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_network = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # Target network is only for inference

        # Replay Buffer
        if self.use_per:
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=LR_PER)
            self.buffer = PrioritizedReplayBuffer(
                BUFFER_CAPACITY,
                alpha=PER_ALPHA,
                beta_start=PER_BETA_START,
                beta_frames=PER_BETA_FRAMES,
            )  # Adjust beta_frames based on learning steps
        else:
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=LR_STANDARD)
            self.buffer = ReplayBuffer(BUFFER_CAPACITY)

        # Epsilon-greedy strategy parameters
        self.epsilon = EPSILON_START
        self.epsilon_end = EPSILON_END
        # Calculate decay rate based on steps, not episodes
        self.epsilon_decay_rate = (EPSILON_START - EPSILON_END) / EPSILON_DECAY_STEPS

        # Counters
        self.learn_step_counter = 0

    def select_action(self, state, evaluation=False):
        """Select action using epsilon-greedy policy"""
        # Decay epsilon based on steps (call this externally maybe?)
        # self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay_rate)

        if evaluation or random.random() > self.epsilon:
            with torch.no_grad():
                state_tensor = (
                    torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                )
                q_values = self.q_network(state_tensor)
                action = q_values.argmax(dim=1).item()  # Get action with max Q-value
        else:
            action = random.randrange(self.action_dim)  # Select random action
        return action

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in the replay buffer"""
        # Note: For PER, we add with max priority initially. Priority is updated after learning.
        self.buffer.add(state, action, reward, next_state, done)

    def update_epsilon(self):
        """Call this once per environment step"""
        self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay_rate)

    def learn(self):
        """Sample batch, compute loss, update Q-network, and update priorities for PER"""
        if len(self.buffer) < BATCH_SIZE:
            return  # Not enough samples yet

        # Sample batch from buffer
        if self.use_per:
            states, actions, rewards, next_states, dones, indices, weights = (
                self.buffer.sample(BATCH_SIZE)
            )
        else:
            states, actions, rewards, next_states, dones = self.buffer.sample(
                BATCH_SIZE
            )
            weights = torch.ones_like(rewards).to(
                DEVICE
            )  # Uniform weights if not using PER

        # --- Calculate Target Q values ---
        with torch.no_grad():
            # Use Double DQN: Select best action using current Q-network, evaluate with target network
            next_q_values_current_net = self.q_network(next_states)  # Q(s', a; theta)
            best_next_actions = next_q_values_current_net.argmax(1).unsqueeze(
                1
            )  # a* = argmax_a Q(s', a; theta)

            next_q_values_target_net = self.target_network(
                next_states
            )  # Q(s', a; theta_target)
            # Get Q-value of the best action selected by current network from the target network
            next_q_values = next_q_values_target_net.gather(
                1, best_next_actions
            )  # Q(s', a*; theta_target)

            # Compute target Q: R + gamma * Q_target(s', argmax_a Q(s',a; theta)) * (1-done)
            target_q_values = rewards + (GAMMA * next_q_values * (1 - dones))

        # --- Calculate Current Q values ---
        # Q(s, a; theta) for the actions actually taken
        current_q_values = self.q_network(states).gather(1, actions)

        # --- Compute Loss ---
        # TD Error: target_Q - current_Q
        td_errors = target_q_values - current_q_values

        # Apply Importance Sampling weights for PER
        # Loss = Mean( IS_weights * (TD_Error)^2 )  --- Using MSE loss here
        loss = (
            weights * F.mse_loss(current_q_values, target_q_values, reduction="none")
        ).mean()
        # Or using Huber loss (less sensitive to outliers):
        # loss = (weights * F.smooth_l1_loss(current_q_values, target_q_values, reduction='none')).mean()

        # --- Optimize the Q-Network ---
        self.optimizer.zero_grad()
        loss.backward()
        # Optional: Gradient clipping
        # torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        # --- Update Priorities (for PER) ---
        if self.use_per:
            # Use absolute TD errors for priority update
            abs_td_errors = td_errors.abs().detach().cpu().numpy()
            self.buffer.update_priorities(indices, abs_td_errors)

        # --- Update Target Network ---
        self.learn_step_counter += 1
        if self.learn_step_counter % TARGET_UPDATE_FREQ == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    # Ensure 'import datetime' is present at the top of your dqn_agent.py file.
    # Also, ensure 'ENV_NAME' and 'DEVICE' are imported from your 'config' module.
    # e.g.:
    # import datetime
    # from config import ENV_NAME, DEVICE

    def save_model(self, directory="models", filename="dqn_agent"):
        """Saves the state dictionaries of the policy and target networks."""
        # ENV_NAME and DEVICE are used here, ensure they are accessible (e.g., from config import)
        env_specific_dir = os.path.join(directory, ENV_NAME)
        os.makedirs(env_specific_dir, exist_ok=True)  # Create dir if it doesn't exist

        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        filename_with_timestamp = f"{timestamp}_{filename}"

        policy_net_path = os.path.join(
            env_specific_dir, f"{filename_with_timestamp}_policy.pth"
        )
        target_net_path = os.path.join(
            env_specific_dir, f"{filename_with_timestamp}_target.pth"
        )

        torch.save(self.q_network.state_dict(), policy_net_path)
        torch.save(self.target_network.state_dict(), target_net_path)
        print(f"Model saved: {policy_net_path} and {target_net_path}")

    def load_model(self, directory="models", filename="dqn_agent"):
        """Loads the state dictionaries into the policy and target networks."""
        env_specific_dir = os.path.join(directory, ENV_NAME)

        policy_files = glob.glob(
            os.path.join(env_specific_dir, f"*_{filename}_policy.pth")
        )
        target_files = glob.glob(
            os.path.join(env_specific_dir, f"*_{filename}_target.pth")
        )
        print(f"Found policy files: {policy_files}")
        print(f"Found target files: {target_files}")

        # Pick the most recent match (or first if timestamps not ordered)
        policy_net_path = policy_files[-1] if policy_files else ""
        target_net_path = target_files[-1] if target_files else ""

        if os.path.exists(policy_net_path) and os.path.exists(target_net_path):
            self.q_network.load_state_dict(
                torch.load(policy_net_path, map_location=DEVICE)
            )
            self.target_network.load_state_dict(
                torch.load(target_net_path, map_location=DEVICE)
            )
            self.q_network.eval()  # Set to evaluation mode
            self.target_network.eval()  # Set to evaluation mode
            print(f"Model loaded: {policy_net_path} and {target_net_path}")
        else:
            if not os.path.exists(env_specific_dir):
                print(f"Model directory {env_specific_dir} does not exist.")
            else:
                print(
                    f"Could not find model files in {env_specific_dir} with stem '{filename}'."
                )
                print(
                    f"  Expected policy network at: {policy_net_path} (Found: {os.path.exists(policy_net_path)})"
                )
                print(
                    f"  Expected target network at: {target_net_path} (Found: {os.path.exists(target_net_path)})"
                )

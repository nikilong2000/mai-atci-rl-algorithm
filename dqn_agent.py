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

        self.q_network = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_network = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        if self.use_per:
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=LR_PER)
            self.buffer = PrioritizedReplayBuffer(
                BUFFER_CAPACITY,
                alpha=PER_ALPHA,
                beta_start=PER_BETA_START,
                beta_frames=PER_BETA_FRAMES,
            )
        else:
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=LR_STANDARD)
            self.buffer = ReplayBuffer(BUFFER_CAPACITY)

        self.epsilon = EPSILON_START
        self.epsilon_end = EPSILON_END
        self.epsilon_decay_rate = (EPSILON_START - EPSILON_END) / EPSILON_DECAY_STEPS
        self.learn_step_counter = 0

    def select_action(self, state, evaluation=False):
        if evaluation or random.random() > self.epsilon:
            with torch.no_grad():
                state_tensor = (
                    torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                )
                q_values = self.q_network(state_tensor)
                action = q_values.argmax(dim=1).item()  # action from max Q-value
        else:
            action = random.randrange(self.action_dim)  # random action
        return action

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.add(state, action, reward, next_state, done)

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay_rate)

    def learn(self):
        if len(self.buffer) < BATCH_SIZE:
            return  # not enough samples yet

        if self.use_per:
            states, actions, rewards, next_states, dones, indices, weights = (
                self.buffer.sample(BATCH_SIZE)
            )
        else:
            states, actions, rewards, next_states, dones = self.buffer.sample(
                BATCH_SIZE
            )
            weights = torch.ones_like(rewards).to(DEVICE)

        with torch.no_grad():
            next_q_values_current_net = self.q_network(next_states)
            best_next_actions = next_q_values_current_net.argmax(1).unsqueeze(1)
            next_q_values_target_net = self.target_network(next_states)
            next_q_values = next_q_values_target_net.gather(1, best_next_actions)
            target_q_values = rewards + (GAMMA * next_q_values * (1 - dones))

        current_q_values = self.q_network(states).gather(1, actions)

        td_errors = target_q_values - current_q_values
        loss = (
            weights * F.mse_loss(current_q_values, target_q_values, reduction="none")
        ).mean()

        # optimise the network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.use_per:
            abs_td_errors = td_errors.abs().detach().cpu().numpy()
            self.buffer.update_priorities(indices, abs_td_errors)

        self.learn_step_counter += 1
        if self.learn_step_counter % TARGET_UPDATE_FREQ == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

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

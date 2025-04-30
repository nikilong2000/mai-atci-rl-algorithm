# main.py
import gymnasium as gym
import torch
import numpy as np
import time
import random
from collections import deque

from dqn_agent import DQNAgent
from config import *  # Import all hyperparameters
from utils import plot_rewards


def set_seed(seed):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed(seed)
    #     torch.cuda.manual_seed_all(seed)
    #     torch.backends.cudnn.deterministic = True
    #     torch.backends.cudnn.benchmark = False


def train(agent, env, num_episodes=NUM_EPISODES):
    """Trains the DQN agent."""
    episode_rewards = []
    total_steps = 0
    print(f"Starting training for {num_episodes} episodes on {DEVICE}...")
    print(f"Using PER: {agent.use_per}")

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        steps_in_episode = 0

        for step in range(MAX_STEPS_PER_EPISODE):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.store_transition(state, action, reward, next_state, done)

            # Learn (update network)
            agent.learn()

            # Update epsilon after each step
            agent.update_epsilon()

            state = next_state
            episode_reward += reward
            total_steps += 1
            steps_in_episode += 1

            if done:
                break

        episode_rewards.append(episode_reward)

        if episode % LOG_INTERVAL == 0:
            avg_reward = np.mean(episode_rewards[-LOG_INTERVAL:])
            print(
                f"Episode {episode}/{num_episodes} | Avg Reward (Last {LOG_INTERVAL}): {avg_reward:.2f} | Epsilon: {agent.epsilon:.3f} | Steps: {total_steps}"
            )

    print("Training finished.")
    return episode_rewards


if __name__ == "__main__":
    set_seed(SEED)

    # Create environment
    # Handle newer gym versions potentially needing render_mode specified
    try:
        env = gym.make(ENV_NAME)
    except TypeError:
        env = gym.make(ENV_NAME, render_mode=None)  # Or "human" for visualization

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    results = {}
    training_times = {}

    # --- Experiment 1: Standard DQN ---
    print("\n--- Running Standard DQN ---")
    start_time = time.time()
    agent_standard = DQNAgent(state_dim, action_dim, use_per=False)
    rewards_standard = train(agent_standard, env, num_episodes=NUM_EPISODES)
    end_time = time.time()
    results["Standard DQN"] = rewards_standard
    training_times["Standard DQN"] = end_time - start_time
    print(f"Standard DQN Training Time: {training_times['Standard DQN']:.2f} seconds")

    # --- Experiment 2: PER DQN ---
    print("\n--- Running PER DQN ---")
    # Reset environment and seed for fair comparison if desired (or continue training in same env)
    set_seed(SEED)
    try:
        env = gym.make(ENV_NAME)  # Recreate env or just reset
    except TypeError:
        env = gym.make(ENV_NAME, render_mode=None)
    state, _ = env.reset()

    start_time = time.time()
    # Make sure PER_BETA_FRAMES in config relates to total env steps expected
    # Adjust beta_frames in agent init if needed, e.g., based on NUM_EPISODES * average steps
    estimated_total_steps = NUM_EPISODES * 200  # Rough estimate for CartPole
    agent_per = DQNAgent(state_dim, action_dim, use_per=True)
    # Potentially adjust beta annealing steps here if needed based on estimate
    # agent_per.buffer.beta_increment = (1.0 - PER_BETA_START) / estimated_total_steps

    rewards_per = train(agent_per, env, num_episodes=NUM_EPISODES)
    end_time = time.time()
    results["PER DQN"] = rewards_per
    training_times["PER DQN"] = end_time - start_time
    print(f"PER DQN Training Time: {training_times['PER DQN']:.2f} seconds")

    env.close()

    # --- Compare Results ---
    print("\n--- Comparison ---")
    print(f"Training Time (Standard): {training_times['Standard DQN']:.2f}s")
    print(f"Training Time (PER):      {training_times['PER DQN']:.2f}s")

    # Plot results
    plot_rewards(results)

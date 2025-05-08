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
from tabulate import tabulate
import config


def set_seed(seed):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def train(agent, env, num_episodes=NUM_EPISODES):
    """Trains the DQN agent."""
    episode_rewards = []
    total_steps = 0
    print(f"Starting training for {num_episodes} episodes on {DEVICE}...")
    try:

        hyperparams = []
        for key, value in vars(config).items():
            if not key.startswith("__") and not isinstance(value, type(config)):
                hyperparams.append([key, value])
        print("Hyperparameters:")
        print(tabulate(hyperparams, headers=["Parameter", "Value"], tablefmt="pretty"))
        print("-" * 30)
    except ImportError:
        print("Tabulate library not found. Skipping hyperparameter printing.")
        print("Install it with: pip install tabulate")
    print(f"Using PER: {agent.use_per}")

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        steps_in_episode = 0

        for step in range(env.spec.max_episode_steps):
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

    if RENDER:
        env = gym.make(ENV_NAME, render_mode="human")
    else:
        env = gym.make(ENV_NAME, render_mode=None)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    results = {}
    training_times = {}

    agent_standard_ran = False
    agent_per_ran = False

    # # --- Experiment 1: Standard DQN ---
    # print("\n--- Running Standard DQN ---")
    # start_time = time.time()
    # agent_standard = DQNAgent(state_dim, action_dim, use_per=False)
    # rewards_standard = train(agent_standard, env, num_episodes=NUM_EPISODES)
    # end_time = time.time()
    # results["Standard DQN"] = rewards_standard
    # training_times["Standard DQN"] = end_time - start_time
    # print(f"Standard DQN Training Time: {training_times['Standard DQN']:.2f} seconds")
    # agent_standard.save_model(
    #     filename="dqn_standard_agent"
    # )  # Save the standard DQN agent
    # agent_standard_ran = True

    # # --- Experiment 2: PER DQN ---
    # print("\n--- Running PER DQN ---")
    # # Reset environment and seed for fair comparison if desired (or continue training in same env)
    # set_seed(SEED)
    # try:
    #     env = gym.make(ENV_NAME)  # Recreate env or just reset
    # except TypeError:
    #     env = gym.make(ENV_NAME, render_mode=None)
    # state, _ = env.reset()

    # start_time = time.time()
    # # Make sure PER_BETA_FRAMES in config relates to total env steps expected
    # # Adjust beta_frames in agent init if needed, e.g., based on NUM_EPISODES * average steps
    # estimated_total_steps = NUM_EPISODES * 200  # Rough estimate for CartPole
    # agent_per = DQNAgent(state_dim, action_dim, use_per=True)
    # # Potentially adjust beta annealing steps here if needed based on estimate
    # # agent_per.buffer.beta_increment = (1.0 - PER_BETA_START) / estimated_total_steps

    # rewards_per = train(agent_per, env, num_episodes=NUM_EPISODES)
    # end_time = time.time()
    # results["PER DQN"] = rewards_per
    # training_times["PER DQN"] = end_time - start_time
    # print(f"PER DQN Training Time: {training_times['PER DQN']:.2f} seconds")
    # agent_per.save_model(filename="dqn_per_agent")  # Save the PER DQN agent
    # agent_per_ran = True

    # env.close()

    # --- Compare Results ---
    print("\n--- Comparison ---")
    if agent_standard_ran:
        print(f"Training Time (Standard): {training_times['Standard DQN']:.2f}s")

    if agent_per_ran:
        print(f"Training Time (PER):      {training_times['PER DQN']:.2f}s")

    # Plot results
    if agent_standard_ran and agent_per_ran:
        plot_rewards(results)

    # --- Example: Load and Render Trained Agent ---
    print("\n--- Loading and Rendering Trained Agent ---")

    # Choose which agent to load, e.g., "dqn_standard_agent" or "dqn_per_agent"
    agent_to_load_filename = "dqn_standard_agent"
    # agent_to_load_filename = "dqn_per_agent"

    # Create a new environment for rendering
    render_env = gym.make(ENV_NAME, render_mode="human")
    state_dim_render = render_env.observation_space.shape[0]
    action_dim_render = render_env.action_space.n

    # Instantiate a new agent (ensure parameters match the saved one, e.g., use_per)
    # For simplicity, assuming you know if the saved agent used PER or not.
    # You might want to save this info along with the model or infer from filename.
    use_per_for_loaded_agent = "per" in agent_to_load_filename
    loaded_agent = DQNAgent(
        state_dim_render, action_dim_render, use_per=use_per_for_loaded_agent
    )
    loaded_agent.load_model(filename=agent_to_load_filename)

    # Set epsilon to a small value for greedy action selection during evaluation
    loaded_agent.epsilon = 0.01  # Or 0 for purely greedy

    num_render_episodes = 5
    for episode in range(num_render_episodes):
        state, _ = render_env.reset()
        done = False
        total_reward = 0
        print(f"Rendering Episode {episode + 1}")
        while not done:
            # render_env.render() # This might not be needed if render_mode="human" handles it
            action = loaded_agent.select_action(state)  # Use the loaded agent
            next_state, reward, terminated, truncated, _ = render_env.step(action)
            done = terminated or truncated
            state = next_state
            total_reward += reward
            time.sleep(0.01)  # Slow down rendering a bit
        print(f"Episode {episode + 1} finished with reward: {total_reward}")

    render_env.close()

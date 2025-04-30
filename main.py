# main.py

import gymnasium as gym
from utils import make_atari_env  # Make sure to import your function
import torch
import numpy as np
import time
import random  # Import random for seeding

from dqn_agent import DQNAgent
from config import *  # Import all hyperparameters
from utils import make_atari_env, plot_rewards  # Import Atari env maker


def set_seed(seed, env=None):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Might impact performance, but ensures reproducibility
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # Seed the environment action space if needed
    # if env is not None:
    #     env.action_space.seed(seed)


def train(agent, env, run_name="Experiment"):
    """Trains the DQN agent on Atari."""
    print(f"\n--- Starting Run: {run_name} ---")
    print(f"Environment: {ENV_NAME}, Device: {DEVICE}, Use PER: {agent.use_per}")
    print(f"Total Frames: {TOTAL_FRAMES}, Learning Starts: {LEARNING_STARTS}")

    start_time = time.time()
    episode_rewards = []
    episode_steps_list = []
    total_steps = 0
    episode = 0
    best_eval_reward = -np.inf  # Track best evaluation reward
    last_log_step = 0
    last_eval_step = 0

    state, info = env.reset(
        seed=SEED + episode
    )  # Seed env for each episode run if desired

    while total_steps < TOTAL_FRAMES:
        episode_reward = 0
        steps_in_episode = 0
        episode_start_time = time.time()

        # --- Run Single Episode ---
        while True:
            # Select action using agent's policy
            action = agent.select_action(
                state
            )  # Epsilon decay happens inside select_action now

            # Execute action in environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_steps += 1
            steps_in_episode += 1

            # Store transition (use the original state before potential modification by wrappers)
            # Ensure state and next_state are numpy arrays here
            agent.store_transition(state, action, reward, next_state, done)

            # Learn (if past LEARNING_STARTS)
            loss = agent.learn()  # learn() handles the LEARNING_STARTS check

            state = next_state
            episode_reward += reward

            # --- Logging ---
            if total_steps % LOG_INTERVAL_STEPS == 0 and total_steps > last_log_step:
                avg_reward = (
                    np.mean([r for s, r in episode_rewards[-20:]])
                    if episode_rewards
                    else 0.0
                )  # Avg reward of last 20 logged eps
                elapsed_time = time.time() - start_time
                steps_per_sec = (total_steps - last_log_step) / (
                    elapsed_time
                    - (
                        last_log_step_time
                        if "last_log_step_time" in locals()
                        else start_time
                    )
                )
                print(
                    f"Steps: {total_steps}/{TOTAL_FRAMES} | Avg Reward (Last 20 eps): {avg_reward:.2f} | Epsilon: {agent.epsilon:.3f} | Loss: {loss if loss else 0:.4f} | SPS: {steps_per_sec:.0f} | Time: {elapsed_time:.1f}s"
                )
                last_log_step = total_steps
                last_log_step_time = time.time()

            # --- Evaluation ---
            if total_steps % EVAL_INTERVAL_STEPS == 0 and total_steps > last_eval_step:
                eval_reward = evaluate(
                    agent, ENV_NAME, num_episodes=5, seed=SEED + total_steps
                )  # Evaluate the agent
                print(
                    f"--- Evaluation at step {total_steps}: Avg Reward = {eval_reward:.2f} ---"
                )
                if eval_reward > best_eval_reward:
                    print(
                        f"New best evaluation reward ({eval_reward:.2f} > {best_eval_reward:.2f})! Saving model..."
                    )
                    # Save the Q-network's state dictionary
                    save_path = f"{run_name}_best_model.pth"
                    torch.save(agent.q_network.state_dict(), save_path)
                    print(f"Model saved to {save_path}")
                    best_eval_reward = eval_reward
                # Prevent re-evaluation if loop continues without incrementing total_steps significantly
                last_eval_step = (
                    total_steps + 1
                )  # Ensure it doesn't re-evaluate immediately

            if done:
                episode += 1
                # Store episode results based on total steps reached
                episode_rewards.append((total_steps, episode_reward))
                episode_steps_list.append(steps_in_episode)
                episode_duration = time.time() - episode_start_time
                # Optional: Log episode end
                # print(f"Episode {episode} finished | Reward: {episode_reward:.2f} | Steps: {steps_in_episode} | Duration: {episode_duration:.1f}s")

                # Reset environment for next episode
                state, info = env.reset()
                break  # Exit inner episode loop

            # Break outer loop if total frames reached
            if total_steps >= TOTAL_FRAMES:
                break

    # --- End of Training ---
    total_training_time = time.time() - start_time
    print(f"\nTraining finished for {run_name}.")
    print(f"Total Steps: {total_steps}, Total Episodes: {episode}")
    print(f"Total Training Time: {total_training_time:.2f} seconds")

    return episode_rewards  # Return list of (step, reward) tuples


# --- Evaluation Function ---
def evaluate(agent, env_name, num_episodes=5, seed=123):
    """Evaluates the agent's performance with a greedy policy."""
    print(f"--- Starting Evaluation ({num_episodes} episodes) ---")
    # Use a separate environment instance for evaluation
    eval_env = make_atari_env(env_name, frame_stack=FRAME_STACK, seed=seed)
    # set_seed(seed, eval_env) # Optional: Seed eval env if needed

    all_rewards = []
    for i in range(num_episodes):
        state, _ = eval_env.reset()
        episode_reward = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.select_action(state, evaluation=True)  # Use greedy policy
            state, reward, terminated, truncated, _ = eval_env.step(action)
            episode_reward += reward
        all_rewards.append(episode_reward)
        print(f"  Eval Episode {i+1}/{num_episodes} | Reward: {episode_reward:.2f}")

    eval_env.close()
    avg_reward = np.mean(all_rewards)
    print(f"--- Evaluation Complete: Avg Reward = {avg_reward:.2f} ---")
    return avg_reward


if __name__ == "__main__":
    # --- Create Environment ---
    env = make_atari_env(ENV_NAME, frame_stack=FRAME_STACK, seed=SEED)
    input_shape = (
        env.observation_space.shape
    )  # Should be (FRAME_STACK, height, width) e.g. (4, 84, 84)
    action_dim = env.action_space.n
    print(f"Environment: {ENV_NAME}")
    print(f"Observation Shape: {input_shape}, Action Space Size: {action_dim}")

    results = {}
    training_times = {}

    # --- Experiment 1: Standard DQN ---
    set_seed(SEED, env)  # Reset seed before each run
    agent_standard = DQNAgent(input_shape, action_dim, use_per=False)
    start_run_time = time.time()
    rewards_standard = train(agent_standard, env, run_name="Standard_DQN")
    end_run_time = time.time()
    results["Standard DQN"] = rewards_standard
    training_times["Standard DQN"] = end_run_time - start_run_time

    # --- Experiment 2: PER DQN ---
    # Important: Re-create or reset env and agent for a fair comparison
    env.close()  # Close the previous env instance
    env = make_atari_env(ENV_NAME, frame_stack=FRAME_STACK, seed=SEED)  # Recreate env
    set_seed(SEED, env)  # Reset seed
    agent_per = DQNAgent(input_shape, action_dim, use_per=True)
    start_run_time = time.time()
    rewards_per = train(agent_per, env, run_name="PER_DQN")
    end_run_time = time.time()
    results["PER DQN"] = rewards_per
    training_times["PER DQN"] = end_run_time - start_run_time

    env.close()

    # --- Compare Results ---
    print("\n--- Final Comparison ---")
    print(f"Training Time (Standard): {training_times['Standard DQN']:.2f}s")
    print(f"Training Time (PER):      {training_times['PER DQN']:.2f}s")

    # Plot results (adapting plot function to handle (step, reward) tuples)
    plot_rewards(
        results, window=50, title=f"Training Rewards on {ENV_NAME}"
    )  # Smooth over last 50 episodes/data points

# utils.py
import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym
import ale_py


# Check if using newer gymnasium experimental wrappers or older stable_baselines3/gym wrappers
try:
    # Newer Gymnasium separation (might need pip install gymnasium[other])
    from gymnasium.wrappers import GrayScaleObservation, ResizeObservation, FrameStack

    # Common wrappers often needed for Atari, might be in different places
    # depending on gym/gymnasium version and installed extras
    # These might be in gym.wrappers or custom implementations are common
    from gymnasium.wrappers import AtariPreprocessing

    ATARI_WRAPPERS_AVAILABLE = True

except ImportError:
    print("Warning: Standard Atari wrappers not found in expected location.")
    print("Ensure gymnasium[atari] is installed or check wrapper locations.")
    ATARI_WRAPPERS_AVAILABLE = False

    # Define dummy wrappers or raise error if essential ones are missing
    class AtariPreprocessing:  # Dummy if not found
        def __init__(self, env, **kwargs):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)

    class GrayScaleObservation:  # Dummy
        def __init__(self, env, **kwargs):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)

    class ResizeObservation:  # Dummy
        def __init__(self, env, **kwargs):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)

    class FrameStack:  # Dummy
        def __init__(self, env, **kwargs):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)


def make_atari_env(env_id, frame_stack=4, seed=None):
    """Creates and wraps an Atari environment."""
    gym.register_envs(ale_py)

    # Note: render_mode='human' is slow for training, use None or 'rgb_array'
    # env = gym.make(env_id, render_mode=None, obs_type='grayscale') # Some envs accept obs_type
    env = gym.make(env_id, render_mode=None)

    if seed is not None:
        env.reset(seed=seed)  # Set seed for reproducibility if needed in env itself

    # Apply standard Atari preprocessing
    # scale=True normalizes observations to [0,1], terminal_on_life_loss=True treats loss of life as episode end
    env = AtariPreprocessing(
        env,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale=False,
        terminal_on_life_loss=True,
    )

    # Frame stacking
    env = FrameStack(env, num_stack=frame_stack)

    # Note: AtariPreprocessing already handles Grayscale and Resize.
    # If NOT using AtariPreprocessing, you would manually add:
    # env = GrayScaleObservation(env) # Convert to grayscale
    # env = ResizeObservation(env, shape=(84, 84)) # Resize
    # Apply other wrappers like ClipRewardEnv, FireResetEnv etc. if needed, often included in AtariPreprocessing

    return env


def plot_rewards(results, window=100, title="Training Rewards Comparison"):
    """Plots training rewards for multiple experiments."""
    plt.figure(figsize=(12, 6))
    for name, rewards_list in results.items():
        # rewards_list is now potentially a list of (step, reward) tuples
        if rewards_list and isinstance(rewards_list[0], tuple):
            steps, rewards = zip(*rewards_list)
            # Smooth rewards over episodes/time steps
            if len(rewards) >= window:
                moving_avg = np.convolve(
                    rewards, np.ones(window) / window, mode="valid"
                )
                plt.plot(steps[window - 1 :], moving_avg, label=f"{name} (MA {window})")
            else:
                plt.plot(
                    steps, rewards, label=f"{name} (Raw)", alpha=0.6
                )  # Plot raw if too few points
        else:  # Original format (list of episode rewards)
            steps = np.arange(len(rewards_list))
            if len(rewards_list) >= window:
                moving_avg = np.convolve(
                    rewards_list, np.ones(window) / window, mode="valid"
                )
                plt.plot(steps[window - 1 :], moving_avg, label=f"{name} (MA {window})")
            else:
                plt.plot(steps, rewards_list, label=f"{name} (Raw)", alpha=0.6)

    plt.xlabel("Environment Steps")  # Changed label
    plt.ylabel("Episode Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    # plt.yscale('log') # Optional: use log scale if rewards vary greatly
    plt.show()

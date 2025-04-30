# utils.py
import matplotlib.pyplot as plt
import numpy as np


def plot_rewards(results, window=100):
    """Plots training rewards for multiple experiments.
    Args:
        results (dict): Dictionary where keys are experiment names (str)
                        and values are lists of episode rewards.
        window (int): Smoothing window size for moving average.
    """
    plt.figure(figsize=(12, 6))
    for name, rewards in results.items():
        t = np.arange(len(rewards))
        # Calculate moving average
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(t[window - 1 :], moving_avg, label=f"{name} (MA {window})")
        # Optional: Plot raw rewards too (can be noisy)
        # plt.plot(rewards, label=name + ' Raw', alpha=0.3)

    plt.xlabel("Episode")
    plt.ylabel("Episode Reward")
    plt.title("Training Rewards Comparison")
    plt.legend()
    plt.grid(True)
    plt.show()

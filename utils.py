import matplotlib.pyplot as plt
import numpy as np


def plot_rewards(results, window=100):
    plt.figure(figsize=(12, 6))
    for name, rewards in results.items():
        t = np.arange(len(rewards))
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(t[window - 1 :], moving_avg, label=f"{name} (MA {window})")

    plt.xlabel("Episode")
    plt.ylabel("Episode Reward")
    plt.title("Training Rewards Comparison")
    plt.legend()
    plt.grid(True)
    plt.show()

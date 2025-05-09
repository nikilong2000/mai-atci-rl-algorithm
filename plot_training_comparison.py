# plot_training_comparison.py
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import argparse  # Added for command-line arguments


def parse_log_file(log_path):
    """Parses a log.txt file to extract training times."""
    times = {}
    try:
        with open(log_path, "r") as f:
            for line in f:
                if "Training Time (Standard):" in line:
                    # Regex to find a float or int number followed by 's'
                    match = re.search(r"(\d+\.?\d*)s", line)
                    if match:
                        times["Standard DQN"] = float(match.group(1))
                elif "Training Time (PER):" in line:
                    # Regex to find a float or int number followed by 's'
                    match = re.search(r"(\d+\.?\d*)s", line)
                    if match:
                        times["PER DQN"] = float(match.group(1))
    except FileNotFoundError:
        print(f"Warning: Log file not found at {log_path}")
        return None
    except Exception as e:
        print(f"Error parsing log file {log_path}: {e}")
        return None

    # Return times only if at least one was found
    if "Standard DQN" in times or "PER DQN" in times:
        return times
    return None


def plot_single_environment_times(env_name):
    """
    Generates a bar plot for the training times of a single specified environment.
    """
    models_dir = "models"
    log_file_path = os.path.join(models_dir, env_name, "log.txt")

    if not os.path.exists(log_file_path):
        print(
            f"Error: Log file not found for environment '{env_name}' at {log_file_path}"
        )
        return

    parsed_times = parse_log_file(log_file_path)

    if not parsed_times:
        print(
            f"No training time data found in {log_file_path} for environment '{env_name}'."
        )
        return

    labels = []
    times = []
    colors = []

    if "Standard DQN" in parsed_times:
        labels.append("Standard DQN")
        times.append(parsed_times["Standard DQN"])
        colors.append("C0")  # Default blue
    if "PER DQN" in parsed_times:
        labels.append("PER DQN")
        times.append(parsed_times["PER DQN"])
        colors.append("C1")  # Default orange

    if not times:
        print(f"No 'Standard DQN' or 'PER DQN' times found for {env_name}.")
        return

    x = np.arange(len(labels))
    width = 0.5  # Width for single environment bars

    fig, ax = plt.subplots(figsize=(8, 6))
    rects = ax.bar(x, times, width, color=colors)

    ax.set_ylabel("Training Time (seconds)")
    ax.set_title(f"Training Time Comparison for {env_name}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(rects, labels)  # Add legend based on plotted bars

    ax.bar_label(rects, padding=3, fmt="%.2f")

    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    fig.tight_layout()
    plt.show()


def plot_training_times_main():
    """
    Main function to find log files, parse training times,
    and generate a comparison bar plot.
    """
    models_dir = "models"
    environments_data = {}

    if not os.path.isdir(models_dir):
        print(
            f"Error: Directory '{models_dir}' not found. Make sure this script is run from the project root."
        )
        return

    for env_name_candidate in os.listdir(models_dir):
        env_path = os.path.join(models_dir, env_name_candidate)
        if os.path.isdir(env_path):
            log_file_path = os.path.join(env_path, "log.txt")
            if os.path.exists(log_file_path):
                print(f"Processing log for environment: {env_name_candidate}")
                parsed_times = parse_log_file(log_file_path)
                if parsed_times:
                    environments_data[env_name_candidate] = parsed_times
                else:
                    print(f"No training time data found in {log_file_path}")
            else:
                print(f"Warning: log.txt not found in {env_path}")

    if not environments_data:
        print("No training time data found across all environments to plot.")
        return

    env_names = list(environments_data.keys())
    # Ensure consistent ordering for plotting
    env_names.sort()

    standard_times = [
        environments_data[env].get("Standard DQN", 0) for env in env_names
    ]
    per_times = [environments_data[env].get("PER DQN", 0) for env in env_names]

    x = np.arange(len(env_names))  # the label locations
    width = 0.35  # the width of the bars

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )  # Adjusted figure size for better readability
    rects1 = ax.bar(
        x - width / 2,
        standard_times,
        width,
        label="Standard DQN",
        color="C0",  # Default blue
    )
    rects2 = ax.bar(
        x + width / 2, per_times, width, label="PER DQN", color="C1"  # Default orange
    )

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison by Environment")
    ax.set_xticks(x)
    ax.set_xticklabels(
        env_names, rotation=45, ha="right"
    )  # Rotate labels if many environments
    ax.legend()

    # Add labels on top of bars
    ax.bar_label(rects1, padding=3, fmt="%.2f")
    ax.bar_label(rects2, padding=3, fmt="%.2f")

    ax.grid(True, axis="y", linestyle="--", alpha=0.7)
    fig.tight_layout()  # Adjust layout to prevent labels from overlapping
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot training time comparisons for DQN agents."
    )
    parser.add_argument(
        "--environment",
        type=str,
        help="Specify a single environment name (e.g., CartPole-v1) to plot its times.",
        default=None,
    )
    args = parser.parse_args()

    if args.environment:
        plot_single_environment_times(args.environment)
    else:
        plot_training_times_main()

# Project Structure

```bash
atci_rl_algorithm/
├── config.py # Hyperparameters and settings
├── dqn_agent.py # DQN Agent class (handles learning logic)
├── main.py # Main script to run experiments and compare agents
├── network.py # Q-Network definition (PyTorch model)
├── per_buffer.py # Prioritised Experience Replay Buffer (SumTree + PER class)
├── plot_training_comparison.py # Script to generate comparison plots from saved training data
├── replay_buffer.py # Standard Replay Buffer class
└── utils.py # Utility functions (e.g., plotting)
```

# How to Run

Please first create a virtual environment with Python version `3.12.1` and install the required libraries via `pip install -r requirements.txt`.

## Training Agents

Executing `python main.py` will start the training process for different Deep Q-Network (DQN) agent configurations. By default, it trains:

1. A DQN agent using a standard Experience Replay Buffer.
2. A DQN agent using a Prioritised Experience Replay (PER) Buffer.

The script will run these trainings for a specified number of episodes on a given environment (e.g., CartPole-v1 or MountainCar-v0, configurable in `config.py`). During training, performance metrics such as episode rewards and training times are logged. The trained models and performance data are typically saved to disk for later analysis.

## Generating Comparison Plots

To generate wall-clock time comparison bar plots from the saved training data, run the `plot_training_comparison.py` script. You need to specify the environment for which the data was collected.

For example, to create plots for the MountainCar-v0 environment:
`python plot_training_comparison.py --environment MountainCar-v0`

This will generate and save plots comparing the training times of the different agent configurations.

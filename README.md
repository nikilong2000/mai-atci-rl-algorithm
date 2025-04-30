# Project Structure

atci_rl_algorithm/
├── main.py # Main script to run experiments and compare
├── dqn_agent.py # DQN Agent class (handles learning logic)
├── network.py # Q-Network definition (PyTorch model)
├── replay_buffer.py # Standard Replay Buffer class
├── per_buffer.py # Prioritized Experience Replay Buffer (SumTree + PER class)
├── utils.py # Utility functions (e.g., plotting)
└── config.py # Hyperparameters and settings

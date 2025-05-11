import torch


# # === CartPole-v1 ===
# ENV_NAME = "CartPole-v1"
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# SEED = 42
# RENDER = False
# NUM_EPISODES = 600
# LOG_INTERVAL = 20

# # --- DQN Agent ---
# GAMMA = 0.99
# LR_STANDARD = 5e-4
# LR_PER = 2.5e-4
# TARGET_UPDATE_FREQ = 100
# BATCH_SIZE = 64
# EPSILON_START = 1.0
# EPSILON_END = 0.01
# EPSILON_DECAY_STEPS = 10000

# # --- Replay Buffer ---
# BUFFER_CAPACITY = 50000

# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True
# PER_ALPHA = 0.6
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 10000
# PER_EPSILON = 1e-5


# # === MountainCar-v0 ===
ENV_NAME = "MountainCar-v0"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
RENDER = False
NUM_EPISODES = 7000
LOG_INTERVAL = 50

# --- DQN Agent ---
GAMMA = 0.99
LR_STANDARD = 5e-4
LR_PER = 2.5e-4
TARGET_UPDATE_FREQ = 1000
BATCH_SIZE = 64
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 500000

# --- Replay Buffer ---
BUFFER_CAPACITY = 50000

# --- Prioritized Experience Replay (PER) ---
USE_PER = True
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_FRAMES = 500000
PER_EPSILON = 1e-5


# # === LunarLander-v3 ===
# ENV_NAME = "LunarLander-v3"
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# SEED = 42
# RENDER = False
# NUM_EPISODES = 5000
# LOG_INTERVAL = 50

# # --- DQN Agent ---
# GAMMA = 0.99
# LR_STANDARD = 5e-4
# LR_PER = 1e-4
# TARGET_UPDATE_FREQ = 500
# BATCH_SIZE = 64
# EPSILON_START = 1.0
# EPSILON_END = 0.01
# EPSILON_DECAY_STEPS = 200000

# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000

# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True
# PER_ALPHA = 0.6
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 200000
# PER_EPSILON = 1e-5

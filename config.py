# config.py
import torch

# --- General ---
ENV_NAME = "CartPole-v1"
DEVICE = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
SEED = 42
NUM_EPISODES = 300  # Number of episodes to train for
MAX_STEPS_PER_EPISODE = 500  # Max steps before truncating episode
LOG_INTERVAL = 20  # Print log every N episodes

# --- DQN Agent ---
GAMMA = 0.99  # Discount factor
LR = 1e-3  # Learning rate for Adam optimizer
TARGET_UPDATE_FREQ = 100  # How often to update target network (steps)
BATCH_SIZE = 64  # Batch size for sampling from buffer
EPSILON_START = 1.0  # Starting exploration rate
EPSILON_END = 0.05  # Final exploration rate
EPSILON_DECAY_STEPS = 10000  # How many steps to decay epsilon over

# --- Replay Buffer ---
BUFFER_CAPACITY = 10000  # Max size of the replay buffer

# --- Prioritized Experience Replay (PER) ---
USE_PER = True  # Flag in DQNAgent init to select buffer type
PER_ALPHA = 0.6  # Priority exponent (0=uniform, 1=full priority)
PER_BETA_START = 0.4  # Initial importance sampling exponent
PER_BETA_FRAMES = 20000  # Steps over which to anneal beta to 1.0
PER_EPSILON = 1e-5  # Small value added to TD error for priority

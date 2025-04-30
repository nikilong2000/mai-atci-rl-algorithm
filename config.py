# config.py
import torch

# --- General ---
ENV_NAME = "ALE/SpaceInvaders-v5"  # Changed Environment
DEVICE = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
SEED = 42
# Training duration is often measured in steps/frames for Atari
TOTAL_FRAMES = 2_000_000  # Example total frames (adjust as needed)
# NUM_EPISODES is less critical now, training stops based on frames
LOG_INTERVAL_STEPS = 2000  # Log progress every N environment steps
EVAL_INTERVAL_STEPS = 100000  # Evaluate agent periodically

# --- DQN Agent ---
GAMMA = 0.99
LR = 1e-4  # Lower learning rate typical for Atari
TARGET_UPDATE_FREQ = 1000  # Less frequent target updates (steps)
BATCH_SIZE = 32  # Smaller batch size typical for Atari
LEARNING_STARTS = 20000  # Steps to collect random data before learning starts
EPSILON_START = 1.0
EPSILON_END = 0.01  # Lower final epsilon
# Decay epsilon over many more steps for Atari
EPSILON_DECAY_STEPS = 100_000  # Adjusted decay steps

# --- Replay Buffer ---
BUFFER_CAPACITY = 100_000  # Much larger buffer for Atari

# --- Prioritized Experience Replay (PER) ---
# USE_PER = True/False # Set this in main.py during agent creation
PER_ALPHA = 0.6  # Priority exponent (0=uniform, 1=full priority)
PER_BETA_START = 0.4  # Initial importance sampling exponent
# Anneal beta over the course of training (e.g., up to TOTAL_FRAMES)
PER_BETA_FRAMES = TOTAL_FRAMES  # Anneal over total training frames
PER_EPSILON = 1e-5  # Small value added to TD error for priority

# --- Atari Specific ---
FRAME_STACK = 4  # Number of frames to stack for state representation

# config.py
import torch

# --- General ---
ENV_NAME = "MountainCar-v0"  # CHANGED Environment Name
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
RENDER = False
# MountainCar often requires more episodes
NUM_EPISODES = 5000  # INCREASED episodes (adjust as needed)
MAX_STEPS_PER_EPISODE = 200  # Default for MountainCar-v0 is 200, usually no need to set explicitly unless overriding
LOG_INTERVAL = 50  # ADJUSTED log interval

# ### OLD START
# # --- DQN Agent ---
# GAMMA = 0.99
# LR = 1e-3                 # May need tuning (1e-3 or 5e-4 are common starts)
# TARGET_UPDATE_FREQ = 100  # Update target network every N *learning steps* (keep similar)
# BATCH_SIZE = 64
# LEARNING_STARTS = 1000    # Keep similar start threshold
# EPSILON_START = 1.0
# EPSILON_END = 0.05        # Can try slightly higher like 0.1 if it gets stuck
# # Decay over more total steps due to potentially longer episodes / more episodes needed
# EPSILON_DECAY_STEPS = 100000 # ADJUSTED (e.g., ~1000 eps * ~150 steps/ep = 150k steps total -> decay over reasonable portion)

# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000   # INCREASED buffer size might help with sparse rewards

# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True # Set this in main.py
# PER_ALPHA = 0.6
# PER_BETA_START = 0.4
# # Anneal beta over a similar timeframe as epsilon decay
# PER_BETA_FRAMES = 100000   # ADJUSTED to match epsilon decay steps
# PER_EPSILON = 1e-5
# ### OLD END

### SET2 NEW
# --- DQN Agent ---
GAMMA = 0.99
LR = 5e-4  # Keep decreased LR
TARGET_UPDATE_FREQ = 500  # Keep increased Target Update Freq
BATCH_SIZE = 64
LEARNING_STARTS = 1000
EPSILON_START = 1.0
EPSILON_END = 0.01  # *** INCREASED Final Epsilon ***
EPSILON_DECAY_STEPS = 200000  # *** INCREASED Decay Steps (Slower Decay) ***
# --- Replay Buffer ---
BUFFER_CAPACITY = 100000
# --- Prioritized Experience Replay (PER) ---
USE_PER = True  # Or False
PER_ALPHA = 0.6  # Aggressiveness of prioritisation 0.6 is common value
PER_BETA_START = 0.4
PER_BETA_FRAMES = 200000  # *** Match Epsilon Decay ***
PER_EPSILON = 1e-5


# ### SET1
# # --- DQN Agent ---
# GAMMA = 0.99
# LR = 5e-4                 # *** DECREASED LR ***
# TARGET_UPDATE_FREQ = 500  # *** INCREASED Target Update Freq (Slower Updates) ***
# BATCH_SIZE = 64
# LEARNING_STARTS = 1000
# EPSILON_START = 1.0
# EPSILON_END = 0.05
# EPSILON_DECAY_STEPS = 100000 # Keep epsilon decay the same for now
# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000
# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True # Or False, try both with these settings
# PER_ALPHA = 0.6
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 100000
# PER_EPSILON = 1e-5


# ### SET2
# # --- DQN Agent ---
# GAMMA = 0.99
# LR = 5e-4  # Keep decreased LR
# TARGET_UPDATE_FREQ = 500  # Keep increased Target Update Freq
# BATCH_SIZE = 64
# LEARNING_STARTS = 1000
# EPSILON_START = 1.0
# EPSILON_END = 0.1  # *** INCREASED Final Epsilon ***
# EPSILON_DECAY_STEPS = 200000  # *** INCREASED Decay Steps (Slower Decay) ***
# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000
# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True  # Or False
# PER_ALPHA = 0.6
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 200000  # *** Match Epsilon Decay ***
# PER_EPSILON = 1e-5


# ### SET3
# # --- DQN Agent ---
# GAMMA = 0.99
# LR = 2.5e-4               # *** FURTHER DECREASED LR ***
# TARGET_UPDATE_FREQ = 1000 # *** FURTHER INCREASED Target Update Freq ***
# BATCH_SIZE = 64
# LEARNING_STARTS = 1000
# EPSILON_START = 1.0
# EPSILON_END = 0.05        # Back to standard end
# EPSILON_DECAY_STEPS = 150000 # Moderate decay duration
# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000
# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True # Or False
# PER_ALPHA = 0.6
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 150000   # Match Epsilon Decay
# PER_EPSILON = 1e-5

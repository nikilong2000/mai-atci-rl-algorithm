# config.py
import torch

ENV_NAME = "CartPole-v1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
RENDER = False  # Set to True to render the first agent, and the loaded agent at the end
NUM_EPISODES = 600  # CartPole usually solves well within this many episodes
LOG_INTERVAL = 20  # Log more frequently for shorter runs
RENDER_DELAY = 0.01  # Delay for rendering the loaded agent

# --- DQN Agent ---
GAMMA = 0.99
LR_STANDARD = 5e-4  # A common LR for standard DQN on CartPole
LR_PER = 2.5e-4  # PER might benefit from a slightly lower LR than standard
TARGET_UPDATE_FREQ = 100  # Update target net more frequently for faster learning
BATCH_SIZE = 64
LEARNING_STARTS = 500  # Start learning earlier, after ~ a few episodes
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = (
    10000  # Epsilon decays over ~50-100 episodes (avg ~100-200 steps/ep)
)

# --- Replay Buffer ---
BUFFER_CAPACITY = 50000  # Smaller buffer is often sufficient for CartPole

# --- Prioritized Experience Replay (PER) ---
USE_PER = True  # This is a global default, overridden in main.py for each agent
PER_ALPHA = 0.6  # Standard value for priority exponent
PER_BETA_START = 0.4  # Standard start for IS weight annealing
PER_BETA_FRAMES = 10000  # Beta anneals over a similar duration to epsilon decay
# Crucial to set this much lower for CartPole than LunarLander
PER_EPSILON = 1e-5  # Small constant for priority calculation


# # --- General ---
# # ENV_NAME = "CartPole-v1"  # not really working with current per implementation
# # ENV_NAME = "MountainCar-v0"
# ENV_NAME = "LunarLander-v3"
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# SEED = 42
# RENDER = False
# # MountainCar often requires more episodes
# NUM_EPISODES = 5000  # INCREASED episodes (adjust as needed)
# # MAX_STEPS_PER_EPISODE = 200  # Default for MountainCar-v0 is 200, usually no need to set explicitly unless overriding
# LOG_INTERVAL = 50  # ADJUSTED log interval

# ### WORKING SET - LunarLander
# # --- DQN Agent ---
# GAMMA = 0.99
# LR_STANDARD = 5e-4  # Keep decreased LR
# LR_PER = 1e-4  # Keep decreased LR
# TARGET_UPDATE_FREQ = 500  # Keep increased Target Update Freq
# BATCH_SIZE = 64
# LEARNING_STARTS = 5000  # 5 x max steps per episode (1000)
# EPSILON_START = 1.0
# EPSILON_END = 0.01  # *** INCREASED Final Epsilon ***
# EPSILON_DECAY_STEPS = 200000  # *** INCREASED Decay Steps (Slower Decay) ***
# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000
# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True  # Or False
# PER_ALPHA = 0.6  # Aggressiveness of prioritisation 0.6 is common value
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 200000  # *** Match Epsilon Decay ***
# PER_EPSILON = 1e-5


# ### WORKING SET - MountainCar
# # --- DQN Agent ---
# GAMMA = 0.99
# LR = 5e-4  # Keep decreased LR
# TARGET_UPDATE_FREQ = 500  # Keep increased Target Update Freq
# BATCH_SIZE = 64
# LEARNING_STARTS = 1000
# EPSILON_START = 1.0
# EPSILON_END = 0.01  # *** INCREASED Final Epsilon ***
# EPSILON_DECAY_STEPS = 200000  # *** INCREASED Decay Steps (Slower Decay) ***
# # --- Replay Buffer ---
# BUFFER_CAPACITY = 100000
# # --- Prioritized Experience Replay (PER) ---
# USE_PER = True  # Or False
# PER_ALPHA = 0.6  # Aggressiveness of prioritisation 0.6 is common value
# PER_BETA_START = 0.4
# PER_BETA_FRAMES = 200000  # *** Match Epsilon Decay ***
# PER_EPSILON = 1e-5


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

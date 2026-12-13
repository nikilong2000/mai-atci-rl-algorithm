# Double DQN with Prioritized Experience Replay in PyTorch

A from-scratch PyTorch implementation of Double DQN with two interchangeable replay buffers: uniform experience replay and Prioritized Experience Replay (PER), backed by a SumTree. Both agents are trained and compared on three [Gymnasium](https://gymnasium.farama.org/) environments: CartPole, MountainCar and LunarLander.

**Main finding:** both agents learned all three tasks. PER was slightly more stable late in training, but took about 4.5x longer to train. For environments this simple, the extra cost was hard to justify.

The full analysis is in the [report (PDF)](report.pdf). This project was developed for the ATCI course at Universitat Politècnica de Catalunya (UPC) in May 2025.

## Results

| Environment | Episodes | Final reward, uniform | Final reward, PER | Training time, uniform | Training time, PER | Slowdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole-v1 | 600 | 434.1 | **490.9** | 77 s | 365 s | 4.8x |
| MountainCar-v0 | 7000 | -135.1 | **-99.8** | 448 s | 1883 s | 4.2x |
| LunarLander-v3 | 5000 | 238.4 | **243.1** | 547 s | 2541 s | 4.6x |

Final reward is the average over the last 100 training episodes. All runs used a CPU.

These numbers come from one run per agent and environment with a single seed, and the PER agent used a lower learning rate. Treat them as an indication, not as a statistically tested comparison.

### MountainCar-v0

Both agents learn at a similar pace, but the uniform replay agent degrades after about 6,400 episodes while the PER agent holds its level.

![MountainCar-v0 training rewards: uniform replay vs. PER](models/MountainCar-v0/training_comparison.png)

### CartPole-v1

PER learns faster at the start and ends higher.

![CartPole-v1 training rewards: uniform replay vs. PER](models/CartPole-v1/training_comparison.png)

### LunarLander-v3

The two agents perform almost the same, with slightly smaller fluctuations for PER.

![LunarLander-v3 training rewards: uniform replay vs. PER](models/LunarLander-v3/training_comparison.png)

## How it works

- **Double DQN:** the online network selects the next action and the target network evaluates it, which reduces overestimated Q-values. Both agents use this, including the one labelled "Standard DQN" in the plots and logs.
- **Prioritized replay:** transitions are sampled in proportion to their TD error, using a SumTree with O(log n) updates and lookups. Importance-sampling weights correct the resulting bias, with β annealed from 0.4 to 1.
- **Network:** a multilayer perceptron with two hidden layers of 128 units and ReLU activations.
- **Exploration:** ε-greedy with linear decay from 1.0 to 0.01.

## Getting started

You need Python 3.12.

```bash
git clone https://github.com/nikilong2000/mai-atci-rl-algorithm.git
cd mai-atci-rl-algorithm
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt "numpy<2.4"
```

The NumPy limit is needed because the PER buffer fails with NumPy 2.4 and later.

### Train and compare the agents

1. Choose an environment in [`config.py`](config.py). It contains one block of tuned hyperparameters per environment. Keep one block active and comment out the others. MountainCar-v0 is active by default.
2. Start the training:

   ```bash
   python main.py
   ```

The script trains the uniform replay agent, then the PER agent, and saves both to `models/<environment>/`. It then shows the reward plot. Once you close the plot, it renders five episodes with a saved uniform replay agent, so you need a display.

If `models/<environment>/` holds several checkpoints, the rendered agent is not always the newest one. To watch the agent you just trained, move the included `.pth` files out of that folder first.

### Plot the training times

`plot_training_comparison.py` reads the training times from `models/<environment>/log.txt`. The logs of the runs above are included, so this works without training first:

```bash
# All environments
python plot_training_comparison.py

# One environment
python plot_training_comparison.py --environment MountainCar-v0
```

`main.py` only prints its log to the terminal. To plot your own run, save the output to the log file. This replaces the included log:

```bash
python -u main.py | tee models/MountainCar-v0/log.txt
```

## Project structure

```text
├── main.py                      # Trains, compares and renders the agents
├── config.py                    # Environment choice and hyperparameters
├── dqn_agent.py                 # Double DQN agent
├── network.py                   # Q-network
├── replay_buffer.py             # Uniform replay buffer
├── per_buffer.py                # SumTree and prioritized replay buffer
├── plot_training_comparison.py  # Training time plots
├── utils.py                     # Reward plot
├── models/                      # Trained weights, logs and plots per environment
└── report.pdf                   # Full report
```

## References

- Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)
- van Hasselt et al. (2016), [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
- Schaul et al. (2016), [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952)
- Sefidian (2022), [SumTree data structure for Prioritized Experience Replay](https://www.sefidian.com/2022/11/09/sumtree-data-structure-for-prioritized-experience-replay-per-explained-with-python-code/)

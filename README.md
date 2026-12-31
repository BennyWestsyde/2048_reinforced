# 2048 Reinforced

A reinforcement learning agent that learns to play 2048. It is a dueling double DQN, trained on hundreds of games played
side by side.

## Setup

Needs Python 3.11 or newer. On a Mac:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg   # Optional, only for videos of the plots
```

## Use

| Command | What it does |
| --- | --- |
| `python Reinforced.py` | Trains a new agent. Ctrl-C saves and stops. |
| `python Reinforced.py Models/<run>/final_model.pth` | Continues training from a checkpoint. |
| `python ModelPlay.py Models/<run>/best_model.pth` | Shows a trained agent playing a game. |
| `python Game.py` | Lets you play with the arrow keys. macOS asks for the Accessibility permission for your terminal. |
| `python benchmark.py` | Measures training speed on your CPU and GPU. |
| `python -m pytest` | Runs the tests. |

Checkpoints go to `Models/<run>/`. `best_model.pth` is the one with the highest average test score. Scores, plots and videos go to `Outputs/<run>/`.

## Files

- `Reinforced.py`: the training program.
- `training.py`: the training and testing loops.
- `Agents.py`: the DQN agent and its replay buffer.
- `Models.py`: the neural network.
- `vec_game.py`: the fast game engine for training. It plays many games at once on the CPU or GPU.
- `Game.py` and `Cell.py`: the single game, for playing by hand and watching a model.
- `KEYS.py`: all settings.
- `MultiMediaOutput.py`: plots and videos.
- `loggerserver.py`, `loggerClient.py`, `dataStructures.py`, `ansicolor.py`: an unfinished logger that nothing uses yet.

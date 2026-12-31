"""All training settings. The device is chosen in utils.get_device()."""

# Game
action_size = 4  # left, right, up, down
four_tile_probability = 0.0  # Chance that a new tile is a 4 instead of a 2. The original 2048 uses 0.1

# Model
conv_channels = 64
hidden_size = 256

# Training
num_games = 512  # Games played side by side
batch_size = 1024
updates_per_step = 1  # Gradient steps after each move of all games
learning_rate = 5e-4
gamma = 0.99  # Discount rate
reward_scale = 0.1  # Reward is log2(points scored + 1) times this
replay_capacity = 500_000
learning_starts = 20_000  # Moves to collect before learning
target_update_rate = 0.005
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay_moves = 1_000_000

# Phases: train, test, log, repeat
num_phases = 200
steps_per_phase = 500  # Moves per game, so num_games times this in total
num_tests = 256  # Test games per phase, played without exploration

save_model_interval = 5  # Phases
save_plot_interval = 5
video_length = 15  # Seconds

# Only used by the unfinished loggerserver.py
num_episodes_per_phase = 40
slice_size = 4
percentage_kept = 100

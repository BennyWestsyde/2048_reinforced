"""Measures training speed on this computer's CPU and GPU, for several numbers of parallel games."""
import argparse
import platform
import time

import torch

import KEYS
from Agents import DQNAgent
from training import train
from vec_game import VecGame


def measure(device, num_games, batch_size, seconds):
	KEYS.batch_size = batch_size
	KEYS.learning_starts = 0
	agent = DQNAgent(torch.device(device))
	games = VecGame(num_games, device)
	train(agent, games, 20)  # Warm up
	steps, start = 0, time.perf_counter()
	while time.perf_counter() - start < seconds:
		train(agent, games, 20)
		steps += 20
	elapsed = time.perf_counter() - start
	return steps * num_games / elapsed, steps * KEYS.updates_per_step * batch_size / elapsed


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--seconds", type=float, default=3, help="time per measurement (default: %(default)s)")
	args = parser.parse_args()
	devices = ["cpu"]
	if torch.backends.mps.is_available():
		devices.append("mps")
	if torch.cuda.is_available():
		devices.append("cuda")
	print(f"{platform.platform()} | torch {torch.__version__} | {torch.get_num_threads()} CPU threads")
	print(f"{'device':8}{'games':>8}{'batch':>8}{'moves/s':>14}{'samples learned/s':>20}")
	for num_games, batch_size in [(128, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192)]:
		for device in devices:
			moves, samples = measure(device, num_games, batch_size, args.seconds)
			print(f"{device:8}{num_games:>8}{batch_size:>8}{moves:>14,.0f}{samples:>20,.0f}")

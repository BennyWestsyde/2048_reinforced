"""Trains the agent. Run `python Reinforced.py --help` for options."""
import argparse
import csv
import os
import subprocess
import sys
import time

import torch
from tqdm import tqdm

import KEYS
from Agents import DQNAgent
from MultiMediaOutput import METRICS, save_plot, save_video
from training import get_device, test, train
from utils import init_filesystem
from vec_game import VecGame


def save_checkpoint(agent, phase, path):
	# Write to a temporary file first, so stopping mid-save cannot leave a broken checkpoint
	torch.save({**agent.state_dict(), "phase": phase}, path + ".tmp")
	os.replace(path + ".tmp", path)


def keep_mac_awake():
	"""Stops macOS from sleeping until this program exits."""
	if sys.platform == "darwin":
		subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("checkpoint", nargs="?", help="continue training from this checkpoint (.pth)")
	parser.add_argument("--phases", type=int, default=KEYS.num_phases, help="phases to run (default: %(default)s)")
	parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
	args = parser.parse_args()

	device = get_device(args.device)
	agent = DQNAgent(device)
	first_phase = 1
	if args.checkpoint:
		state = torch.load(args.checkpoint, map_location=device, weights_only=True)
		agent.load_state_dict(state)
		first_phase = state["phase"] + 1
		run = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
	else:
		run = time.strftime("%Y-%m-%d_%H-%M-%S")
	init_filesystem(run)
	with open(f"Outputs/{run}/average_scores.csv") as f:
		best_score = max((float(row["average_scores"]) for row in csv.DictReader(f)), default=0)
	keep_mac_awake()
	print(f"Training on {device}. Checkpoints go to Models/{run}, results to Outputs/{run}. Ctrl-C saves and stops.")

	games = VecGame(KEYS.num_games, device)
	phase = first_phase - 1
	bar = tqdm(range(first_phase, first_phase + args.phases), unit="phase")
	try:
		for current in bar:
			start = time.perf_counter()
			loss = train(agent, games, KEYS.steps_per_phase)
			speed = KEYS.num_games * KEYS.steps_per_phase / (time.perf_counter() - start)
			phase = current

			scores, high_tiles, moves = test(agent, KEYS.num_tests)
			results = {
				"average_scores": scores.mean().item(),
				"high_tiles": high_tiles.float().mean().item(),
				"moves_per_game": moves.mean().item(),
				"win_rates": (high_tiles >= 2048).float().mean().item(),
				}
			for metric, value in results.items():
				with open(f"Outputs/{run}/{metric}.csv", "a", newline="") as f:
					csv.writer(f).writerow([phase, value])
			bar.write(f"Phase {phase}: score {results['average_scores']:.0f} | best tile {high_tiles.max().item()} | "
			          f"wins {results['win_rates']:.0%} | epsilon {agent.epsilon:.2f} | loss {loss:.4f} | "
			          f"{speed:,.0f} moves/s")

			if results["average_scores"] > best_score:
				best_score = results["average_scores"]
				save_checkpoint(agent, phase, f"Models/{run}/best_model.pth")
			if phase % KEYS.save_model_interval == 0:
				save_checkpoint(agent, phase, f"Models/{run}/model_phase_{phase}.pth")
			if phase % KEYS.save_plot_interval == 0:
				for metric in METRICS:
					save_plot(run, metric, phase)
	except KeyboardInterrupt:
		print("\nStopping early.")
	bar.close()

	if phase >= first_phase:
		save_checkpoint(agent, phase, f"Models/{run}/final_model.pth")
		print(f"Saved Models/{run}/final_model.pth")
		for metric in METRICS:
			save_plot(run, metric, phase)
			save_video(run, metric)


if __name__ == "__main__":
	main()

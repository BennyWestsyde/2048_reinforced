"""The training and testing loops, shared by Reinforced.py and benchmark.py."""
import torch

import KEYS
from vec_game import VecGame


def train(agent, games, steps):
	"""Plays `steps` moves in every game while learning. Returns the average loss."""
	total_loss, updates = torch.zeros((), device=agent.device), 0
	for _ in range(steps):
		boards = games.boards
		actions = agent.act(boards, games.legal, explore=True)
		gained, done = games.step(actions)
		agent.replay_buffer.push(boards, actions, torch.log2(gained + 1) * KEYS.reward_scale, games.boards, games.legal, done)
		games.restart_finished(done)
		if len(agent.replay_buffer) >= KEYS.learning_starts:
			for _ in range(KEYS.updates_per_step):
				total_loss += agent.learn()
				updates += 1
	return total_loss.item() / max(1, updates)


@torch.no_grad()
def test(agent, num_tests):
	"""Plays full games without exploration. Returns score, highest tile and move count per game."""
	games = VecGame(num_tests, agent.device)
	playing = games.legal.any(1)
	moves = torch.zeros(num_tests, device=agent.device)
	step = 0
	while True:
		boards, scores = games.boards, games.scores
		_, done = games.step(agent.act(boards, games.legal))
		# Finished games have no legal move, so put their final board and score back
		games.boards = torch.where(playing.view(-1, 1, 1), games.boards, boards)
		games.scores = torch.where(playing, games.scores, scores)
		moves += playing
		playing = playing & ~done
		step += 1
		if step % 50 == 0 and not playing.any().item():
			break
	return games.scores.cpu(), 2 ** games.max_tiles().long().cpu(), moves.cpu()

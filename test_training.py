import math
import random

import pytest
import torch

import KEYS
import training
from Agents import DQNAgent
from Cell import Cell
from Game import Game
from training import test as run_test_games, train
from vec_game import VecGame


def exponents(rows):
	return [[int(math.log2(int(v))) if int(v) else 0 for v in row] for row in rows]


def test_vec_game_moves_match_game():
	"""The table-based engine must give the same boards, points and legal moves as Game.py."""
	rng = random.Random(0)
	count = 300
	boards = [[[rng.choice([0, 0, 2, 2, 4, 4, 8, 1024]) for _ in range(4)] for _ in range(4)] for _ in range(count)]
	vec = VecGame(count, "cpu")
	vec.boards = torch.tensor([exponents(b) for b in boards], dtype=torch.uint8)
	vec._look_ahead()
	for i, board in enumerate(boards):
		for action, name in enumerate(["left", "right", "up", "down"]):
			game = Game()
			game.board = [[Cell(v) for v in row] for row in board]
			game.newCell = lambda: None  # Compare the move alone, without the random new tile
			assert game.legalMoves()[action] == vec.legal[i, action].item()
			getattr(game, name)()
			assert exponents(game.board) == vec.after[i, action].tolist()
			assert game.score == vec.gains[i, action].item()


def test_vec_game_plays_full_games():
	games = VecGame(64, "cpu")
	assert ((games.boards > 0).sum((1, 2)) == 2).all()
	finished = 0
	for _ in range(400):
		before = games.boards
		actions = (torch.rand(games.legal.shape) + games.legal).argmax(1)
		moved = games.after[games.arange, actions]
		_, done = games.step(actions)
		changed = games.boards != moved
		assert (changed.sum((1, 2)) == 1).all()  # Exactly one new tile
		assert (moved[changed] == 0).all()  # Placed in an empty cell
		assert (games.boards != before).flatten(1).any(1).all()
		finished += done.sum().item()
		games.restart_finished(done)
		assert games.legal.any(1).all()
	assert finished > 64


def test_seed_repeats_the_game():
	def play(seed):
		game = Game(seed=seed)
		for action in [0, 2, 1, 3] * 10:
			game.step(action)
		return game.getState()

	assert play(5) == play(5)
	assert play(5) != play(6)


@pytest.fixture
def small_settings(monkeypatch):
	for name, value in {"batch_size": 32, "learning_starts": 64, "replay_capacity": 500}.items():
		monkeypatch.setattr(KEYS, name, value)


def test_train_test_and_resume(small_settings):
	agent = DQNAgent(torch.device("cpu"))
	before = agent.model.fc.weight.clone()
	loss = train(agent, VecGame(16, "cpu"), 50)
	assert math.isfinite(loss) and loss > 0
	assert not torch.equal(before, agent.model.fc.weight)
	assert len(agent.replay_buffer) == 500

	scores, high_tiles, moves = run_test_games(agent, 8)
	assert (scores > 0).all() and (high_tiles >= 8).all() and (moves > 20).all()

	resumed = DQNAgent(torch.device("cpu"))
	resumed.load_state_dict(agent.state_dict())
	assert resumed.moves_seen == 800
	boards, legal = VecGame(4, "cpu").boards, torch.ones(4, 4, dtype=torch.bool)
	assert torch.equal(agent.act(boards, legal), resumed.act(boards, legal))


def test_agent_never_picks_illegal_moves(small_settings):
	agent = DQNAgent(torch.device("cpu"))
	games = VecGame(256, "cpu")
	for explore in (True, False):
		actions = agent.act(games.boards, games.legal, explore=explore)
		assert games.legal[games.arange, actions].all()


def test_mac_picks_the_faster_device(monkeypatch):
	monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
	monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
	for speeds in ({"cpu": 1, "mps": 2}, {"cpu": 2, "mps": 1}):
		monkeypatch.setattr(training, "measure_speed", lambda device, *_: (speeds[device], 0))
		assert training.get_device("auto").type == max(speeds, key=speeds.get)

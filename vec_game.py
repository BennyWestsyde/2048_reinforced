"""Many 2048 games played at once as tensors, so boards never leave the training device.

Tiles are stored as exponents (0 = empty, 1 = 2, 2 = 4, ... 11 = 2048). Every possible row is
precomputed, so a move is a table lookup. Rules and action order match Game.py:
0 = left, 1 = right, 2 = up, 3 = down.
"""
import torch

from KEYS import four_tile_probability


def _slide_left(row):
	"""Slides one row of exponents left. Returns the new row and the points scored."""
	tiles = [t for t in row if t]
	out, points, i = [], 0, 0
	while i < len(tiles):
		if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
			merged = min(tiles[i] + 1, 15)  # 4 bits per tile
			out.append(merged)
			points += 2 ** (tiles[i] + 1)
			i += 2
		else:
			out.append(tiles[i])
			i += 1
	return out + [0] * (4 - len(out)), points


def _build_tables():
	left, right, points = [], [], []
	for index in range(16 ** 4):
		row = [(index >> shift) & 15 for shift in (0, 4, 8, 12)]
		new_row, gained = _slide_left(row)
		left.append(new_row)
		points.append(gained)
		right.append(_slide_left(row[::-1])[0][::-1])
	return (torch.tensor(left, dtype=torch.uint8), torch.tensor(right, dtype=torch.uint8),
	        torch.tensor(points, dtype=torch.float32))


class VecGame:
	def __init__(self, num_games, device):
		self.num_games = num_games
		self.device = torch.device(device)
		self.left, self.right, self.points = (t.to(self.device) for t in _build_tables())
		self.place = torch.tensor([1, 16, 256, 4096], device=self.device)
		self.arange = torch.arange(num_games, device=self.device)
		self.reset()

	def reset(self):
		self.boards = self._new_boards()
		self.scores = torch.zeros(self.num_games, device=self.device)
		self._look_ahead()

	def _new_boards(self):
		empty = torch.zeros((self.num_games, 4, 4), dtype=torch.uint8, device=self.device)
		return self._spawn(self._spawn(empty))

	def _spawn(self, boards):
		"""Adds a tile to a random empty cell of every board. Each board must have one."""
		flat = boards.reshape(-1, 16)
		cell = (torch.rand(flat.shape, device=self.device) + (flat == 0)).argmax(1, keepdim=True)
		tile = torch.ones_like(cell, dtype=torch.uint8)
		if four_tile_probability > 0:
			tile += (torch.rand(cell.shape, device=self.device) < four_tile_probability).to(torch.uint8)
		return flat.scatter(1, cell, tile).view(-1, 4, 4)

	def _look_ahead(self):
		"""Works out the result of all four moves, which also tells which moves are legal."""
		boards = self.boards.long()
		rows = (boards * self.place).sum(2)
		cols = (boards * self.place.view(4, 1)).sum(1)
		self.after = torch.stack((self.left[rows], self.right[rows],
		                          self.left[cols].transpose(1, 2), self.right[cols].transpose(1, 2)), 1)
		row_points, col_points = self.points[rows].sum(1), self.points[cols].sum(1)
		self.gains = torch.stack((row_points, row_points, col_points, col_points), 1)
		self.legal = (self.after != self.boards.unsqueeze(1)).flatten(2).any(2)

	def step(self, actions):
		"""Plays one legal move per game. Returns (points gained, game over) for each.

		Boards of finished games stay as they are until restart_finished() is called.
		"""
		gained = self.gains[self.arange, actions]
		self.boards = self._spawn(self.after[self.arange, actions])
		self.scores = self.scores + gained
		self._look_ahead()
		return gained, ~self.legal.any(1)

	def restart_finished(self, done):
		self.boards = torch.where(done.view(-1, 1, 1), self._new_boards(), self.boards)
		self.scores = torch.where(done, torch.zeros_like(self.scores), self.scores)
		self._look_ahead()

	def max_tiles(self):
		"""Highest tile of each game, as an exponent."""
		return self.boards.flatten(1).amax(1)

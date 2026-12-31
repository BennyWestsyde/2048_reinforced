"""Watch a trained model play one game in the terminal."""
import argparse
import math
import time

import torch

from Game import Game
from Models import load_model


def choose_move(model, game):
    boards = torch.tensor([[[int(math.log2(cell.value)) if cell.value else 0 for cell in row] for row in game.board]],
                          dtype=torch.uint8)
    legal = torch.tensor([game.legalMoves()])
    with torch.no_grad():
        return model(boards).masked_fill(~legal, float("-inf")).argmax(1).item()


def play_and_render_game(model, game, delay):
    done = game.game_over()
    game.render()
    while not done:
        _, _, done = game.step(choose_move(model, game))
        game.render()
        time.sleep(delay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="a .pth file saved by Reinforced.py")
    parser.add_argument("--delay", type=float, default=0.5, help="seconds between moves (default: %(default)s)")
    parser.add_argument("--seed", type=int, help="play the same game every time")
    args = parser.parse_args()
    # One board at a time is faster on the CPU than on the GPU
    play_and_render_game(load_model(args.checkpoint, "cpu"), Game(seed=args.seed), args.delay)

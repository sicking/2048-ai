"""Watch a trained BoardEvaluator play one game of 2048, for visual/smoke inspection.

Unlike train.py, this script is pure inference: it loads a saved checkpoint,
plays purely greedily (no epsilon-greedy exploration, no TD updates, no
gradient computation at all), and just prints the board after each move so a
human can eyeball how good the trained network actually is. It's the "does
this look reasonable" complement to train.py's numeric score logging.
"""

import argparse
import time

import torch

import board as Board
import nnmodel


def main():
    """CLI entry point: load a checkpoint and play one greedy game to completion,
    rendering each move.

    `model.eval()` puts the network in "inference mode" -- for this particular
    architecture (plain Linear/ReLU layers) it has no practical effect, since
    there are no layers like dropout or batch normalization that behave
    differently between training and inference, but it's the standard PyTorch
    habit to reach for whenever a loaded model is only ever going to be used
    for predictions, not training.

    The move-selection logic here is deliberately the same shape as
    `choose_move` in train.py (score = immediate reward + V(afterstate), take
    the max) but simplified: no randomness/epsilon (we want this run's best
    play, not exploration data), and no TD target is computed or trained on,
    since nothing here updates the model's weights.

    `--delay` just paces the printing for human eyes between moves; set it to
    0 to blast through a full game as fast as possible.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="models/checkpoint.pt")
    parser.add_argument("--delay", type=float, default=0.2)
    args = parser.parse_args()

    model = nnmodel.BoardEvaluator()
    ckpt = torch.load(args.checkpoint)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    b = Board.Board.newWithInitialPosition()
    b.print(overwrite=False)

    while not b.isGameOver():
        legal = b.legalMoves()
        afterstates = [b.slide(d) for d in legal]
        rewards = [a.gameScore() - b.gameScore() for a in afterstates]
        values = nnmodel.evaluate(model, afterstates)
        best = max(range(len(legal)), key=lambda i: rewards[i] + values[i])

        b = afterstates[best].doCompMove()
        b.print(overwrite=True)
        time.sleep(args.delay)

    print("game over")


if __name__ == "__main__":
    main()

"""Train the BoardEvaluator (nnmodel.py) to play 2048 via TD(0) self-play.

The high-level idea (TD learning): rather than needing labeled training data
("this board is worth X points"), the network trains itself purely by playing
games against the game's own randomness, using its own predictions from one
moment ago as the training signal for the moment before that. Over many games,
accurate information about which boards are actually good (which only really
becomes clear near the end of a game, once a score is on the board) gradually
propagates backward to earlier and earlier positions.

Concretely, this file evaluates *afterstates* -- the board immediately after a
slide, before the random tile spawn (see the module-level "TD math" note below
`choose_move`). That's a deliberate choice: it's exactly the representation
needed to choose a move (try all 4 slides, ask the network which resulting
board it likes best) and it sidesteps having to model the randomness of the
tile spawn explicitly.
"""

import argparse
import os
import random

import torch
import torch.nn.functional as F
from torch import optim

import board as Board
import nnmodel

# Raw 2048 scores can run into the tens of thousands (merging two 1024 tiles
# alone is worth 10 * 2**11 = 20480 points), while a freshly-initialized
# network's outputs start out near 0. Feeding raw score deltas straight into
# the loss would produce huge, destabilizing gradients early in training, so
# rewards are divided by this constant everywhere they enter a TD target. It's
# a heuristic starting point (not derived from anything precise) -- if
# training loss explodes or the network's values look wildly off, this is the
# first knob to reconsider.
REWARD_SCALE = 3000.0


def choose_move(model, s, legal_dirs, epsilon):
    """Pick a move from state `s`, and compute the TD target for whichever move led here.

    Returns (chosen direction, chosen afterstate, greedy_target).

    How a move is scored: for each legal direction `d`, sliding gives an
    afterstate `a = s.slide(d)` and an immediate reward `r = a.gameScore() -
    s.gameScore()` (the points gained by that slide's merges). The candidate's
    overall score is `r/REWARD_SCALE + V(a)` -- immediate reward plus the
    network's own estimate of how good the resulting position is. This is a
    textbook one-ply-lookahead greedy policy: instead of just asking "which
    move merges the most tiles right now", it also asks the network to weigh
    in on which resulting *position* sets up better future play.

    Two different things happen with these candidate scores:
    - `greedy_target`, the max score over all candidates, is returned
      regardless of what move actually gets picked. This becomes the TD(0)
      bootstrap target for the *previous* move's afterstate value (see
      run_episode) -- i.e. "what should V(afterstate_from_last_move) have
      predicted, now that we can see one step further?". Always bootstrapping
      off the greedy choice (not the possibly-exploratory one actually taken)
      is what makes this an *off-policy* TD method: the value function learns
      about the greedy policy's expected returns even while the agent
      generating the training data behaves epsilon-greedily.
    - The actual move taken is chosen epsilon-greedily: with probability
      `epsilon` a uniformly random legal direction is picked instead of the
      best-scoring one. This exploration is what keeps training from
      collapsing onto a narrow set of games the network already thinks are
      good, before it has good reason to believe that -- without it, an
      early, poorly-trained network could convince itself a bad opening move
      is best and then only ever practice more of that same mistake.
    """
    afterstates = [s.slide(d) for d in legal_dirs]
    rewards = [a.gameScore() - s.gameScore() for a in afterstates]
    values = nnmodel.evaluate(model, afterstates)
    scores = [r / REWARD_SCALE + v for r, v in zip(rewards, values)]

    best_idx = max(range(len(legal_dirs)), key=lambda i: scores[i])
    greedy_target = scores[best_idx]

    chosen_idx = random.randrange(len(legal_dirs)) if random.random() < epsilon else best_idx
    return legal_dirs[chosen_idx], afterstates[chosen_idx], greedy_target


def td_update(model, optimizer, afterstate, target):
    """Nudge the network's prediction for `afterstate` one gradient step toward `target`.

    This is the actual "learning" step, and it's the same recipe used for
    training any PyTorch model:
    1. `model(...)` runs a forward pass, producing the network's current
       guess (`pred`) for how good `afterstate` is. This time (unlike
       `nnmodel.evaluate`) it's *not* wrapped in `torch.no_grad()`, because we
       need PyTorch to remember how `pred` depends on every weight in the
       network in order to compute gradients in step 3.
    2. `F.mse_loss(pred, target)` measures how wrong that guess was: mean
       squared error between the prediction and the TD target computed in
       `choose_move`. Squaring the difference means bigger mistakes are
       penalized disproportionately more, and the sign of the error doesn't
       matter (predicting too high or too low is penalized the same way).
    3. `loss.backward()` uses PyTorch's autograd to compute, for every weight
       in the network, "if I nudged this weight slightly, would the loss go
       up or down, and by how much" (the gradient) -- this is backpropagation,
       done automatically instead of by hand.
    4. `optimizer.step()` actually nudges every weight a small amount
       (governed by the learning rate, `--lr`) in the direction that reduces
       the loss. `optimizer.zero_grad()` beforehand clears out gradients left
       over from the *previous* call, since PyTorch accumulates gradients by
       default rather than overwriting them.

    One call here is one training example. Unlike a lot of ML code you may
    have seen that trains on big shuffled batches of pre-collected data, this
    trains "online": one real game move produces one training example,
    consumed immediately and then discarded. That keeps the code directly
    traceable to the TD(0) equation, at the cost of noisier, less
    sample-efficient learning than batched training would give -- a
    reasonable trade for a first implementation.
    """
    pred = model(nnmodel.encode_board(afterstate).unsqueeze(0)).squeeze(0)
    loss = F.mse_loss(pred, torch.tensor(target, dtype=torch.float32))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def run_episode(model, optimizer, epsilon, max_moves):
    """Play one full self-play game from a fresh board, training as it goes.

    Returns (final score, highest tile exponent reached, moves played).

    The tricky part of this loop is the one-move delay between choosing an
    afterstate and training on it. At the point a move is chosen, we don't yet
    have a TD target for its own afterstate -- the target needs to look one
    step further ahead, at the *next* state's best move (see `choose_move`'s
    docstring for exactly why). So the pattern each iteration is: "compute the
    lookahead target for whatever move was chosen last iteration, and train on
    *that*", one iteration behind. `prev_afterstate` carries this pending
    afterstate forward across loop iterations for exactly that reason.

    When the game ends (`s.legalMoves()` is empty), there is one last update:
    the final afterstate's true target is 0, since a finished game has no more
    future score to earn from there. This is what tells the network "this was
    actually a dead end", which it otherwise would never learn purely from
    bootstrapping off its own (always-optimistic-until-corrected) predictions.

    `max_moves` is purely a safety cap against an unbounded loop (e.g. if
    legality detection ever had a bug); reaching it ends the episode without a
    terminal update, since it's a timeout, not a real "game over".
    """
    s = Board.Board.newWithInitialPosition()
    prev_afterstate = None
    moves = 0

    for moves in range(max_moves):
        legal = s.legalMoves()
        if not legal:
            if prev_afterstate is not None:
                td_update(model, optimizer, prev_afterstate, target=0.0)
            break

        d, afterstate, greedy_target = choose_move(model, s, legal, epsilon)
        if prev_afterstate is not None:
            td_update(model, optimizer, prev_afterstate, target=greedy_target)

        prev_afterstate = afterstate
        s = afterstate.doCompMove()

    return s.gameScore(), max(s.cells), moves


def load_checkpoint(path, model, optimizer):
    """Restore model/optimizer state and episode count from `path`, if it exists.

    Returns the starting episode (0 if no checkpoint was found, i.e. this is a
    brand new run). Restoring the *optimizer's* state (not just the model's
    weights) matters too: Adam (see `main`) keeps its own per-weight running
    statistics that let it adapt its effective step size over time, and
    dropping those on every resume would make the first few post-resume
    updates behave differently than if training had simply continued
    uninterrupted.
    """
    if not os.path.exists(path):
        return 0
    ckpt = torch.load(path)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    start_episode = ckpt["episode"]
    print(f"resumed from {path} at episode {start_episode}")
    return start_episode


def save_checkpoint(path, model, optimizer, episode):
    """Persist model/optimizer state and episode count to `path`.

    Training this network is a many-episode, potentially many-process affair
    (you'll likely run `train.py` repeatedly over days, not once), so progress
    has to survive between runs. `state_dict()` is PyTorch's standard
    "snapshot all the learnable numbers" mechanism for both a model and an
    optimizer; `torch.save` serializes that snapshot (plus the episode count,
    so logging/resuming picks up the right episode number) to a single file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "episode": episode,
    }, path)


def main():
    """CLI entry point: parse args, run self-play training episodes, log progress,
    and periodically checkpoint.

    Notable hyperparameters/flags:
    - `--lr` (default 1e-3): the optimizer's step size -- how far weights move
      on each `td_update`. Adam (`optim.Adam`) is used rather than plain
      gradient descent because it adapts its effective step size per-weight
      based on recent gradient history, which tends to train faster and more
      robustly than a single fixed learning rate, with little downside for a
      network this small.
    - `--epsilon` (default 0.1): fixed exploration rate for `choose_move`
      (see its docstring). Kept constant rather than decayed over time for
      simplicity -- a decay schedule (start exploring more, explore less as
      training matures) is a reasonable future experiment, not required for
      this to work.
    - `--seed`: reseeds `board.py`'s tile-spawn RNG. Defaults to `None`, which
      reseeds randomly from OS entropy every run -- for training, variety
      across self-play games matters far more than any single run being
      exactly reproducible. Pass an explicit integer for reproducible
      debugging runs instead.
    - `--checkpoint-every` / `--log-every`: how often (in episodes) to save
      progress to disk vs. print a rolling average score/best tile to the
      terminal, so you can watch training progress without saving too often
      (slow, disk I/O) or too rarely (losing more progress on a crash/Ctrl-C).

    The `try/finally` around the training loop guarantees a checkpoint is
    always written on the way out -- including on Ctrl-C -- rather than only
    on the `--checkpoint-every` cadence, so an interrupted run never silently
    loses everything since its last scheduled checkpoint.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--checkpoint", type=str, default="models/checkpoint.pt")
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-moves", type=int, default=10000)
    args = parser.parse_args()

    Board.seed(args.seed)

    model = nnmodel.BoardEvaluator()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    start_episode = load_checkpoint(args.checkpoint, model, optimizer)

    scores, max_tiles = [], []
    episode = start_episode
    try:
        for episode in range(start_episode, start_episode + args.episodes):
            score, max_cell, moves = run_episode(model, optimizer, args.epsilon, args.max_moves)
            scores.append(score)
            max_tiles.append(1 << max_cell if max_cell else 0)

            if (episode + 1) % args.log_every == 0:
                window_scores = scores[-args.log_every:]
                window_tiles = max_tiles[-args.log_every:]
                avg_score = sum(window_scores) / len(window_scores)
                best_tile = max(window_tiles)
                print(f"episode {episode + 1}: avg score {avg_score:.0f}, best tile {best_tile}")

            if (episode + 1) % args.checkpoint_every == 0:
                save_checkpoint(args.checkpoint, model, optimizer, episode + 1)
    finally:
        save_checkpoint(args.checkpoint, model, optimizer, episode + 1)
        print(f"checkpoint saved to {args.checkpoint} at episode {episode + 1}")


if __name__ == "__main__":
    main()

"""Neural-network board evaluator for 2048.

This module defines a function V(board) -> a single number estimating "how good"
a board position is (roughly: how much score we expect to accumulate from here
onward, if played well). It is the ML analogue of a hand-written heuristic like
"count empty cells" or "reward monotonic rows" -- except the NN's own weights
determine what makes a board good, learned from experience (see train.py) instead
of being hand-coded.

Nothing in this module knows anything about training or self-play; it only knows
how to turn a Board into a number. That separation is deliberate: a future search
algorithm (e.g. expectimax) can call `evaluate()` at its leaf nodes without caring
whether the model was trained via TD learning, supervised learning, or anything else.
"""

import torch
from torch import nn

import board as Board

NUM_CELLS = 16
NUM_CLASSES = 16  # matches board.py's print() strings table (cell values 0..15)
INPUT_DIM = NUM_CELLS * NUM_CLASSES


class BoardEvaluator(nn.Module):
    """A small MLP that learns V(board): one-hot-encoded board -> scalar value estimate.

    Architecture: input_dim -> hidden1 (ReLU) -> hidden2 (ReLU) -> 1 (linear).
    This is about as simple as a "neural network" gets -- a stack of matrix
    multiplies with a nonlinearity between them -- which is the point for a first
    NN implementation. The ReLU nonlinearities are what let the network learn a
    non-linear evaluation function; without them, three stacked Linear layers would
    collapse mathematically into a single linear layer, no more expressive than
    one. The final layer has no activation (it's a linear layer producing an
    unbounded real number, not a 0..1 probability), since a value estimate can be
    any real number, positive or negative, not a probability.

    Note for later: strong published 2048 bots typically use "n-tuple networks"
    (large lookup tables indexed by small groups of cells) rather than MLPs on a
    one-hot board -- they train faster and generalize better for this specific
    game. That's a possible future upgrade; this MLP is intentionally the simplest
    thing that can plausibly learn *something*, to get the training loop right
    first.
    """

    def __init__(self, input_dim=INPUT_DIM, hidden1=128, hidden2=64):
        """Build the input_dim -> hidden1 -> hidden2 -> 1 MLP described above.

        `nn.Sequential` just chains the listed layers, feeding each one's output
        into the next -- it's PyTorch's way of writing "forward pass" declaratively
        instead of writing out each matrix multiply by hand. `nn.Module.__init__`
        (via `super().__init__()`) does the bookkeeping PyTorch needs to find all
        the weight tensors inside `self.net` so `model.parameters()` (used by the
        optimizer in train.py) can find and update them.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        """Run the network on a batch of encoded boards.

        `x` has shape (N, input_dim) -- N boards, each already one-hot encoded by
        `encode_board`/`encode_boards` below. PyTorch calls this method
        automatically when you write `model(x)`; you should basically never call
        `.forward()` directly. `self.net(x)` produces shape (N, 1) since the last
        Linear layer has a single output unit; `.squeeze(-1)` drops that trailing
        size-1 dimension so callers get a plain (N,) vector of values instead of
        an (N, 1) matrix.
        """
        return self.net(x).squeeze(-1)


def encode_board(b):
    """Turn a Board into the 256-dim float tensor the network actually consumes.

    Each of the 16 cells holds a small integer 0..15 (0 = empty, n = tile 2**n).
    Rather than feeding those 16 raw numbers straight into the network, each
    cell is one-hot encoded: a length-16 vector that is all zeros except for a
    single 1 at the index matching that cell's value. Stacking all 16 cells'
    one-hot vectors gives the full 16*16 = 256-dim input.

    Why one-hot instead of just feeding in the 16 raw numbers? A raw number
    implies a linear/numeric relationship ("a cell with value 8 is twice as
    'valuable an input' as a cell with value 4") that isn't actually true for
    board evaluation -- a "4" next to a "4" (about to merge) and a lone "8" are
    very different situations, not simply double/half of each other. One-hot
    encoding instead tells the network "this cell is in exactly one of 16
    distinct categories" and lets training figure out from scratch what each
    category means for the value of a position, with no assumed relationship
    between categories baked in beforehand.
    """
    x = torch.zeros(INPUT_DIM, dtype=torch.float32)
    for i, v in enumerate(b.cells):
        x[i * NUM_CLASSES + v] = 1.0
    return x


def encode_boards(boards):
    """Encode a list of Boards into one batch tensor of shape (len(boards), 256).

    Neural networks are run on batches (multiple inputs at once) rather than one
    input at a time wherever possible -- it's both how PyTorch's layers expect
    their input (see `forward` above) and much faster, since the underlying
    matrix multiplications used to compute the network's output are more
    efficient on a whole batch than run one row at a time in a loop.
    """
    return torch.stack([encode_board(b) for b in boards])


def evaluate(model, boards):
    """Compute V(board) for one Board or a list of Boards, with no training side effects.

    Accepts either a single Board (returns a single float) or a list of Boards
    (returns a list of floats) -- this dual behavior means callers like
    `choose_move` in train.py can evaluate several candidate moves' resulting
    boards in one batched call instead of one-at-a-time.

    `torch.no_grad()` tells PyTorch not to bother tracking how these outputs
    depend on the model's weights. Tracking those dependencies (building the
    "autograd graph") is only useful when we're about to call `.backward()` to
    compute gradients for training (see `td_update` in train.py); here we only
    want the network's current output, not to train it, so skipping that
    bookkeeping is both correct and faster. `.tolist()` converts the result from
    a PyTorch tensor to plain Python floats, which is more convenient for the
    rest of the (non-tensor) game logic to work with.
    """
    single = isinstance(boards, Board.Board)
    blist = [boards] if single else boards
    with torch.no_grad():
        values = model(encode_boards(blist))
    values = values.tolist()
    return values[0] if single else values

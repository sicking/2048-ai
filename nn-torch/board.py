import builtins
import os

_EMPTY_CELLS = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

class Board:
    def __init__(self, newCells=_EMPTY_CELLS):
        """Board state as a tuple of 16 cells; each cell is 0 (empty) or n meaning tile value 2**n."""
        self.cells = newCells


    def doCompMove(self):
        """Spawn a random tile (90% a "2", 10% a "4") in a random empty cell; return a new Board."""
        newVal = 1
        if _rng(10) == 0:
            newVal = 2
        
        nEmpty = self.emptyCells()
        if nEmpty == 0:
            raise "board full"
        
        pos = _rng(nEmpty)

        for i in range(0, 16):
            if self.cells[i] == 0:
                if pos == 0:
                    newCells = self.cells[:i] + (newVal,) + self.cells[(i + 1):]
                    return _newWithCells(newCells)
                pos -= 1
        
        raise "failed to find empty slot"

    def print(self, overwrite=True):
        """Render the board to the terminal; if overwrite, redraw in place via ANSI cursor movement."""
        strings = ["   ", "  2", "  4", "  8", " 16", " 32", " 64", "128", "256", "512", " 1K", " 2K", " 4K", " 8K", "16K", "32K"]
        if overwrite:
            builtins.print("\x1b[10A", end='')
        builtins.print("+---+---+---+---+")
        for n in range(16):
            builtins.print("|" + strings[self.cells[n]], end='')
            if (n % 4) == 3:
                builtins.print("|\n+---+---+---+---+")
        builtins.print("Score: " + str(self.gameScore()) + "  ")

    def gameScore(self):
        """Standard 2048 score: sum over nonzero cells of (value - 1) * 2**value."""
        score = 0
        for val in self.cells:
            if val >= 2:
                score += (val - 1) * (1 << val)
        return score

    def emptyCells(self):
        """Count of empty cells on the board."""
        emptyCells = 0
        for i in range(0, 16):
            if self.cells[i] == 0:
                emptyCells += 1
        
        return emptyCells

    def newWithInitialPosition():
        """Return a fresh board with two starting tiles placed."""
        return Board().doCompMove().doCompMove()

    def slide(self, dir):
        """Slide and merge tiles toward one edge (0=up, 1=right, 2=down, 3=left);
        return a new Board without spawning a tile. A no-op move returns a Board equal to self."""
        newCells = list(_EMPTY_CELLS)

        rowDelta, colDelta, rowStart = (
            (1, 4, 0),
            (4, -1, 3),
            (1, -4, 12),
            (4, 1, 0),)[dir]

        for row in range(0, 4):
            writePos = row * rowDelta + rowStart
            readPos = row * rowDelta + rowStart
            prevWrite = 0
            for col in range(0, 4):
                cellVal = self.cells[readPos]
                if cellVal == 0:
                    None
                elif cellVal == prevWrite:
                    newCells[writePos - colDelta] += 1
                    prevWrite = 0
                else:
                    newCells[writePos] = cellVal
                    prevWrite = cellVal
                    writePos += colDelta
                
                readPos += colDelta
        
        return _newWithCells(tuple(newCells))

    def slideAndComp(self, dir):
        """Slide in `dir` and then spawn a new random tile; return a new Board."""
        return self.slide(dir).doCompMove()

    def isLegalMove(self, dir):
        """Whether sliding in `dir` would change the board."""
        return self.slide(dir).cells != self.cells

    def legalMoves(self):
        """List of directions (0-3) that are currently legal moves."""
        return [d for d in range(4) if self.isLegalMove(d)]

    def isGameOver(self):
        """True if no legal moves remain."""
        return len(self.legalMoves()) == 0


def _newWithCells(newCells):
    """Construct a Board from a cells tuple."""
    return Board(newCells)


_SEED = 0x17004711
def seed(value=None):
  """(Re)seed the module's PRNG; picks a random seed from os.urandom if value is None."""
  global _SEED
  if value is None:
    value = int.from_bytes(os.urandom(4), "little")
  _SEED = value or 1  # xorshift32(0) is a fixed point -- never seed with 0

def _rng(max):
  """Return a pseudo-random int in [0, max) from the module's xorshift32 stream."""
  global _SEED
  x = _SEED
  x ^= (x << 13) & 0xffff_ffff
  x ^= x >> 17
  x ^= (x << 5) & 0xffff_ffff
  _SEED = x
  return x % max

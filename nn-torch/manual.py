import board as Board
import readchar
from readchar import key

x = Board.Board.newWithInitialPosition()
x.print(overwrite = False)

while True:
    k = readchar.readkey()
    dir = [key.UP, key.RIGHT, key.DOWN, key.LEFT, 'q'].index(k)

    if dir == 4:
        print("bye!")
        break
    
    x = x.slideAndComp(dir)
    x.print(overwrite = True)

mod board;

extern crate getch;
use board::Board;


fn main() -> Result<(), std::io::Error> {
  let mut board = Board(0);

  let mut fours = 0;
  fours += board.comp_move();
  fours += board.comp_move();

  let io = getch::Getch::new()?;

  loop {
    board.print(fours, true, "");

    let new_board;
    match io.getch()? as char {
      'q' => break,
      'w' => new_board = board.slide_up(),
      's' => new_board = board.slide_down(),
      'd' => new_board = board.slide_right(),
      'a' => new_board = board.slide_left(),
      _ => continue,
    }

    if new_board == board {
      continue;
    }

    board = new_board;
    fours += board.comp_move();
  }

  Ok(())
}

extern crate getch;
use auto2048::board::Board;

/// Interactive terminal 2048: WASD to slide, 'q' to quit.
fn main() -> Result<(), std::io::Error> {
    let mut board = Board(0).comp_move().comp_move();

    let io = getch::Getch::new()?;

    board.print(false);

    loop {
        let new_board = match io.getch()? as char {
            'q' => break,
            'w' => board.slide_up(),
            's' => board.slide_down(),
            'd' => board.slide_right(),
            'a' => board.slide_left(),
            _ => continue,
        };

        if new_board == board {
            continue;
        }

        board = new_board.comp_move();
        board.print(true);
    }

    Ok(())
}

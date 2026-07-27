mod board;

extern crate byteorder;
extern crate futures;
extern crate futures_cpupool;
extern crate getch;
extern crate simple_rnd;

use std::collections::HashMap;
use byteorder::{NativeEndian, WriteBytesExt, ReadBytesExt};
use std::fs::File;
use std::io::BufWriter;
use std::result::Result;
use futures::Future;
use futures_cpupool::CpuPool;
use std::cell::RefCell;
use board::Board;

thread_local!(static HASH: RefCell<HashMap<Board, (i32, f32)>> = RefCell::new(HashMap::new()));

fn ai_play(moves: &mut Vec<Board>) {
  let mut board = Board(0);
  board.comp_move();

  let mut file = None;
  if let Some(fname) = filename {
    file = Some(BufWriter::new(File::create(fname)?));
  }

  let pool = CpuPool::new_num_cpus();

  loop {
    board.comp_move();

    const DEPTH: u8 = 2;

    let mut bestdir = -1;
    let mut bestexp = 0f32;


    let res = futures::future::join_all((0..4).map(|dir| {
      pool.spawn_fn(move || -> Result<f32, ()> {
        let new_board = board.slide(dir);
        if new_board == board {
          Ok(-1.0f32)
        } else {
          HASH.with(|hash_cell| {
            let mut hash = hash_cell.borrow_mut();
            hash.clear();
            Ok(ai_comp_move(new_board, DEPTH, &mut *hash, 1f32))
          })
        }
      })
    })).wait().unwrap();

    for (dir, exp) in res.iter().enumerate() {
      if *exp > bestexp {
        bestexp = *exp;
        bestdir = dir as i32;
      }
    }


    if bestdir == -1 {
      break;
    }

    board = board.slide(bestdir);
  }

  Ok(board.game_score(0))
}

fn ai_comp_move(board: Board, depth: u8, hash: &mut HashMap<Board, (i32, f32)>, prob: f32) -> f32 {
  if depth <= 0 || prob < 0.0001 {
    return board.heur_score();
  }

  if let Some(entry) = hash.get(&board) {
    let (hash_depth, score) = *entry;
    if hash_depth >= depth as i32 {
      return score;
    }
  }

  let empty = board.empty();
  debug_assert!(empty != 0);

  let prob1 = prob / (empty as f32) * 0.9;
  let prob2 = prob / (empty as f32) * 0.1;

  let mut score = 0f32;
  for tile in 0..16 {
    if board.get_tile(tile) == 0 {
      let move_score_1 = ai_player_move(board.set_tile(tile, 1), depth, hash, prob1);
      let move_score_2 = ai_player_move(board.set_tile(tile, 2), depth, hash, prob2);
      score += move_score_1 * 0.9 + move_score_2 * 0.1;
    }
  }

  score /= empty as f32;

  hash.insert(board, (depth as i32, score));

  score
}

fn ai_player_move(board: Board, depth: u8, hash: &mut HashMap<Board, (i32, f32)>, prob: f32)  -> f32 {
  let mut score = 0f32;

  for dir in 0..4 {
    let new_board = board.slide(dir);
    if new_board == board {
      continue;
    }

    let move_score = ai_comp_move(new_board, depth - 1, hash, prob);
    if move_score > score {
      score = move_score;
    }
  }

  score
}

impl Board {
  fn heur_score(self) -> f32 {
    let trans = self.transpose();
    unsafe {
      SCORE_TABLE.get_unchecked(((self.0 >> 0) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((self.0 >> 16) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((self.0 >> 32) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((self.0 >> 48) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((trans.0 >> 0) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((trans.0 >> 16) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((trans.0 >> 32) & 0xffff) as usize) +
      SCORE_TABLE.get_unchecked(((trans.0 >> 48) & 0xffff) as usize)
    }
  }
}

const SCORE_LOST_PENALTY : f32 = 200000.0f32;
const SCORE_MONOTONICITY_POWER : f32 = 4.0f32;
const SCORE_MONOTONICITY_WEIGHT : f32 = 47.0f32;
const SCORE_SUM_POWER : f32 = 3.5f32;
const SCORE_SUM_WEIGHT : f32 = 11.0f32;
const SCORE_MERGES_WEIGHT : f32 = 700.0f32;
const SCORE_EMPTY_WEIGHT : f32 = 270.0f32;

static mut SCORE_TABLE : [f32; 65536] = [0f32; 65536];

fn init_score_table() {
  for n in 0..65536 {
    let vals = [(n >> 0) & 0xf,
                (n >> 4) & 0xf,
                (n >> 8) & 0xf,
                (n >> 12) & 0xf];

    let mut sum = 0f32;
    let mut empty = 0;
    let mut merges = 0;
    let mut counter = 0;
    let mut prev = 0;
    for rank in vals.iter() {
      sum += (*rank as f32).powf(SCORE_SUM_POWER);
      if *rank == 0 {
        empty += 1;
      } else {
        if prev == *rank {
          counter += 1;
        } else if counter > 0 {
          merges += 1 + counter;
          counter = 0;
        }
        prev = *rank;
      }
    }
    if counter > 0 {
      merges += 1 + counter;
    }

    let mut monotonicity_left = 0f32;
    let mut monotonicity_right = 0f32;
    for j in 1..4 {
      let i = j as usize;
      if vals[i-1] > vals[i] {
        monotonicity_left += (vals[i-1] as f32).powf(SCORE_MONOTONICITY_POWER) - (vals[i] as f32).powf(SCORE_MONOTONICITY_POWER);
      } else {
        monotonicity_right += (vals[i] as f32).powf(SCORE_MONOTONICITY_POWER) - (vals[i-1] as f32).powf(SCORE_MONOTONICITY_POWER);
      }
    }

    let score = SCORE_LOST_PENALTY +
                SCORE_EMPTY_WEIGHT * (empty as f32) +
                SCORE_MERGES_WEIGHT * (merges as f32) -
                SCORE_MONOTONICITY_WEIGHT * if monotonicity_left < monotonicity_right { monotonicity_left } else { monotonicity_right } -
                SCORE_SUM_WEIGHT * sum;
    unsafe { SCORE_TABLE[n] = score; }
  }

  board::init();
}

fn replay(filename: &str) -> Result<(), std::io::Error> {

  struct GameState {
    board: Board,
    bestexp: f32,
    bestdir: i8,
  }

  let mut states: Vec<GameState>;

  {
    let mut f = File::open(filename)?;
    let n = f.metadata()?.len() / 13;
    states = Vec::with_capacity(n as usize);
    for _ in 0..n {
      states.push(GameState {
                    board: Board(f.read_u64::<NativeEndian>()?),
                    bestexp: f.read_f32::<NativeEndian>()?,
                    bestdir: f.read_i8()?,
                  });
    }

    println!("Total moves: {}", n);
  }

  let io = getch::Getch::new()?;

  let mut pos: isize = 0;

  loop {
    let state = &states[pos as usize];

    state.board.print(0, true,
                      &format!("Move: {}      \n\
                                Expected heuristic score: {:.2}      \n\
                                {}\n",
                                pos,
                                state.bestexp,
                                if state.bestdir == -1 {
                                  format!("End of game.         ")
                                } else {
                                  assert!(state.bestdir <= 3);
                                  format!("Decided direction: {}", "RDLU".chars().nth(state.bestdir as usize).unwrap())
                                }
                                ));

    pos += match io.getch()? as char {
      'q' => break,
      'd' => 1,
      's' => -1,
      'f' => 10,
      'a' => -10,
      'D' => 100,
      'S' => -100,
      'F' => 1000,
      'A' => -1000,
      _ => continue,
    };
    pos = std::cmp::max(0, pos);
    pos = std::cmp::min((states.len() - 1) as isize, pos);
  }

  Ok(())
}

fn main() {
  init_score_table();

  let args: Vec<String> = std::env::args().collect();

  if args.len() == 2 && args[1] == "replay" {
    replay("nn.data").unwrap();
  } else {
    ai_play(false, Some("nn.data")).unwrap();
  }
}

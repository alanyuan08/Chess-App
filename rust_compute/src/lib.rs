use pyo3::prelude::*;

pub mod bishop_mask;
pub mod king_mask;
pub mod knight_mask;
pub mod pawn_mask;
pub mod rook_mask;
pub mod queen_mask;
pub mod lmr_table;

pub mod move_command;
pub mod chess_board;
pub mod chess_game;
pub mod zobrist_hash;
pub mod transposition_table;
pub mod search_worker;
pub mod parser;
pub mod nnue_network;
pub mod board_accumlator;
pub mod search_command;
pub mod integration;

use crate::chess_game::{init_attack_tables};
use crate::chess_game::ChessGame;

#[pymodule]
fn rust_compute(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(init_attack_tables, m)?)?;
    m.add_function(wrap_pyfunction!(integration::compute_volatility_batch, m)?)?;
    m.add_class::<ChessGame>()?;

    Ok(())
}
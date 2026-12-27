use std::sync::LazyLock;
use crate::move_command::*;
use rand::prelude::*;

// Standard Piece Map: 6 pieces * 2 colours = 12 total
// We use indices 1-6 for White (P, N, B, R, Q, K) and 7-12 for Black
// Zero Index
const PIECE_TYPES: usize = 13;
const SQUARES: usize = 64;
const CASTLING: usize = 16;
const EN_PASSANT_SQUARES: usize = 65; // 0..=63 = squares (mapped by file), 64 = None (0u64)

#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
pub struct ZobristKeys {
    pub pieces: [[u64; SQUARES]; PIECE_TYPES],
    pub en_passant: [u64; EN_PASSANT_SQUARES],
    pub castling: [u64; CASTLING],
    pub side_to_move: u64,
}

pub static ZOBRIST: LazyLock<ZobristKeys> = LazyLock::new(|| {
    let mut rng = rand::rng();
    let mut keys = ZobristKeys {
        pieces: [[0u64; SQUARES]; PIECE_TYPES],
        en_passant: [0u64; EN_PASSANT_SQUARES],
        castling: [0u64; CASTLING],
        side_to_move: rng.random(),
    };

    for row in keys.pieces.iter_mut().skip(1) {
        for cell in row.iter_mut() {
            *cell = rng.random();
        }
    }
    // Generate 8 file keys and replicate across squares 0..=63; index 64 remains 0u64
    let mut file_keys = [0u64; 8];
    for key in file_keys.iter_mut() {
        *key = rng.random();
    }
    for sq in 0..64 {
        keys.en_passant[sq] = file_keys[sq & 7];
    }
    
    for cell in keys.castling.iter_mut() {
        *cell = rng.random();
    }

    keys
});

// Player Index
pub fn piece_type_zobrist(piece_type: BoardPiece) -> usize {
    piece_type as usize
}

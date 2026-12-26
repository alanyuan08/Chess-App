use std::sync::LazyLock;
use crate::move_command::*;
use rand::prelude::*;

// Standard Piece Map: 6 pieces * 2 colours = 12 total
// We use indices 1-6 for White (P, N, B, R, Q, K) and 7-12 for Black
// Zero Index
const PIECE_TYPES: usize = 13;
const SQUARES: usize = 64;
const CASTLING: usize = 16;

// 0-7 = Files A-H, 8 = No En Passant
const EN_PASSANT_STATES: usize = 9;

// Branchless mapping from square index (0..=63) or no-ep sentinel (64) -> index (0..=8)
const EN_PASSANT_INDEX_LUT: [usize; 65] = {
    let mut lut = [8; 65];
    let mut sq = 0;
    while sq < 64 {
        lut[sq] = sq & 7;
        sq += 1;
    }
    lut
};


#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
pub struct ZobristKeys {
    pub pieces: [[u64; SQUARES]; PIECE_TYPES],
    pub en_passant: [u64; EN_PASSANT_STATES],
    pub castling: [u64; CASTLING],
    pub side_to_move: [u64; 2],
}

pub static ZOBRIST: LazyLock<ZobristKeys> = LazyLock::new(|| {
    let mut rng = rand::rng();
    let mut keys = ZobristKeys {
        pieces: [[0u64; SQUARES]; PIECE_TYPES],
        en_passant: [0u64; EN_PASSANT_STATES],
        castling: [0u64; CASTLING],
        side_to_move: [0u64; 2],
    };

    for row in keys.pieces.iter_mut().skip(1) {
        for cell in row.iter_mut() {
            *cell = rng.random();
        }
    }
    for cell in keys.en_passant.iter_mut() {
        *cell = rng.random();
    }
    for cell in keys.castling.iter_mut() {
        *cell = rng.random();
    }
    for cell in keys.side_to_move.iter_mut() {
        *cell = rng.random();
    }

    keys
});

// Convert Piece Type / Player to hash
pub fn active_player_zobrist(active_player: Side) -> usize {
    active_player as usize
}

// Player Index
pub fn piece_type_zobrist(piece_type: BoardPiece) -> usize {
    piece_type as usize
}

// Convert En Passant Square to hash
pub fn en_passant_zobrist(en_passant: u8) -> usize {
    EN_PASSANT_INDEX_LUT[en_passant as usize]
}
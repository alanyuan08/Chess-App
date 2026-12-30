use crate::move_command::*;
use crate::chess_board::*;
use crate::move_picker::*;
use arrayvec::ArrayVec;

// White: Rank 1 (Indices 0-7)
// e1=4, f1=5, g1=6
pub const WHITE_KINGSIDE_PATH: u64 = 0x70; 

// e1=4, d1=3, c1=2
pub const WHITE_QUEENSIDE_PATH: u64 = 0x1C; 

// Black: Rank 8 (Indices 56-63)
// e8=60, f8=61, g8=62
pub const BLACK_KINGSIDE_PATH: u64 = 0x7000000000000000;

// e8=60, d8=59, c8=58
pub const BLACK_QUEENSIDE_PATH: u64 = 0x1C00000000000000;

 // Square e1 (bit 4)
pub const WHITE_KING_START: u64 = 0x10;

// Square e8 (bit 60)
pub const BLACK_KING_START: u64 = 0x1000000000000000;

// f1, g1
pub const WHITE_KINGSIDE_MOVE_PATH: u64 = WHITE_KINGSIDE_PATH & !WHITE_KING_START;

 // b1, c1, d1
pub const WHITE_QUEENSIDE_MOVE_PATH: u64 = 0x0E;

 // f8, g8
pub const BLACK_KINGSIDE_MOVE_PATH: u64 = BLACK_KINGSIDE_PATH & !BLACK_KING_START;

// b8, c8, d8
pub const BLACK_QUEENSIDE_MOVE_PATH: u64 =  0x0E00000000000000;

// Compute King Attack on Compile
pub const KING_ATTACKS: [u64; 64] = {
    let mut king_attack = [0u64; 64];

    let mut i = 0;
    while i < 64 {
        let r = (i / 8) as i8;
        let f = (i % 8) as i8;

        // The 8 directions for the king
        let directions: [(i8, i8); 8] = 
        [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)];

        let mut d = 0;
        while d < 8 {
            let (dr, df) = directions[d];
            let (cur_r, cur_f) = (r + dr, f + df);
            
            if cur_r >= 0 && cur_r <= 7 && cur_f >= 0 && cur_f <= 7 {
                king_attack[i] |= 1u64 << (cur_r * 8 + cur_f);
            }
            d += 1;
        }
        i += 1;
    }

    king_attack
};

pub fn king_moves(
    chess_board: &ChessBoard,
    player_index: usize,
    opp_index: usize,
    moves: &mut ArrayVec<ForwardMove, 256>,
    mode: MoveGenMode,
    capture_history: &[[[i16; 13]; 64]; 13],
) {
    debug_assert!(player_index < 2 && opp_index < 2);

    let p = player_index & 1;
    let opp = opp_index & 1;

    // White King = index 5, Black King = index 11
    let king_bitboard = chess_board.pieces[p * 6 + 5];
    debug_assert!(king_bitboard != 0, "King bitboard cannot be empty");

    let king = king_bitboard.trailing_zeros() as u8;
    let king_attack_paths = KING_ATTACKS[(king & 63) as usize];

    if mode != MoveGenMode::OnlyTactical {
        // 1. Pseudo-legal quiet king moves (legality deferred to make_move)
        let mut quiet_moves = king_attack_paths & !chess_board.occupied;
        while quiet_moves != 0 {
            let target = quiet_moves.trailing_zeros() as u8;

            debug_assert!(moves.len() < moves.capacity());
            // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
            unsafe {
                moves.push_unchecked(ForwardMove {
                    start_sq: king,
                    end_sq: target,
                    capture_sq: target,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                });
            }
            quiet_moves &= quiet_moves - 1;
        }

        // 2. Castling (unified across White and Black via player_index)
        let (ks_flag, qs_flag, ks_empty, qs_empty, ks_safe, qs_safe) = match chess_board.active_player() {
            Side::WHITE => (
                WHITE_KINGSIDE,
                WHITE_QUEENSIDE,
                WHITE_KINGSIDE_MOVE_PATH,
                WHITE_QUEENSIDE_MOVE_PATH,
                WHITE_KINGSIDE_PATH,
                WHITE_QUEENSIDE_PATH,
            ),
            Side::BLACK => (
                BLACK_KINGSIDE,
                BLACK_QUEENSIDE,
                BLACK_KINGSIDE_MOVE_PATH,
                BLACK_QUEENSIDE_MOVE_PATH,
                BLACK_KINGSIDE_PATH,
                BLACK_QUEENSIDE_PATH,
            ),
            Side::NONE => return,
        };

        let rights = chess_board.castle_rights();
        let occupied = chess_board.occupied;
        let can_ks = (rights & ks_flag) != 0 && (ks_empty & occupied) == 0;
        let can_qs = (rights & qs_flag) != 0 && (qs_empty & occupied) == 0;

        if can_ks || can_qs {
            let opponent_attacks = chess_board.compute_attack_targets(chess_board.opponent_player());

            if can_ks && (ks_safe & opponent_attacks) == 0 {
                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: king,
                        end_sq: king + 2,
                        capture_sq: king + 2,
                        move_type: MoveFlag::KINGSIDECASTLE,
                        pv_score: 0,
                    });
                }
            }

            if can_qs && (qs_safe & opponent_attacks) == 0 {
                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: king,
                        end_sq: king - 2,
                        capture_sq: king - 2,
                        move_type: MoveFlag::QUEENSIDECASTLE,
                        pv_score: 0,
                    });
                }
            }
        }
    }

    // 3. Pseudo-legal king captures (skipped during `OnlyQuiets` stage)
    if mode != MoveGenMode::OnlyQuiets {
        let mut king_captures = king_attack_paths & chess_board.all_pieces[opp];
        if king_captures != 0 {
            let attacker_idx = (p * 6) + (BoardPiece::WKING as usize);
            debug_assert!(attacker_idx < 13);
            // SAFETY: `attacker_idx` is 6 or 12 (`< 13`), matching `capture_history` outer len `13`.
            let attacker_cap_hist = unsafe { capture_history.get_unchecked(attacker_idx) };

            while king_captures != 0 {
                let target = king_captures.trailing_zeros() as u8;

                let victim_piece = chess_board.mailbox_piece(target);
                let victim_val = piece_value(victim_piece);

                let t = (target & 63) as usize;
                let v = victim_piece as usize;
                debug_assert!(v < 13);

                // SAFETY: `t < 64` via `& 63` and `v < 13` via `BoardPiece` invariants.
                let cap_hist = unsafe { *attacker_cap_hist.get_unchecked(t).get_unchecked(v) };

                let pv_score = 10_000 + (victim_val * 10) + (cap_hist / 4);

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: king,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::CAPTURE,
                        pv_score,
                    });
                }
                king_captures &= king_captures - 1;
            }
        }
    }
}
use crate::move_command::*;
use crate::chess_board::*;
use crate::move_picker::*;
use arrayvec::ArrayVec;

// Compute Knight Attack on Compile
pub const KNIGHT_ATTACKS: [u64; 64] = {
    let mut knight_attack = [0u64; 64];

    let mut i = 0;
    while i < 64 {
        let r = (i / 8) as i8;
        let f = (i % 8) as i8;

        // The 8 directions for the knight
        let directions: [(i8, i8); 8] = 
        [(-2, -1), (-1, -2), (1, 2), (2, 1), (1, -2), (2, -1), (-1, 2), (-2, 1)];

        let mut d = 0;
        while d < 8 {
            let (dr, df) = directions[d];
            let (cur_r, cur_f) = (r + dr, f + df);
            
            if cur_r >= 0 && cur_r <= 7 && cur_f >= 0 && cur_f <= 7 {
                knight_attack[i] |= 1u64 << (cur_r * 8 + cur_f);
            }
            d += 1;
        }
        i += 1;
    }

    knight_attack
};

pub fn knight_moves(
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

    // White Knight = index 2, Black Knight = index 8
    let mut knight_bitboard = chess_board.pieces[p * 6 + 2];
    if knight_bitboard == 0 {
        return;
    }

    let gen_quiets = mode != MoveGenMode::OnlyTactical;
    let gen_captures = mode != MoveGenMode::OnlyQuiets;

    let attacker_idx = (p * 6) + (BoardPiece::WKNIGHT as usize);
    let attacker_val: i16 = 300;

    debug_assert!(attacker_idx < 13);
    // SAFETY: `attacker_idx` is 3 or 9 (`< 13`), matching `capture_history` outer len `13`.
    let attacker_cap_hist = unsafe { capture_history.get_unchecked(attacker_idx) };
    let opp_pieces = chess_board.all_pieces[opp];

    while knight_bitboard != 0 {
        let knight = knight_bitboard.trailing_zeros() as u8;
        let knight_attack_paths = KNIGHT_ATTACKS[(knight & 63) as usize];

        if gen_quiets {
            let mut knight_moves = knight_attack_paths & !chess_board.occupied;

            while knight_moves != 0 {
                let target = knight_moves.trailing_zeros() as u8;

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: knight,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                knight_moves &= knight_moves - 1;
            }
        }

        if gen_captures {
            let mut knight_captures = knight_attack_paths & opp_pieces;
            while knight_captures != 0 {
                let target = knight_captures.trailing_zeros() as u8;

                let victim_piece = chess_board.mailbox_piece(target);
                let victim_val = piece_value(victim_piece);
                let mvv_lva = (victim_val * 10) - attacker_val;

                let t = (target & 63) as usize;
                let v = victim_piece as usize;
                debug_assert!(v < 13);

                // SAFETY: `t < 64` via `& 63` and `v < 13` via `BoardPiece` invariants.
                let cap_hist = unsafe { *attacker_cap_hist.get_unchecked(t).get_unchecked(v) };

                // Pure MVV-LVA + capture_history ordering without SEE overhead
                let pv_score = 10_000 + mvv_lva + (cap_hist / 4);

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: knight,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::CAPTURE,
                        pv_score,
                    });
                }
                knight_captures &= knight_captures - 1;
            }
        }

        knight_bitboard &= knight_bitboard - 1;
    }
}
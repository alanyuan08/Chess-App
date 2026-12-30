use crate::move_command::*;
use crate::chess_board::*;
use crate::move_picker::*;
use crate::magic::*;
use arrayvec::ArrayVec;

// Retrieve the Rook Attack Paths for board / position
pub fn rook_attack_paths(sq: u8, board: u64) -> u64 {
    debug_assert!(sq < 64, "Square index out of bounds: {}", sq);
    let s = (sq & 63) as usize;
    let index = ((board & ROOK_MASKS[s]).wrapping_mul(ROOK_MAGIC[s])) >> (64 - ROOK_SHIFT[s]);
    let lookup_idx = (ROOK_OFFSETS[s] + index) as usize;

    debug_assert!(
        lookup_idx < ROOK_ATTACKS.len(),
        "Magic table index {} out of bounds (len={})",
        lookup_idx,
        ROOK_ATTACKS.len()
    );

    unsafe { *ROOK_ATTACKS.get_unchecked(lookup_idx) }
}

pub fn rook_moves(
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

    // White Rook = index 3, Black Rook = index 9
    let mut rook_bitboard = chess_board.pieces[p * 6 + 3];
    if rook_bitboard == 0 {
        return;
    }

    let gen_quiets = mode != MoveGenMode::OnlyTactical;
    let gen_captures = mode != MoveGenMode::OnlyQuiets;

    let attacker_idx = (p * 6) + (BoardPiece::WROOK as usize);
    let attacker_val: i16 = 500;

    debug_assert!(attacker_idx < 13);
    // SAFETY: `attacker_idx` is 4 or 10 (`< 13`), matching `capture_history` outer len `13`.
    let attacker_cap_hist = unsafe { capture_history.get_unchecked(attacker_idx) };
    let opp_pieces = chess_board.all_pieces[opp];

    while rook_bitboard != 0 {
        let rook = rook_bitboard.trailing_zeros() as u8;
        let rook_attack_paths = rook_attack_paths(rook, chess_board.occupied);

        if gen_quiets {
            let mut rook_moves = rook_attack_paths & !chess_board.occupied;
            while rook_moves != 0 {
                let target = rook_moves.trailing_zeros() as u8;

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: rook,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                rook_moves &= rook_moves - 1;
            }
        }

        if gen_captures {
            let mut rook_captures = rook_attack_paths & opp_pieces;
            while rook_captures != 0 {
                let target = rook_captures.trailing_zeros() as u8;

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
                        start_sq: rook,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::CAPTURE,
                        pv_score,
                    });
                }
                rook_captures &= rook_captures - 1;
            }
        }

        rook_bitboard &= rook_bitboard - 1;
    }
}
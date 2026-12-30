use crate::bishop_mask::*;
use crate::rook_mask::*;
use crate::move_command::*;
use crate::chess_board::*;
use crate::move_picker::*;
use arrayvec::ArrayVec;

pub fn queen_moves(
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

    // White Queen = index 4, Black Queen = index 10
    let mut queen_bitboard = chess_board.pieces[p * 6 + 4];
    if queen_bitboard == 0 {
        return;
    }

    let gen_quiets = mode != MoveGenMode::OnlyTactical;
    let gen_captures = mode != MoveGenMode::OnlyQuiets;

    let attacker_idx = (p * 6) + (BoardPiece::WQUEEN as usize);
    let attacker_val: i16 = 900;

    debug_assert!(attacker_idx < 13);
    // SAFETY: `attacker_idx` is 5 or 11 (`< 13`), matching `capture_history` outer len `13`.
    let attacker_cap_hist = unsafe { capture_history.get_unchecked(attacker_idx) };
    let opp_pieces = chess_board.all_pieces[opp];

    while queen_bitboard != 0 {
        let queen = queen_bitboard.trailing_zeros() as u8;

        let rook_attack_paths = rook_attack_paths(queen, chess_board.occupied);
        let bishop_attack_paths = bishop_attack_paths(queen, chess_board.occupied);
        let total_attacks = rook_attack_paths | bishop_attack_paths;

        if gen_quiets {
            let mut queen_moves = total_attacks & !chess_board.occupied;
            while queen_moves != 0 {
                let target = queen_moves.trailing_zeros() as u8;

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: queen,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                queen_moves &= queen_moves - 1;
            }
        }

        if gen_captures {
            let mut queen_captures = total_attacks & opp_pieces;
            while queen_captures != 0 {
                let target = queen_captures.trailing_zeros() as u8;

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
                        start_sq: queen,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::CAPTURE,
                        pv_score,
                    });
                }
                queen_captures &= queen_captures - 1;
            }
        }

        queen_bitboard &= queen_bitboard - 1;
    }
}
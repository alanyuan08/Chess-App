use crate::move_command::*;
use crate::chess_board::*;
use crate::magic::*;
use crate::move_picker::*;
use arrayvec::ArrayVec;

// Retrieve the Bishop Attack Paths for board / position
pub fn bishop_attack_paths(sq: u8, board: u64) -> u64 {
    debug_assert!(sq < 64, "Square index out of bounds: {}", sq);

    let s = (sq & 63) as usize;
    let index = ((board & BISHOP_MASKS[s]).wrapping_mul(BISHOP_MAGIC[s])) >> (64 - BISHOP_SHIFT[s]);
    let lookup_idx = (BISHOP_OFFSETS[s] + index) as usize;

    debug_assert!(
        lookup_idx < BISHOP_ATTACKS.len(),
        "Magic table index {} out of bounds (len={})",
        lookup_idx,
        BISHOP_ATTACKS.len()
    );

    // SAFETY: `BISHOP_MAGIC` and `BISHOP_OFFSETS` are verified at build time
    // to map every masked occupancy within `0..BISHOP_ATTACKS.len()`.
    unsafe { *BISHOP_ATTACKS.get_unchecked(lookup_idx) }
}

pub fn bishop_moves(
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

    // White Bishop = index 1, Black Bishop = index 7
    let mut bishop_bitboard = chess_board.pieces[p * 6 + 1];
    if bishop_bitboard == 0 {
        return;
    }

    let gen_quiets = mode != MoveGenMode::OnlyTactical;
    let gen_captures = mode != MoveGenMode::OnlyQuiets;

    let attacker_idx = (p * 6) + (BoardPiece::WBISHOP as usize);
    let attacker_val: i16 = 300;

    debug_assert!(attacker_idx < 13);
    // SAFETY: `attacker_idx` is 2 or 8 (`< 13`), matching `capture_history` outer len `13`.
    let attacker_cap_hist = unsafe { capture_history.get_unchecked(attacker_idx) };
    let opp_pieces = chess_board.all_pieces[opp];

    while bishop_bitboard != 0 {
        let bishop = bishop_bitboard.trailing_zeros() as u8;
        let bishop_attack_paths = bishop_attack_paths(bishop, chess_board.occupied);

        if gen_quiets {
            let mut bishop_moves = bishop_attack_paths & !chess_board.occupied;

            while bishop_moves != 0 {
                let target = bishop_moves.trailing_zeros() as u8;

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: bishop,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                bishop_moves &= bishop_moves - 1;
            }
        }

        if gen_captures {
            let mut bishop_captures = bishop_attack_paths & opp_pieces;
            while bishop_captures != 0 {
                let target = bishop_captures.trailing_zeros() as u8;

                let victim_piece = chess_board.mailbox_piece(target);
                let victim_val = piece_value(victim_piece);
                let mvv_lva = (victim_val * 10) - attacker_val;

                let t = (target & 63) as usize;
                let v = victim_piece as usize;
                debug_assert!(v < 13);

                // SAFETY: `t < 64` via `& 63` and `v < 13` via `BoardPiece` invariants.
                let cap_hist = unsafe { *attacker_cap_hist.get_unchecked(t).get_unchecked(v) };

                // Base +10_000 puts captures above quiet moves; MVV-LVA and capture_history sort within captures
                let pv_score = 10_000 + mvv_lva + (cap_hist / 4);

                debug_assert!(moves.len() < moves.capacity());
                // SAFETY: Legal moves in any chess position never exceed `moves.capacity()`.
                unsafe {
                    moves.push_unchecked(ForwardMove {
                        start_sq: bishop,
                        end_sq: target,
                        capture_sq: target,
                        move_type: MoveFlag::CAPTURE,
                        pv_score,
                    });
                }
                bishop_captures &= bishop_captures - 1;
            }
        }

        bishop_bitboard &= bishop_bitboard - 1;
    }
}
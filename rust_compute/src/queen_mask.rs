use crate::bishop_mask::*;
use crate::rook_mask::*;
use crate::move_command::*;
use crate::chess_board::*;
use arrayvec::ArrayVec;

pub fn queen_moves(
    chess_board: &ChessBoard,
    player_index: usize,
    opp_index: usize,
    moves: &mut ArrayVec<ForwardMove, 128>,
    only_tactical: bool,
    capture_history: &[[[i16; 13]; 64]; 13],
) {
    // White Queen = index 4, Black Queen = index 10
    let mut queen_bitboard = chess_board.pieces[player_index * 6 + 4];
    let attacker_idx = (player_index * 6) + (BoardPiece::WQUEEN as usize);
    let attacker_val: i16 = 900;

    while queen_bitboard != 0 {
        let queen = queen_bitboard.trailing_zeros() as u8;

        let rook_attack_paths = rook_attack_paths(queen, chess_board.occupied);
        let bishop_attack_paths = bishop_attack_paths(queen, chess_board.occupied);
        let total_attacks = rook_attack_paths | bishop_attack_paths;

        if !only_tactical {
            let mut queen_moves = total_attacks & !chess_board.occupied;
            while queen_moves != 0 {
                let target = queen_moves.trailing_zeros() as u8;
                moves.push(ForwardMove {
                    start_sq: queen,
                    end_sq: target,
                    capture_sq: target,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                });
                queen_moves &= queen_moves - 1;
            }
        }

        let mut queen_captures = total_attacks & chess_board.all_pieces[opp_index];
        while queen_captures != 0 {
            let target = queen_captures.trailing_zeros() as u8;

            let victim_piece = chess_board.mailbox_piece(target);
            let victim_val = piece_value(victim_piece);
            let mvv_lva = (victim_val * 10) - attacker_val;

            let cap_hist = capture_history[attacker_idx][target as usize][victim_piece as usize];

            // Pure MVV-LVA + capture_history ordering without SEE overhead
            let pv_score = 10_000 + mvv_lva + (cap_hist / 4);

            moves.push(ForwardMove {
                start_sq: queen,
                end_sq: target,
                capture_sq: target,
                move_type: MoveFlag::CAPTURE,
                pv_score,
            });
            queen_captures &= queen_captures - 1;
        }

        queen_bitboard &= queen_bitboard - 1;
    }
}
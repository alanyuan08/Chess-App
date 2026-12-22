use crate::move_command::*;
use crate::chess_board::*;
use arrayvec::ArrayVec;

// White: Rank 1 (Indices 0-7)
// e1=4, f1=5, g1=6
const WHITE_KINGSIDE_PATH: u64 = 0x70; 

// e1=4, d1=3, c1=2
const WHITE_QUEENSIDE_PATH: u64 = 0x1C; 

// Black: Rank 8 (Indices 56-63)
// e8=60, f8=61, g8=62
const BLACK_KINGSIDE_PATH: u64 = 0x7000000000000000;

// e8=60, d8=59, c8=58
const BLACK_QUEENSIDE_PATH: u64 = 0x1C00000000000000;

 // Square e1 (bit 4)
const WHITE_KING_START: u64 = 0x10;

// Square e8 (bit 60)
const BLACK_KING_START: u64 = 0x1000000000000000;

// f1, g1
const WHITE_KINGSIDE_MOVE_PATH: u64 = WHITE_KINGSIDE_PATH & !WHITE_KING_START;

 // b1, c1, d1
const WHITE_QUEENSIDE_MOVE_PATH: u64 = 0x0E;

 // f8, g8
const BLACK_KINGSIDE_MOVE_PATH: u64 = BLACK_KINGSIDE_PATH & !BLACK_KING_START;

// b8, c8, d8
const BLACK_QUEENSIDE_MOVE_PATH: u64 =  0x0E00000000000000;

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
    chess_board: &mut ChessBoard,
    player_index: usize,
    opp_index: usize,
    moves: &mut ArrayVec<ForwardMove, 128>,
    only_tactical: bool,
    capture_history: &[[[i16; 13]; 64]; 13],
) {
    let mut king_bitboard = chess_board.kings[player_index];
    let attacker_idx = (player_index * 6) + (BoardPiece::WKING as usize);

    while king_bitboard != 0 {
        let king = king_bitboard.trailing_zeros() as u8;
        let king_attack_paths = KING_ATTACKS[king as usize];

        if !only_tactical {
            // 1. Pseudo-legal quiet king moves (legality deferred to make_move)
            let mut king_moves = king_attack_paths & !chess_board.occupied;
            while king_moves != 0 {
                let target = king_moves.trailing_zeros() as u8;
                moves.push(ForwardMove {
                    start_sq: king,
                    end_sq: target,
                    capture_sq: target,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                });
                king_moves &= king_moves - 1;
            }

            // 2. Castling (must verify transit & start squares are not attacked)
            let rights = chess_board.castle_rights();
            let occupied = chess_board.occupied;

            match chess_board.active_player() {
                Side::WHITE => {
                    let can_kingside = (rights & WHITE_KINGSIDE) != 0
                        && (WHITE_KINGSIDE_MOVE_PATH & occupied) == 0;
                    let can_queenside = (rights & WHITE_QUEENSIDE) != 0
                        && (WHITE_QUEENSIDE_MOVE_PATH & occupied) == 0;

                    if can_kingside || can_queenside {
                        let opponent_attacks = chess_board.compute_attack_targets(chess_board.opponent_player());

                        if can_kingside && (WHITE_KINGSIDE_PATH & opponent_attacks) == 0 {
                            moves.push(ForwardMove {
                                start_sq: king,
                                end_sq: king + 2,
                                capture_sq: king + 2,
                                move_type: MoveFlag::KINGSIDECASTLE,
                                pv_score: 0,
                            });
                        }

                        if can_queenside && (WHITE_QUEENSIDE_PATH & opponent_attacks) == 0 {
                            moves.push(ForwardMove {
                                start_sq: king,
                                end_sq: king - 2,
                                capture_sq: king - 2,
                                move_type: MoveFlag::QUEENSIDECASTLE,
                                pv_score: 0,
                            });
                        }
                    }
                }
                Side::BLACK => {
                    let can_kingside = (rights & BLACK_KINGSIDE) != 0
                        && (BLACK_KINGSIDE_MOVE_PATH & occupied) == 0;
                    let can_queenside = (rights & BLACK_QUEENSIDE) != 0
                        && (BLACK_QUEENSIDE_MOVE_PATH & occupied) == 0;

                    if can_kingside || can_queenside {
                        let opponent_attacks = chess_board.compute_attack_targets(chess_board.opponent_player());

                        if can_kingside && (BLACK_KINGSIDE_PATH & opponent_attacks) == 0 {
                            moves.push(ForwardMove {
                                start_sq: king,
                                end_sq: king + 2,
                                capture_sq: king + 2,
                                move_type: MoveFlag::KINGSIDECASTLE,
                                pv_score: 0,
                            });
                        }

                        if can_queenside && (BLACK_QUEENSIDE_PATH & opponent_attacks) == 0 {
                            moves.push(ForwardMove {
                                start_sq: king,
                                end_sq: king - 2,
                                capture_sq: king - 2,
                                move_type: MoveFlag::QUEENSIDECASTLE,
                                pv_score: 0,
                            });
                        }
                    }
                }
                Side::NONE => {}
            }
        }

        // 3. Pseudo-legal king captures (legality deferred to make_move)
        let mut king_captures = king_attack_paths & chess_board.all_pieces[opp_index];
        while king_captures != 0 {
            let target = king_captures.trailing_zeros() as u8;

            let victim_piece = chess_board.mailbox_piece(target);
            let victim_val = piece_value(victim_piece);
            let cap_hist = capture_history[attacker_idx][target as usize][victim_piece as usize];

            let pv_score: i16 = 10_000 + (victim_val * 10) + (cap_hist / 4);

            moves.push(ForwardMove {
                start_sq: king,
                end_sq: target,
                capture_sq: target,
                move_type: MoveFlag::CAPTURE,
                pv_score,
            });
            king_captures &= king_captures - 1;
        }

        king_bitboard &= king_bitboard - 1;
    }
}
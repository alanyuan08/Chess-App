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
    opponent_attacks: u64, 
    moves: &mut ArrayVec::<ForwardMove, 256>, 
    only_tactical: bool,
    capture_history: &[[[i16; 6]; 64]; 12]
)  {

    let mut king_bitboard = chess_board.kings[player_index];

    // Check if King Capture / Move goes into Check
    while king_bitboard != 0 {
        let king = king_bitboard.trailing_zeros() as u8;
        let king_attack_paths = KING_ATTACKS[king as usize];

        let king_safe_squares = king_attack_paths & !opponent_attacks;

        if !only_tactical {
            let mut king_moves = king_safe_squares & !chess_board.occupied;
            while king_moves != 0 {
                let target = king_moves.trailing_zeros() as u8;
                moves.push(ForwardMove { 
                    start_sq: king, 
                    end_sq: target, 
                    capture_sq: target,
                    move_type: MoveFlag::MOVE, 
                    pv_score: 0
                });
                king_moves &= king_moves - 1;
            }

            // Check for Queen / King Side Castle
            match chess_board.active_player() {
                Side::WHITE => {
                    if (chess_board.castle_rights() & WHITE_KINGSIDE) != 0 
                        && (WHITE_KINGSIDE_PATH & opponent_attacks) == 0 
                            && (WHITE_KINGSIDE_MOVE_PATH & chess_board.occupied) == 0 {
                                moves.push(
                                    ForwardMove { 
                                        start_sq: king, 
                                        end_sq: king + 2, 
                                        capture_sq: king + 2,
                                        move_type: MoveFlag::KINGSIDECASTLE, 
                                        pv_score: 0
                                    }
                                );
                    }

                    if (chess_board.castle_rights() & WHITE_QUEENSIDE) != 0 
                        && (WHITE_QUEENSIDE_PATH & opponent_attacks) == 0
                            && (WHITE_QUEENSIDE_MOVE_PATH & chess_board.occupied) == 0 {
                                moves.push(
                                    ForwardMove { 
                                        start_sq: king, 
                                        end_sq: king - 2, 
                                        capture_sq: king - 2,
                                        move_type: MoveFlag::QUEENSIDECASTLE, 
                                        pv_score: 0
                                    }
                                );
                    }
                },
                Side::BLACK => {
                    if (chess_board.castle_rights() & BLACK_KINGSIDE) != 0 
                        && (BLACK_KINGSIDE_PATH & opponent_attacks) == 0 
                            && (BLACK_KINGSIDE_MOVE_PATH & chess_board.occupied) == 0 {
                                moves.push(
                                    ForwardMove { 
                                        start_sq: king, 
                                        end_sq: king + 2, 
                                        capture_sq: king + 2,
                                        move_type: MoveFlag::KINGSIDECASTLE, 
                                        pv_score: 0 
                                    }
                                );
                    }

                    if (chess_board.castle_rights() & BLACK_QUEENSIDE) != 0 
                        && (BLACK_QUEENSIDE_PATH & opponent_attacks) == 0 
                            && (BLACK_QUEENSIDE_MOVE_PATH & chess_board.occupied) == 0 {
                                moves.push(
                                    ForwardMove { 
                                        start_sq: king, 
                                        end_sq: king - 2, 
                                        capture_sq: king - 2,
                                        move_type: MoveFlag::QUEENSIDECASTLE, 
                                        pv_score: 0 
                                    }
                                );
                    }
                },
                Side::NONE => {},
            }
        }

        let attacker_idx = (player_index * 6) + (BoardPiece::WKING.to_victim_type() as usize);
        let mut king_captures = king_safe_squares & chess_board.all_pieces[opp_index];
        while king_captures != 0 {
            let target = king_captures.trailing_zeros() as u8;

            let victim_piece = chess_board.mailbox_piece(target);
            let victim_val = piece_value(victim_piece);
            let cap_hist = capture_history[attacker_idx][target as usize]
                [victim_piece.to_victim_type() as usize];

            // All legal king captures are safe (undefended)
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
use crate::move_command::*;
use arrayvec::ArrayVec;
use crate::chess_board::*;

pub const NOT_A_FILE: u64 = 0xFEFE_FEFE_FEFE_FEFE;
pub const NOT_H_FILE: u64 = 0x7F7F_7F7F_7F7F_7F7F;

const RANK_1: u64 = 0x0000_0000_0000_00FF;
const RANK_2: u64 = 0x0000_0000_0000_FF00;

const RANK_7: u64 = 0x00FF_0000_0000_0000;
const RANK_8: u64 = 0xFF00_0000_0000_0000;

const EN_PASSANT_PV_SCORE: i16 = 10_900;

// Return Squares that could be attacked / Used for King Safety
#[inline(always)]
pub fn white_pawn_attacks(white_pawns: u64) -> u64 {
    // Left capture (North-West): shift 7, source pawns cannot be on the A-file
    let captures_left = (white_pawns & NOT_A_FILE) << 7;
    
    // Right capture (North-East): shift 9, source pawns cannot be on the H-file
    let captures_right = (white_pawns & NOT_H_FILE) << 9;
    
    captures_left | captures_right
}

#[inline(always)]
pub fn black_pawn_attacks(black_pawns: u64) -> u64 {
    // Left capture (South-West): shift 9, source pawns cannot be on the A-file
    let captures_left = (black_pawns & NOT_A_FILE) >> 9;
    
    // Right capture (South-East): shift 7, source pawns cannot be on the H-file
    let captures_right = (black_pawns & NOT_H_FILE) >> 7;
    
    captures_left | captures_right
}

// Return Squares that can be captured via En Passant
pub fn white_en_passant_attacks(white_pawns: u64, en_passant_sq: u8) -> u64 {
    // Convert Square to board
    let en_passant_board = 1u64 << en_passant_sq;

    // Left / Right Capture points
    let attacks_left = (white_pawns << 7) & NOT_A_FILE;
    let attacks_right = (white_pawns << 9) & NOT_H_FILE;

    let all_pawn_attacks = attacks_left | attacks_right;
    
    // en_passant_board stores the attack destination 
    let valid_destination = all_pawn_attacks & en_passant_board;
    valid_destination >> 8
}

// Return Squares that can be captured via En Passant
pub fn black_en_passant_attacks(black_pawns: u64, en_passant_sq: u8) -> u64 {
    // Convert Square to board
    let en_passant_board = 1u64 << en_passant_sq;

    // Left / Right Capture points
    let attacks_left = (black_pawns >> 9) & NOT_H_FILE;
    let attacks_right = (black_pawns >> 7) & NOT_A_FILE;
    
    let all_pawn_attacks = attacks_left | attacks_right;
    
    let valid_destination = all_pawn_attacks & en_passant_board;
    valid_destination << 8
}

pub fn white_pawn_moves(
    chess_board: &mut ChessBoard, 
    player_index: usize, 
    opp_index: usize,
    moves: &mut ArrayVec::<ForwardMove, 256>,
    only_tactical: bool,
    capture_history: &[[[i16; 6]; 64]; 12]
)  {

    let white_pawns = chess_board.pawns[player_index];
    let black_pieces = chess_board.all_pieces[opp_index];
    let occupancy = chess_board.occupied;

    let ep = chess_board.en_passant();
    let en_passant_board: u64 = ((ep < 64) as u64) << (ep & 63);

    if !only_tactical {
        // --- Aggregating Single Pushes (No Promotion) ---
        let mut one_move = ((white_pawns & !RANK_7) << 8) & !occupancy;
        while one_move != 0 {
            let target = one_move.trailing_zeros() as u8;
            moves.push(
                ForwardMove { 
                    start_sq: target - 8, 
                    end_sq: target, 
                    capture_sq: target,
                    move_type: MoveFlag::MOVE, 
                    pv_score: 0 
                }
            );
            one_move &= one_move - 1;
        }

        // --- Aggregating Double Pushes ---
        let single_move = ((white_pawns & RANK_2) << 8) & !occupancy;
        let mut double_move = (single_move << 8) & !occupancy;
        while double_move != 0 {
            let target = double_move.trailing_zeros() as u8;
            moves.push(
                ForwardMove { 
                    start_sq: target - 16, 
                    end_sq: target, 
                    capture_sq: target,
                    move_type: MoveFlag::PAWNOPENMOVE, 
                    pv_score: 0
                }
            );
            double_move &= double_move - 1;
        }
    }

    // --- Aggregating Single Pushes (Promotion) ---
    let mut promotion_move = ((white_pawns & RANK_7) << 8) & !occupancy;
    while promotion_move != 0 {
        let target = promotion_move.trailing_zeros() as u8;
        
        moves.push(ForwardMove { 
            start_sq: target - 8, 
            end_sq: target, 
            capture_sq: target,
            move_type: MoveFlag::PROMOTIONQUEEN, 
            pv_score: 30_000 
        });

        if !only_tactical {
            moves.push(ForwardMove { 
                start_sq: target - 8, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONROOK, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target - 8, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONBISHOP, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target - 8, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONKNIGHT, 
                pv_score: -500 
            });
        }

        promotion_move &= promotion_move - 1;
    }

    // --- Aggregating Capture (No Promotion) ---
    let left_captures = (white_pawns << 7) & NOT_H_FILE & black_pieces;
    let right_captures = (white_pawns << 9) & NOT_A_FILE & black_pieces;

    let attacker_idx = BoardPiece::WPAWN.to_nnue_type() as usize; // 0

    let mut left_capture_no_promotion = left_captures & !RANK_8;
    while left_capture_no_promotion != 0 {
        let target = left_capture_no_promotion.trailing_zeros() as u8;

        let victim_piece = chess_board.mailbox_piece(target);
        let captured_piece_val = piece_value(victim_piece);
        let cap_hist = capture_history[attacker_idx][target as usize]
            [victim_piece.to_victim_type() as usize];

        let pv_score = 10_000 + (captured_piece_val * 10) - 100 + (cap_hist / 4);

        moves.push(
            ForwardMove { 
                start_sq: target - 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::CAPTURE, 
                pv_score 
            }
        );
        left_capture_no_promotion &= left_capture_no_promotion - 1;
    }

    let mut right_capture_no_promotion = right_captures & !RANK_8;
    while right_capture_no_promotion != 0 {
        let target = right_capture_no_promotion.trailing_zeros() as u8;

        let victim_piece = chess_board.mailbox_piece(target);
        let victim_val = piece_value(victim_piece);
        let cap_hist = capture_history[attacker_idx][target as usize]
            [victim_piece.to_victim_type() as usize];

        let pv_score = 10_000 + (victim_val * 10) - 100 + (cap_hist / 4);

        moves.push(
            ForwardMove { 
                start_sq: target - 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::CAPTURE, 
                pv_score 
            }
        );
        right_capture_no_promotion &= right_capture_no_promotion - 1;
    }

    // --- Aggregating Capture (Promotion) ---
    let mut left_capture_promotion = left_captures & RANK_8;
    while left_capture_promotion != 0 {
        let target = left_capture_promotion.trailing_zeros() as u8;
        moves.push(ForwardMove { 
            start_sq: target - 7, 
            end_sq: target, 
            capture_sq: target,
            move_type: MoveFlag::PROMOTIONQUEEN, 
            pv_score: 30_000 
        });

        // Under-promotions: Pushed past 1000 so they are evaluated after quiet moves
        if !only_tactical {
            moves.push(ForwardMove { 
                start_sq: target - 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONROOK, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target - 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONBISHOP, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target - 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONKNIGHT, 
                pv_score: -500 
            });
        }
        left_capture_promotion &= left_capture_promotion - 1;
    }

    let mut right_capture_promotion = right_captures & RANK_8;
    while right_capture_promotion != 0 {
        let target = right_capture_promotion.trailing_zeros() as u8;
        moves.push(ForwardMove { 
            start_sq: target - 9, 
            end_sq: target, 
            capture_sq: target,
            move_type: MoveFlag::PROMOTIONQUEEN, 
            pv_score: 30_000 
        });

        // Under-promotions: Pushed past 1000 so they are evaluated after quiet moves
        if !only_tactical {
            moves.push(ForwardMove { 
                start_sq: target - 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONROOK, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target - 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONBISHOP, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target - 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONKNIGHT, 
                pv_score: -500 
            });
        }
        right_capture_promotion &= right_capture_promotion - 1;
    }

    // --- Aggregating En Passant
    // NOTE - move_piece is the heaviest operation, start_sq / end_sq should be the 
    // start / end location of the pawn being moved 
    let pawn_victim_idx = BoardPiece::WPAWN.to_victim_type() as usize;

    let mut left_attackers = (en_passant_board >> 9) & NOT_H_FILE & white_pawns;
    while left_attackers != 0 {
        let from = left_attackers.trailing_zeros() as u8;
        let end_sq = from + 9;
        let cap_hist = capture_history[attacker_idx][end_sq as usize][pawn_victim_idx];

        moves.push(
            ForwardMove { 
                start_sq: from, 
                end_sq, 
                capture_sq: from + 1, 
                move_type: MoveFlag::ENPASSANT, 
                pv_score: EN_PASSANT_PV_SCORE + (cap_hist / 4),
            }
        );
        left_attackers &= left_attackers - 1;
    }

    let mut right_attackers = (en_passant_board >> 7) & NOT_A_FILE & white_pawns;
    while right_attackers != 0 {
        let from = right_attackers.trailing_zeros() as u8;
        let end_sq = from + 7;
        let cap_hist = capture_history[attacker_idx][end_sq as usize][pawn_victim_idx];

        moves.push(
            ForwardMove { 
                start_sq: from, 
                end_sq, 
                capture_sq: from - 1,
                move_type: MoveFlag::ENPASSANT, 
                pv_score: EN_PASSANT_PV_SCORE + (cap_hist / 4),
            }
        );
        right_attackers &= right_attackers - 1;
    }
}

pub fn black_pawn_moves(
    chess_board: &mut ChessBoard, 
    player_index: usize, 
    opp_index: usize,
    moves: &mut ArrayVec::<ForwardMove, 256>,
    only_tactical: bool,
    capture_history: &[[[i16; 6]; 64]; 12]
)  {

    let black_pawns = chess_board.pawns[player_index];
    let white_pieces = chess_board.all_pieces[opp_index];
    let occupancy = chess_board.occupied;

    let ep = chess_board.en_passant();
    let en_passant_board: u64 = ((ep < 64) as u64) << (ep & 63);

    if !only_tactical {
        // --- Aggregating Single Pushes (No Promotion) ---
        let mut one_move = ((black_pawns & !RANK_2) >> 8) & !occupancy;
        while one_move != 0 {
            let target = one_move.trailing_zeros() as u8;
            moves.push(
                ForwardMove { 
                    start_sq: target + 8, 
                    end_sq: target, 
                    capture_sq: target,
                    move_type: MoveFlag::MOVE, 
                    pv_score: 0
                }
            );
            one_move &= one_move - 1;
        }

        // --- Aggregating Double Pushes ---
        let single_move = ((black_pawns & RANK_7) >> 8) & !occupancy;
        let mut double_move = (single_move >> 8) & !occupancy;
        while double_move != 0 {
            let target = double_move.trailing_zeros() as u8;
            moves.push(
                ForwardMove { 
                    start_sq: target + 16, 
                    end_sq: target, 
                    capture_sq: target,
                    move_type: MoveFlag::PAWNOPENMOVE, 
                    pv_score: 0 
                }
            );
            double_move &= double_move - 1;
        }
    }

    // --- Aggregating Single Pushes (Promotion) ---
    let mut promotion_move = ((black_pawns & RANK_2) >> 8) & !occupancy;
    while promotion_move != 0 {
        let target = promotion_move.trailing_zeros() as u8;
        // 1. Queen Promotion: Highest priority (most negative)
        moves.push(ForwardMove { 
            start_sq: target + 8, 
            end_sq: target, 
            capture_sq: target,
            move_type: MoveFlag::PROMOTIONQUEEN, 
            pv_score: 30_000 
        });

        // 2. Under-promotions: Pushed past 1000 so they are evaluated after quiet moves
        if !only_tactical {
            moves.push(ForwardMove { 
                start_sq: target + 8, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONROOK, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target + 8, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONBISHOP, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target + 8, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONKNIGHT, 
                pv_score: -500 
            });
        }
        promotion_move &= promotion_move - 1;
    }

    // --- Aggregating Capture (No Promotion) ---
    let left_captures = (black_pawns >> 9) & NOT_H_FILE & white_pieces;
    let right_captures = (black_pawns >> 7) & NOT_A_FILE & white_pieces;

    let attacker_idx = BoardPiece::BPAWN.to_nnue_type() as usize;
    let mut left_capture_no_promotion = left_captures & !RANK_1;
    while left_capture_no_promotion != 0 {
        let target = left_capture_no_promotion.trailing_zeros() as u8;

        let victim_piece = chess_board.mailbox_piece(target);
        let captured_piece_val = piece_value(victim_piece);
        let cap_hist = capture_history[attacker_idx][target as usize]
            [victim_piece.to_victim_type() as usize];

        let pv_score = 10_000 + (captured_piece_val * 10) - 100 + (cap_hist / 4);

        moves.push(
            ForwardMove { 
                start_sq: target + 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::CAPTURE, 
                pv_score 
            }
        );
        left_capture_no_promotion &= left_capture_no_promotion - 1;
    }

    let mut right_capture_no_promotion = right_captures & !RANK_1;
    while right_capture_no_promotion != 0 {
        let target = right_capture_no_promotion.trailing_zeros() as u8;

        let victim_piece = chess_board.mailbox_piece(target);
        let captured_piece_val = piece_value(victim_piece);
        let cap_hist = capture_history[attacker_idx][target as usize]
            [victim_piece.to_victim_type() as usize];

        let pv_score = 10_000 + (captured_piece_val * 10) - 100 + (cap_hist / 4);

        moves.push(
            ForwardMove { 
                start_sq: target + 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::CAPTURE, 
                pv_score 
            }
        );
        right_capture_no_promotion &= right_capture_no_promotion - 1;
    }

    // --- Aggregating Capture (Promotion) ---
    let mut left_capture_promotion = left_captures & RANK_1;
    while left_capture_promotion != 0 {
        let target = left_capture_promotion.trailing_zeros() as u8;
        // 1. Queen Promotion: Highest priority (most negative)
        moves.push(ForwardMove { 
            start_sq: target + 9, 
            end_sq: target, 
            capture_sq: target,
            move_type: MoveFlag::PROMOTIONQUEEN, 
            pv_score: 30_000 
        });

        // 2. Under-promotions: Pushed past 1000 so they are evaluated after quiet moves
        if !only_tactical {
            moves.push(ForwardMove { 
                start_sq: target + 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONROOK, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target + 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONBISHOP, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target + 9, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONKNIGHT, 
                pv_score: -500 
            });
        }
        left_capture_promotion &= left_capture_promotion - 1;
    }

    let mut right_capture_promotion = right_captures & RANK_1;
    while right_capture_promotion != 0 {
        let target = right_capture_promotion.trailing_zeros() as u8;
        // 1. Queen Promotion: Highest priority (most negative)
        moves.push(ForwardMove { 
            start_sq: target + 7, 
            end_sq: target, 
            capture_sq: target,
            move_type: MoveFlag::PROMOTIONQUEEN, 
            pv_score: 30_000 
        });

        // 2. Under-promotions: Pushed past 1000 so they are evaluated after quiet moves
        if !only_tactical {
            moves.push(ForwardMove { 
                start_sq: target + 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONROOK, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target + 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONBISHOP, 
                pv_score: -500 
            });
            moves.push(ForwardMove { 
                start_sq: target + 7, 
                end_sq: target, 
                capture_sq: target,
                move_type: MoveFlag::PROMOTIONKNIGHT, 
                pv_score: -500 
            });
        }
        right_capture_promotion &= right_capture_promotion - 1;
    }

    // --- Aggregating En Passant
    let pawn_victim_idx = BoardPiece::WPAWN.to_victim_type() as usize;
    let mut left_attackers = (en_passant_board << 7) & NOT_H_FILE & black_pawns;
    while left_attackers != 0 {
        let from = left_attackers.trailing_zeros() as u8;
        let end_sq = from - 7;
        let cap_hist = capture_history[attacker_idx][end_sq as usize][pawn_victim_idx];

        moves.push(
            ForwardMove { 
                start_sq: from, 
                end_sq, 
                capture_sq: from + 1,
                move_type: MoveFlag::ENPASSANT, 
                pv_score: EN_PASSANT_PV_SCORE + (cap_hist / 4),
            }
        );
        left_attackers &= left_attackers - 1;
    }

    let mut right_attackers = (en_passant_board << 9) & NOT_A_FILE & black_pawns;
    while right_attackers != 0 {
        let from = right_attackers.trailing_zeros() as u8;
        let end_sq = from - 9;
        let cap_hist = capture_history[attacker_idx][end_sq as usize][pawn_victim_idx];

        moves.push(
            ForwardMove { 
                start_sq: from, 
                end_sq, 
                capture_sq: from - 1,
                move_type: MoveFlag::ENPASSANT, 
                pv_score: EN_PASSANT_PV_SCORE + (cap_hist / 4),
            }
        );
        right_attackers &= right_attackers - 1;
    }
}
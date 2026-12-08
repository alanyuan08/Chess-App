use crate::move_command::*;
use crate::chess_board::*;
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
    chess_board: &mut ChessBoard, 
    player_index: usize, 
    opp_index: usize,
    moves: &mut ArrayVec::<ForwardMove, 256>,
    only_tactical: bool,
    capture_history: &[[[i16; 6]; 64]; 12],
    see_threshold: i16,
)  {

    let mut knight_bitboard = chess_board.knights[player_index];

    while knight_bitboard != 0 {
        let knight = knight_bitboard.trailing_zeros() as u8;
        let knight_attack_paths = KNIGHT_ATTACKS[knight as usize];

        if !only_tactical {
            let mut knight_moves = knight_attack_paths & !chess_board.occupied;

            while knight_moves != 0 {
                let target = knight_moves.trailing_zeros() as u8;
                moves.push(
                    ForwardMove { 
                        start_sq: knight, 
                        end_sq: target, 
                        capture_sq: target,
                        move_type: MoveFlag::MOVE, 
                        pv_score: 0
                    }
                );
                knight_moves &= knight_moves - 1;
            }
        }

        let attacker_idx = (player_index * 6) + (BoardPiece::WKNIGHT.to_victim_type() as usize);
        let mut knight_captures = knight_attack_paths & chess_board.all_pieces[opp_index];
        while knight_captures != 0 {
            let target = knight_captures.trailing_zeros() as u8;

            let victim_piece = chess_board.mailbox_piece(target);
            let victim_val = piece_value(victim_piece);
            let attacker_val: i16 = 300;
            let mvv_lva = (victim_val * 10) - attacker_val;

            let cap_hist = capture_history[attacker_idx][target as usize]
                [victim_piece.to_victim_type() as usize];

            // Evaluate the exchange sequence starting with the knight
            let see_score = chess_board.see(knight, target, attacker_val, victim_val);
            let effective_see = see_score + (cap_hist / 32);

            // Good/equal captures (or history-rescued sacrifices) -> +10_000; losing captures -> -10_000
            let tier_sign = ((effective_see >= see_threshold) as i16) * 2 - 1;
            let pv_score = (tier_sign * 10_000) + mvv_lva + (cap_hist / 4);

            moves.push(ForwardMove {
                start_sq: knight,
                end_sq: target,
                capture_sq: target,
                move_type: MoveFlag::CAPTURE,
                pv_score,
            });
            knight_captures &= knight_captures - 1;
        }

        knight_bitboard &= knight_bitboard - 1;
    }
}
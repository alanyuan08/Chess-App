use std::cell::UnsafeCell;
use std::sync::Once;

use crate::move_command::*;
use crate::chess_board::*;
use arrayvec::ArrayVec;

// Mask the Irrelevant Bits no in the Diagonal Path
pub const ROOK_MASKS: [u64; 64] = {
    let mut masks = [0u64; 64];
    let mut i = 0;
    while i < 64 {
        masks[i] = mask(i as u8);
        i += 1;
    }
    masks
};

// Compute the number of significant bits to shift 
pub const ROOK_SHIFT: [u64; 64] = {
    let mut shifts = [0u64; 64];
    let mut i = 0;
    while i < 64 {
        shifts[i] = mask(i as u8).count_ones() as u64;
        i += 1;
    }
    shifts
};

// Compute the offset for the calculation 
pub const ROOK_OFFSETS: [u64; 64] = {
    let mut offset = [0u64; 64];

    let mut i = 0;
    let mut agg = 0;
    while i < 64 {
        offset[i] = agg;
        agg += 1 << ROOK_SHIFT[i];
        i += 1;
    }

    offset
};

/// Computes the total size of the rook attack table
const fn rook_table_size() -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < 64 {
        total += 1 << ROOK_SHIFT[i];
        i += 1;
    }
    total
}

pub const ROOK_ATTACK_SIZE: usize = rook_table_size();

static ROOK_MAGIC: AttackTable<64> = AttackTable(UnsafeCell::new([0; 64]));
static ROOK_ATTACKS: AttackTable<ROOK_ATTACK_SIZE> =
    AttackTable(UnsafeCell::new([0; ROOK_ATTACK_SIZE]));
static INIT_ROOK: Once = Once::new();

/// Initializes `ROOK_MAGIC` and `ROOK_ATTACKS` exactly once across all threads.
/// Call this at the top of `main()` alongside `init_bishop_attacks()`.
pub fn init_rook_attacks() {
    INIT_ROOK.call_once(|| {
        unsafe {
            // SAFETY: `Once::call_once` guarantees exclusive mutable access to both inner arrays
            // during initialization and blocks concurrent callers until completion.
            let magic_numbers = &mut *ROOK_MAGIC.0.get();
            let rook_attack = &mut *ROOK_ATTACKS.0.get();

            for i in 0..64 {
                let magic_number = compute_rook_magic(i);
                magic_numbers[i] = magic_number;

                let shift = ROOK_SHIFT[i];
                let mask = ROOK_MASKS[i];
                let offset = ROOK_OFFSETS[i];

                let mut board = mask;
                loop {
                    let index = (board.wrapping_mul(magic_number)) >> (64 - shift);
                    let attack = compute_rook_attacks(i, board);
                    rook_attack[(offset + index) as usize] = attack;

                    if board == 0 {
                        break;
                    }
                    board = board.wrapping_sub(1) & mask;
                }
            }
        }
    });
}

// Retrieve the Rook Attack Paths for board / position
pub fn rook_attack_paths(sq: u8, board: u64) -> u64 {
    debug_assert!(
        INIT_ROOK.is_completed(),
        "init_rook_attacks() must be called before lookup"
    );

    unsafe {
        // SAFETY: `sq` is within 0..64, `INIT_ROOK` has completed initialization,
        // and no thread mutates `ROOK_MAGIC` or `ROOK_ATTACKS` after initialization.
        let magics = &*ROOK_MAGIC.0.get();
        let table = &*ROOK_ATTACKS.0.get();

        let magic_number = *magics.get_unchecked(sq as usize);
        let shift = *ROOK_SHIFT.get_unchecked(sq as usize);
        let mask = *ROOK_MASKS.get_unchecked(sq as usize);
        let offset = *ROOK_OFFSETS.get_unchecked(sq as usize);

        let index = ((board & mask).wrapping_mul(magic_number)) >> (64 - shift);

        *table.get_unchecked((offset + index) as usize)
    }
}

pub const fn mask(sq: u8) -> u64 {
    let mut mask: u64 = 0;
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;

    // Horizontal Searches 
    let horizontal_directions: [i8; 2] = [1, -1];
    let mut d = 0;
    while d < 2 {
        let dr = horizontal_directions[d];
        let mut cur_r = r + dr;
        while cur_r > 0 && cur_r < 7 {
            mask |= 1u64 << (cur_r * 8 + f);
            cur_r += dr;
        }
        d += 1;
    }

    // Vertical Searches 
    let vertical_directions: [i8; 2] = [1, -1];
    let mut d = 0;
    while d < 2 {
        let df = vertical_directions[d];
        let mut cur_f = f + df;
        while cur_f > 0 && cur_f < 7 {
            mask |= 1u64 << (r * 8 + cur_f);
            cur_f += df;
        }
        d += 1;
    }
    mask
}

// Compute Rook Attack Targets - Including First Obstacle
pub const fn compute_rook_attacks(sq: usize, occupancy: u64) -> u64 {
    let mut attacks = 0u64;    
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;

     // Vertical Directions (North and South)
    let vertical_directions: [i8; 2] = [1, -1];
    let mut d = 0;
    while d < 2 {
        let dr = vertical_directions[d];
        let mut cur_r = r + dr;
        // Only skip the LAST square in each direction
        while cur_r >= 0 && cur_r <= 7 {
            let target_bit = 1u64 << (cur_r * 8 + f);
            attacks |= target_bit;
            
            if (occupancy & target_bit) != 0 {
                break;
            }
            cur_r += dr;
        }
        d += 1;
    }

     // Horizontal Directions (East and West)
    let horizontal_directions: [i8; 2] = [1, -1];
    let mut d = 0;
    while d < 2 {
        let df = horizontal_directions[d];
        let mut cur_f = f + df;
        // Only skip the LAST square in each direction
         while cur_f >= 0 && cur_f <= 7 {
            let target_bit = 1u64 << (r * 8 + cur_f);

            attacks |= target_bit;
            if (occupancy & target_bit) != 0 {
                break;
            }
            cur_f += df;
        }
        d += 1;
    }

    attacks
}

// Compute Rook Magic -> RunTime
pub fn compute_rook_magic(sq: usize) -> u64 {
    let shift = ROOK_SHIFT[sq];
    let mask = ROOK_MASKS[sq];
    let size = 1 << shift;

    let mut seed: u64 = 0x12345678;

    loop {
        // Rust RNG is generated at compile time and not run run
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        
        let magic_candidate = seed & (seed.rotate_left(15)) & (seed.rotate_left(31));

        let mut results = vec![0u64; size];
        let mut found = true;

        // Ripply-Carry - Iterative until 0 
        // s = (s - 1) & m
        // Find Magic Number such that this is unique hash
        // (Board & Mask) * Magic Number >> (64 - n)
        let mut board = mask;
        loop {
            let index = (board.wrapping_mul(magic_candidate)) >> (64 - shift);
            let attack = compute_rook_attacks(sq, board);

            if results[index as usize] == 0 {
                results[index as usize] = attack;
            } else if results[index as usize] != attack {
                found = false;
                break;
            }

            if board == 0 { break; } 
            board = board.wrapping_sub(1) & mask;
        }

        if found {
            return magic_candidate;
        }
    }
}

pub fn rook_moves(
    chess_board: &mut ChessBoard,
    player_index: usize,
    opp_index: usize,
    moves: &mut ArrayVec<ForwardMove, 128>,
    only_tactical: bool,
    capture_history: &[[[i16; 13]; 64]; 13],
    see_threshold: i16,
) {
    let mut rook_bitboard = chess_board.rooks[player_index];
    let attacker_idx = (player_index * 6) + (BoardPiece::WROOK as usize);

    while rook_bitboard != 0 {
        let rook = rook_bitboard.trailing_zeros() as u8;

        let rook_attack_paths = rook_attack_paths(rook, chess_board.occupied);

        if !only_tactical {
            let mut rook_moves = rook_attack_paths & !chess_board.occupied;
            while rook_moves != 0 {
                let target = rook_moves.trailing_zeros() as u8;
                moves.push(ForwardMove {
                    start_sq: rook,
                    end_sq: target,
                    capture_sq: target,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                });
                rook_moves &= rook_moves - 1;
            }
        }

        let mut rook_captures = rook_attack_paths & chess_board.all_pieces[opp_index];
        while rook_captures != 0 {
            let target = rook_captures.trailing_zeros() as u8;

            let victim_piece = chess_board.mailbox_piece(target);
            let victim_val = piece_value(victim_piece);
            let attacker_val: i16 = 500;
            let mvv_lva = (victim_val * 10) - attacker_val;

            let cap_hist = capture_history[attacker_idx][target as usize][victim_piece as usize];

            // Evaluate the exchange sequence starting with the rook
            let see_score = chess_board.see(rook, target, attacker_val, victim_val);
            let effective_see = see_score + (cap_hist / 32);

            // Good/equal captures (or history-rescued exchange sacrifices) -> +10_000; losing captures -> -10_000
            let tier_sign = ((effective_see >= see_threshold) as i16) * 2 - 1;
            let pv_score = (tier_sign * 10_000) + mvv_lva + (cap_hist / 4);

            moves.push(ForwardMove {
                start_sq: rook,
                end_sq: target,
                capture_sq: target,
                move_type: MoveFlag::CAPTURE,
                pv_score,
            });
            rook_captures &= rook_captures - 1;
        }

        rook_bitboard &= rook_bitboard - 1;
    }
}
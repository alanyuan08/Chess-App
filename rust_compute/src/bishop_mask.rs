use std::cell::UnsafeCell;
use std::sync::Once;

use crate::move_command::*;
use crate::chess_board::*;
use arrayvec::ArrayVec;

// Mask the Irrelevant Bits no in the Diagonal Path
pub const BISHOP_MASKS: [u64; 64] = {
    let mut masks = [0u64; 64];
    let mut i = 0;
    while i < 64 {
        masks[i] = mask(i as u8);
        i += 1;
    }
    masks
};

// Compute the number of significant bits to shift 
pub const BISHOP_SHIFT: [u64; 64] = {
    let mut shifts = [0u64; 64];
    let mut i = 0;
    while i < 64 {
        shifts[i] = mask(i as u8).count_ones() as u64;
        i += 1;
    }
    shifts
};

// Compute the offset for the calculation 
pub const BISHOP_OFFSETS: [u64; 64] = {
    let mut offset = [0u64; 64];

    let mut i = 0;
    let mut agg = 0;
    while i < 64 {
        offset[i] = agg;
        agg += 1 << BISHOP_SHIFT[i];
        i += 1;
    }

    offset
};

/// Computes the total size of the bishop attack table
const fn bishop_table_size() -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < 64 {
        total += 1 << BISHOP_SHIFT[i];
        i += 1;
    }
    total
}

pub const BISHOP_ATTACK_SIZE: usize = bishop_table_size();

static BISHOP_MAGIC: AttackTable<64> = AttackTable(UnsafeCell::new([0; 64]));
static BISHOP_ATTACKS: AttackTable<BISHOP_ATTACK_SIZE> =
    AttackTable(UnsafeCell::new([0; BISHOP_ATTACK_SIZE]));
static INIT_BISHOP: Once = Once::new();

/// Initializes `BISHOP_MAGIC` and `BISHOP_ATTACKS` exactly once across all threads.
/// Call this at the top of `main()` (and optionally at the start of tests).
pub fn init_bishop_attacks() {
    INIT_BISHOP.call_once(|| {
        unsafe {
            // SAFETY: `Once::call_once` guarantees exclusive access to both inner arrays
            // while initializing, and blocks any concurrent callers until finished.
            let magic_numbers = &mut *BISHOP_MAGIC.0.get();
            let bishop_attack = &mut *BISHOP_ATTACKS.0.get();

            for i in 0..64 {
                let magic_number = compute_bishop_magic(i);
                magic_numbers[i] = magic_number;

                let shift = BISHOP_SHIFT[i];
                let mask = BISHOP_MASKS[i];
                let offset = BISHOP_OFFSETS[i];

                let mut board = mask;
                loop {
                    let index = (board.wrapping_mul(magic_number)) >> (64 - shift);
                    let attack = compute_bishop_attacks(i, board);
                    bishop_attack[(offset + index) as usize] = attack;

                    if board == 0 {
                        break;
                    }
                    board = board.wrapping_sub(1) & mask;
                }
            }
        }
    });
}

// Retrieve the Bishop Attack Paths for board / position
pub fn bishop_attack_paths(sq: u8, board: u64) -> u64 {
    debug_assert!(
        INIT_BISHOP.is_completed(),
        "init_bishop_attacks() must be called before lookup"
    );

    unsafe {
        // SAFETY: `sq` is in 0..64, `INIT_BISHOP` has completed initialization,
        // and no thread mutates `BISHOP_MAGIC` or `BISHOP_ATTACKS` after initialization.
        let magics = &*BISHOP_MAGIC.0.get();
        let table = &*BISHOP_ATTACKS.0.get();

        let magic_number = *magics.get_unchecked(sq as usize);
        let shift = *BISHOP_SHIFT.get_unchecked(sq as usize);
        let mask = *BISHOP_MASKS.get_unchecked(sq as usize);
        let offset = *BISHOP_OFFSETS.get_unchecked(sq as usize);

        let index = ((board & mask).wrapping_mul(magic_number)) >> (64 - shift);

        *table.get_unchecked((offset + index) as usize)
    }
}

// Mask the diagonal route
pub const fn mask(sq: u8) -> u64 {
    let mut mask: u64 = 0;
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;

    // The 4 diagonal directions
    let directions: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

    let mut d = 0;
    while d < 4 {
        let (dr, df) = directions[d];
        let (mut cur_r, mut cur_f) = (r + dr, f + df);
        
        // Bitboard Excludes the Edges of the Board
        while cur_r > 0 && cur_r < 7 && cur_f > 0 && cur_f < 7 {
            mask |= 1u64 << (cur_r * 8 + cur_f);
            cur_r += dr;
            cur_f += df;
        }
        d += 1;
    }

    mask
}

// Compute Bishop Attack Targets - Including First Obstacle
pub const fn compute_bishop_attacks(sq: usize, occupancy: u64) -> u64 {
    let mut attacks = 0u64;    
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;

    let directions: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

    let mut d = 0;
    while d < 4 {
        let (dr, df) = directions[d];
        let (mut cur_r, mut cur_f) = (r + dr, f + df);

        while cur_r >= 0 && cur_r <= 7 && cur_f >= 0 && cur_f <= 7 {
            let target_bit = 1u64 << (cur_r * 8 + cur_f);
            attacks |= target_bit;

            if (occupancy & target_bit) != 0 {
                break;
            }
            
            cur_r += dr;
            cur_f += df;
        }
        d += 1;
    }
    attacks
}

// Compute Bishop Magic -> RunTime
pub fn compute_bishop_magic(sq: usize) -> u64 {
    let shift = BISHOP_SHIFT[sq];
    let mask = BISHOP_MASKS[sq];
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
            let attack = compute_bishop_attacks(sq, board);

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

pub fn bishop_moves(
    chess_board: &mut ChessBoard,
    player_index: usize,
    opp_index: usize,
    moves: &mut ArrayVec<ForwardMove, 128>,
    only_tactical: bool,
    capture_history: &[[[i16; 13]; 64]; 13],
    see_threshold: i16,
) {
    let mut bishop_bitboard = chess_board.bishops[player_index];
    let attacker_idx = (player_index * 6) + (BoardPiece::WBISHOP as usize);

    while bishop_bitboard != 0 {
        let bishop = bishop_bitboard.trailing_zeros() as u8;
        let bishop_attack_paths = bishop_attack_paths(bishop, chess_board.occupied);

        if !only_tactical {
            let mut bishop_moves = bishop_attack_paths & !chess_board.occupied;

            while bishop_moves != 0 {
                let target = bishop_moves.trailing_zeros() as u8;
                moves.push(ForwardMove {
                    start_sq: bishop,
                    end_sq: target,
                    capture_sq: target,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                });
                bishop_moves &= bishop_moves - 1;
            }
        }

        let mut bishop_captures = bishop_attack_paths & chess_board.all_pieces[opp_index];
        while bishop_captures != 0 {
            let target = bishop_captures.trailing_zeros() as u8;

            let victim_piece = chess_board.mailbox_piece(target);
            let victim_val = piece_value(victim_piece);
            let attacker_val: i16 = 300;
            let mvv_lva = (victim_val * 10) - attacker_val;

            let cap_hist = capture_history[attacker_idx][target as usize][victim_piece as usize];

            // Evaluate the full exchange sequence on `target` starting with `bishop`
            let see_score = chess_board.see(bishop, target, attacker_val, victim_val);

            // Shift SEE threshold by capture_history to rescue proven sacrifices across the SEE < 0 cliff
            let effective_see = see_score + (cap_hist / 32);

            // Good/equal captures (or history-rescued sacrifices) get +10_000; losing captures get -10_000
            let tier_sign = ((effective_see >= see_threshold) as i16) * 2 - 1;
            let pv_score = (tier_sign * 10_000) + mvv_lva + (cap_hist / 4);

            moves.push(ForwardMove {
                start_sq: bishop,
                end_sq: target,
                capture_sq: target,
                move_type: MoveFlag::CAPTURE,
                pv_score,
            });
            bishop_captures &= bishop_captures - 1;
        }

        bishop_bitboard &= bishop_bitboard - 1;
    }
}
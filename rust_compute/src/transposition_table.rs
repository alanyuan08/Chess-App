use portable_atomic::{AtomicU64, Ordering};

use crate::move_command::*;
use crate::chess_game::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum HashFlag {
    EXACT = 0,
    LOWERBOUND = 1,
    UPPERBOUND = 2,
    EMPTY = 3,
}

// TTEntry Structure
#[derive(Clone, Copy, Debug)]
#[repr(C, align(8))]
pub struct TTEntry {
    pub key16: u16,      // 2 bytes: upper 16 bits of Zobrist hash
    pub packed_move: u16,// 2 bytes: start_sq (6) | end_sq (6) | move_type (4)
    pub score: i16,      // 2 bytes: evaluation score
    pub depth: i8,       // 1 byte:  search depth
    pub flag_age: u8,    // 1 byte:  HashFlag (2 bits) | age (6 bits)
}

#[derive(Debug)]
pub struct TTResult {
    pub score: i16,
    pub depth: i8,
    pub flag: HashFlag,
    pub forward_move: ForwardMove,
}

impl TTResult {
    /// Creates a default structure representing a total transposition cache miss.
    pub fn empty() -> Self {
        Self {
            score: 0,
            depth: 0,
            flag: HashFlag::EMPTY,
            forward_move: ForwardMove::NULL_MOVE,
        }
    }
}

// Restructured as a native 64-bit integer for lock-free AtomicU64 load/store
// (Much faster than AtomicU128 / CMPXCHG16B while doubling CPU cache capacity)
impl TTEntry {
    pub fn empty() -> Self {
        Self {
            key16: 0,
            packed_move: 0,
            score: 0,
            depth: 0,
            flag_age: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        full_hash: u64,
        start_sq: u8,
        end_sq: u8,
        move_type: MoveFlag,
        score: i16,
        depth: i8,
        flag: HashFlag,
        age: i8,
    ) -> Self {
        let key16 = (full_hash >> 48) as u16;
        let packed_move = (start_sq as u16 & 0x3F)
            | ((end_sq as u16 & 0x3F) << 6)
            | (((move_type as u16) & 0x0F) << 12);
        let flag_age = ((flag as u8) & 0x03) | (((age as u8) & 0x3F) << 2);

        Self {
            key16,
            packed_move,
            score,
            depth,
            flag_age,
        }
    }

    pub fn matches_hash(&self, full_hash: u64) -> bool {
        self.key16 == (full_hash >> 48) as u16
    }

    pub fn start_sq(&self) -> u8 {
        (self.packed_move & 0x3F) as u8
    }

    pub fn end_sq(&self) -> u8 {
        ((self.packed_move >> 6) & 0x3F) as u8
    }

    pub fn move_type(&self) -> MoveFlag {
        let raw_type = ((self.packed_move >> 12) & 0x0F) as u8;
        unsafe {
            if raw_type <= 10 {
                std::mem::transmute::<u8, MoveFlag>(raw_type)
            } else {
                MoveFlag::NULL
            }
        }
    }

    pub fn flag(&self) -> HashFlag {
        let raw_flag = self.flag_age & 0x03;
        unsafe {
            if raw_flag <= 3 {
                std::mem::transmute::<u8, HashFlag>(raw_flag)
            } else {
                HashFlag::EMPTY
            }
        }
    }

    pub fn age(&self) -> i8 {
        (self.flag_age >> 2) as i8
    }

    pub fn pack(&self) -> u64 {
        let key_bits   = self.key16 as u64;
        let move_bits  = (self.packed_move as u64) << 16;
        let score_bits = (self.score as u16 as u64) << 32;
        let depth_bits = (self.depth as u8 as u64) << 48;
        let fa_bits    = (self.flag_age as u64) << 56;

        key_bits | move_bits | score_bits | depth_bits | fa_bits
    }

    pub fn unpack(bits: u64) -> Self {
        Self {
            key16: bits as u16,
            packed_move: (bits >> 16) as u16,
            score: (bits >> 32) as i16,
            depth: (bits >> 48) as i8,
            flag_age: (bits >> 56) as u8,
        }
    }
}

// Condon-Thompson multi-tiered bucket layout.
#[cfg(target_arch = "aarch64")]
pub const SLOTS_PER_BUCKET: usize = 16;

#[cfg(not(target_arch = "aarch64"))]
pub const SLOTS_PER_BUCKET: usize = 8;

// Dynamically matches CPU architectures to guarantee optimal L1/L2 cache properties.
#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))] // Apple Silicon (M1-M4) / ARM64
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))] // Standard Intel/AMD x86_64
pub struct TtBucket {
    pub slots: [AtomicU64; SLOTS_PER_BUCKET],
}

// Condon-Thompson transposition table using packed 128-bit buckets
pub struct TranspositionTable {
    buckets: Vec<TtBucket>,
    mask: usize,
}

impl TranspositionTable {
    /// Creates a flat table matching the nearest power-of-two megabytes
    pub fn new(mb: usize) -> Self {
        let size_bytes = mb * 1024 * 1024;
        let count = size_bytes / std::mem::size_of::<TtBucket>();
        
        let mut final_count = count.next_power_of_two();
        if final_count > count && final_count > 1 {
            final_count >>= 1;
        }
        final_count = std::cmp::max(1, final_count);

        let mut buckets = Vec::with_capacity(final_count);
        for _ in 0..final_count {
            // Fill array with 0 atomic integers
            let slots = unsafe { std::mem::zeroed() };
            buckets.push(TtBucket { slots });
        }

        Self {
            buckets,
            mask: final_count - 1,
        }
    }

    pub fn prefetch(&self, key: u64) {
        let bucket_idx = (key as usize) & self.mask;
        
        let ptr = self.buckets.as_ptr().wrapping_add(bucket_idx);

        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) ptr,
                options(nostack, readonly, preserves_flags)
            );
        }

        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_prefetch(
                ptr.cast::<i8>(),
                core::arch::x86_64::_MM_HINT_T0,
            );
        }
    }

    pub fn clear(&self) {
        for bucket in &self.buckets {
            for slot in &bucket.slots {
                slot.store(0, Ordering::Relaxed);
            }
        }
    }

    // ========================================================================
    // THE DISTANCE-TO-MATE CONVERSION
    // ========================================================================
    // Our search loop evaluates checkmates relative to the tree root, returning:
    //   Winning Mate:  MATE_VALUE - total_search_ply
    //   Losing Mate:  -MATE_VALUE + total_search_ply
    //
    // Transposition Table should store distance to mate, not total Ply. Suppose at ply_10
    // 
    //   Winning: (MATE_VALUE - 14) + ply_10  => MATE_VALUE - 4  (Mate is 4 steps)
    //   Losing:  (-MATE_VALUE + 11) - ply_10 => -MATE_VALUE + 1 (Mate is 1 step)
    //
    // Probe -> Current Ply should be removed from the final score
    // Store -> Current Ply should be added to the final score to find the absolute distance
    // ========================================================================

    // The engine may return a combined ply that is beyond search horizon, this may be risky for an engine to execute
    // as Stockfish RL uses 80% Deep Search + 20% WLD. This will be kept for now, however we may need to revisit

    // Transposition Table Entries are unique for every key 
    // The 1/4 of the buckets is depth-preferred - 3/4 is always-replace 
    pub fn probe(&self, key: u64, ply: i16) -> TTResult {
        let bucket_idx = (key as usize) & self.mask;
        debug_assert!(
            bucket_idx < self.buckets.len(),
            "TT bucket index {} out of bounds (len={})",
            bucket_idx,
            self.buckets.len()
        );
        let bucket = unsafe { self.buckets.get_unchecked(bucket_idx) };
        let target_key16 = (key >> 48) as u16;

        for atomic_slot in &bucket.slots {
            let bits = atomic_slot.load(Ordering::Relaxed);
            if bits == 0 {
                continue;
            }

            let entry = TTEntry::unpack(bits);

            if entry.key16 == target_key16 {
                let flag = entry.flag();
                if flag == HashFlag::EMPTY {
                    continue;
                }

                let mut local_score = entry.score;
                let is_pos_mate = local_score >= MATE_THRESHOLD;
                let is_neg_mate = local_score <= -MATE_THRESHOLD;
                local_score = local_score - (is_pos_mate as i16 * ply) + (is_neg_mate as i16 * ply);

                let start_sq = entry.start_sq();
                let end_sq = entry.end_sq();
                let move_type = entry.move_type();

                // En Passant Offset
                const EP_OFFSET_LOOKUP: [i8; 2] = [8, -8];
                let is_ep = (move_type == MoveFlag::ENPASSANT) as i8;
                let is_white = (end_sq > start_sq) as usize;
                let adjustment = is_ep * EP_OFFSET_LOOKUP[is_white];
                let capture_sq = (end_sq as i8 + adjustment) as u8;

                return TTResult {
                    score: local_score,
                    depth: entry.depth,
                    flag,
                    forward_move: ForwardMove {
                        start_sq,
                        end_sq,
                        capture_sq,
                        move_type,
                        pv_score: 32_000,
                    },
                };
            }
        }

        TTResult::empty()
    }

    // Unified age-weighted replacement across all slots in the cache-line bucket:
    // - Exact key matches always update in-place (preserving existing move if incoming `mv` is NULL_MOVE)
    // - Empty slots (`bits == 0`) are claimed immediately
    // - Otherwise, evicts the slot with the lowest `depth - 8 * age_diff` score
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        hash: u64,
        score: i16,
        depth: i8,
        ply: i16,
        age: i8,
        mv: ForwardMove,
        flag: HashFlag,
    ) {
        let bucket_idx = (hash as usize) & self.mask;
        debug_assert!(
            bucket_idx < self.buckets.len(),
            "TT bucket index {} out of bounds (len={})",
            bucket_idx,
            self.buckets.len()
        );

        let bucket = unsafe { self.buckets.get_unchecked(bucket_idx) };
        let target_key16 = (hash >> 48) as u16;
        let current_age = (age as u8) & 0x3F; // 6-bit age (0..63)

        let is_pos_mate = score >= MATE_THRESHOLD;
        let is_neg_mate = score <= -MATE_THRESHOLD;
        let adjusted_score = score + (is_pos_mate as i16 * ply) - (is_neg_mate as i16 * ply);

        let mut target_idx = 0;
        let mut lowest_value = i32::MAX;

        for (i, atomic_slot) in bucket.slots.iter().enumerate() {
            let bits = atomic_slot.load(Ordering::Relaxed);

            // Empty slot: record as highest-priority victim (`i32::MIN`), keep scanning for duplicate key
            if bits == 0 {
                if lowest_value > i32::MIN {
                    lowest_value = i32::MIN;
                    target_idx = i;
                }
                continue;
            }

            let slot = TTEntry::unpack(bits);

            // 1. Key match: enforce unique key per bucket
            if slot.key16 == target_key16 {
                let slot_age = slot.age() as u8;
                let is_stale = slot_age != current_age;
                let meets_depth = depth >= slot.depth.saturating_sub(3);

                if flag == HashFlag::EXACT || is_stale || meets_depth {
                    // Preserve existing move if incoming write is a static cutoff (`NULL_MOVE`)
                    let (start_sq, end_sq, move_type) = if mv == ForwardMove::NULL_MOVE {
                        (slot.start_sq(), slot.end_sq(), slot.move_type())
                    } else {
                        (mv.start_sq, mv.end_sq, mv.move_type)
                    };

                    let packed_update = TTEntry::new(
                        hash,
                        start_sq,
                        end_sq,
                        move_type,
                        adjusted_score,
                        depth,
                        flag,
                        current_age as i8,
                    )
                    .pack();

                    atomic_slot.store(packed_update, Ordering::Relaxed);
                }
                return;
            }

            // 2. Age-weighted victim score: `depth - 8 * age_diff` (6-bit modular arithmetic)
            let slot_age = slot.age() as u8;
            let age_diff = (current_age.wrapping_sub(slot_age) & 0x3F) as i32;
            let slot_value = (slot.depth as i32) - (8 * age_diff);

            if slot_value < lowest_value {
                lowest_value = slot_value;
                target_idx = i;
            }
        }

        let packed_new = TTEntry::new(
            hash,
            mv.start_sq,
            mv.end_sq,
            mv.move_type,
            adjusted_score,
            depth,
            flag,
            current_age as i8,
        )
        .pack();

        bucket.slots[target_idx].store(packed_new, Ordering::Relaxed);
    }
}
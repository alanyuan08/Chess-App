use crate::nnue_network::HIDDEN_SIZE;

pub const MAX_MOVES_ALLOCATION: usize = 512;

/// Retains White / Black Accumulator values across search plies.
/// 1024 * 2 bytes = 2048 bytes per perspective (16 cache lines on aarch64, 32 on x86_64).
#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Debug, Clone, Copy)]
pub struct BoardAccumulators {
    pub white: [i16; HIDDEN_SIZE],
    pub black: [i16; HIDDEN_SIZE],
}

impl Default for BoardAccumulators {
    fn default() -> Self {
        Self {
            white: [0i16; HIDDEN_SIZE],
            black: [0i16; HIDDEN_SIZE],
        }
    }
}

#[derive(Debug, Clone)]
pub struct AccumulatorHistory {
    pub moves: Box<[BoardAccumulators; MAX_MOVES_ALLOCATION]>,
}

impl Default for AccumulatorHistory {
    fn default() -> Self {
        // Allocate directly on the heap (~2.0 MB = 512 * 4096 bytes) to avoid stack overflow
        let moves = unsafe {
            let layout = std::alloc::Layout::new::<[BoardAccumulators; MAX_MOVES_ALLOCATION]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [BoardAccumulators; MAX_MOVES_ALLOCATION];
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        };

        Self { moves }
    }
}
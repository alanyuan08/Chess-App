use std::fs::File;
use std::io::{BufReader, Read};

pub const CASTLING_BASE: usize = 22528;
pub const NUM_FEATURES: usize = 22532; // 32 king buckets * 64 squares * 11 pieces + 4 castling flags
pub const HIDDEN_SIZE: usize = 1024;   // 1024 i16 neurons per perspective (2048 combined)
pub const NUM_BUCKETS: usize = 8;      // 8 piece-count output buckets

#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Clone, Copy, Debug)]
/// Aligned NNUE weights for `(22532 -> 1024) x 2 -> 1 x 8` (`nnue_weights_v2.bin`).
/// Every row (`1024 * 2 = 2048` bytes) is an exact multiple of 64-byte and 128-byte cache lines.
pub struct NnueNetwork {
    // 22,532 features * 1024 i16 neurons = 46,145,536 bytes (~44.0 MB)
    pub l1_weights: [[i16; HIDDEN_SIZE]; NUM_FEATURES],

    // 8 output buckets * 2048 i8 weights (1024 active + 1024 passive) = 16,384 bytes
    // Each bucket row is 2048 bytes (16 * 128-byte cache lines; 32 * 64-byte cache lines)
    pub output_weights: [[i8; HIDDEN_SIZE * 2]; NUM_BUCKETS],

    // 8 output biases (32 bytes)
    pub output_biases: [i32; NUM_BUCKETS],
}

impl NnueNetwork {
    pub fn load_from_file(path: &str) -> std::io::Result<Box<Self>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        // Allocate directly on the heap (~44 MB) to avoid overflowing the call stack
        let mut network_box = unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::OutOfMemory,
                    "Failed to allocate heap space for NNUE v2",
                ));
            }
            Box::from_raw(ptr)
        };

        // --- SAFE SEQUENTIAL FIELD READING ---
        unsafe {
            let mut read_field =

                |ptr: *mut u8, elements_count: usize, element_size: usize| -> std::io::Result<()> {
                    let byte_slice =
                        std::slice::from_raw_parts_mut(ptr, elements_count * element_size);
                    reader.read_exact(byte_slice)
                };

            // 1. Accumulator Layer: [22532][1024] i16
            read_field(
                network_box.l1_weights.as_mut_ptr() as *mut u8,
                NUM_FEATURES * HIDDEN_SIZE,
                std::mem::size_of::<i16>(),
            )?;

            // 2. Output Bucket Weights: [8][2048] i8
            read_field(
                network_box.output_weights.as_mut_ptr() as *mut u8,
                NUM_BUCKETS * (HIDDEN_SIZE * 2),
                std::mem::size_of::<i8>(),
            )?;

            // 3. Output Bucket Biases: [8] i32
            read_field(
                network_box.output_biases.as_mut_ptr() as *mut u8,
                NUM_BUCKETS,
                std::mem::size_of::<i32>(),
            )?;
        }

        Ok(network_box)
    }

    /// Selects the output bucket (0..=7) based on total pieces on the board (2..=32).
    pub const fn output_bucket(occupied: u64) -> usize {
        let piece_count = occupied.count_ones() as usize;
        // Maps 2..=5 -> 0, 6..=9 -> 1, ..., 30..=32 -> 7
        (piece_count.saturating_sub(2)) / 4
    }
    
    /// Evaluates the quantized `(1024 x 2) -> 1 x 8` network from side-to-move (`active`)
    /// and opponent (`passive`) accumulators, returning centipawns.
    pub fn evaluate_forward(
        &self,
        active: &[i16; HIDDEN_SIZE],
        passive: &[i16; HIDDEN_SIZE],
        occupied: u64,
    ) -> i16 {
        let bucket = Self::output_bucket(occupied);
        debug_assert!(bucket < NUM_BUCKETS);

        // SAFETY: `bucket` is `(piece_count.saturating_sub(2)) / 4`, strictly in `0..=7`.
        let weights = unsafe { self.output_weights.get_unchecked(bucket) };
        let bias = unsafe { *self.output_biases.get_unchecked(bucket) };

        let (w_active, w_passive) = weights.split_at(HIDDEN_SIZE);

        let sum = dot_crelu_i16_i8(active, w_active)
                + dot_crelu_i16_i8(passive, w_passive)
                + bias;

        // Adjust `QA * QB` right-shift to match your quantization scale (typically `>> 10` or `>> 11` for 360.0 scale)
        (sum >> 10) as i16
    }
}

/// Computes `sum(clamp(acc[i], 0, 127) * weight[i])` using Apple Silicon NEON, x86_64 AVX2, or plain Rust.
fn dot_crelu_i16_i8(acc: &[i16; HIDDEN_SIZE], weights: &[i8]) -> i32 {
    debug_assert_eq!(weights.len(), HIDDEN_SIZE);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;

        let zero = vdupq_n_s16(0);
        let max_val = vdupq_n_s16(127);
        let mut sum0 = vdupq_n_s32(0);
        let mut sum1 = vdupq_n_s32(0);

        let acc_ptr = acc.as_ptr();
        let w_ptr = weights.as_ptr();

        // Process 16 i16 neurons per loop iteration (64 iterations for 1024)
        for i in (0..HIDDEN_SIZE).step_by(16) {
            // Load 16 i16 accumulator values and clamp to [0, 127]
            let a0 = vminq_s16(vmaxq_s16(vld1q_s16(acc_ptr.add(i)), zero), max_val);
            let a1 = vminq_s16(vmaxq_s16(vld1q_s16(acc_ptr.add(i + 8)), zero), max_val);

            // Load 16 i8 weights and widen to i16
            let w_raw = vld1q_s8(w_ptr.add(i));
            let w0 = vmovl_s8(vget_low_s8(w_raw));
            let w1 = vmovl_high_s8(w_raw);

            // Multiply-accumulate widening i16 * i16 -> i32
            sum0 = vmlal_s16(sum0, vget_low_s16(a0), vget_low_s16(w0));
            sum0 = vmlal_high_s16(sum0, a0, w0);
            sum1 = vmlal_s16(sum1, vget_low_s16(a1), vget_low_s16(w1));
            sum1 = vmlal_high_s16(sum1, a1, w1);
        }

        vaddvq_s32(vaddq_s32(sum0, sum1))
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;

        let zero = _mm256_setzero_si256();
        let max_val = _mm256_set1_epi16(127);
        let mut sum = _mm256_setzero_si256();

        let acc_ptr = acc.as_ptr() as *const __m256i;
        let w_ptr = weights.as_ptr() as *const __m128i;

        // Process 16 i16 neurons per loop iteration (64 iterations for 1024)
        for i in 0..(HIDDEN_SIZE / 16) {
            let a = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(acc_ptr.add(i)), zero), max_val);
            let w = _mm256_cvtepi8_epi16(_mm_load_si128(w_ptr.add(i)));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, w));
        }

        // Horizontal sum of 8 x i32 lanes
        let low = _mm256_castsi256_si128(sum);
        let high = _mm256_extracti128_si256(sum, 1);
        let s128 = _mm_add_epi32(low, high);
        let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1));
        _mm_cvtsi128_si32(s32)
    }

    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    {
        let mut sum: i32 = 0;
        for i in 0..HIDDEN_SIZE {
            let act = acc[i].clamp(0, 127) as i32;
            sum += act * (weights[i] as i32);
        }
        sum
    }
}

/// Runtime scratchpad holding the quantized `2048`-wide concatenated accumulator activations
/// (`[0..1024]` = active side, `[1024..2048]` = passive side).
/// Allocated once per search worker thread to prevent runtime heap allocation.
#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Clone, Debug)]
pub struct NnueInferenceBuffer {
    // 2048 bytes = 16 * 128-byte cache lines (32 * 64-byte cache lines)
    pub activated_inputs: [i8; HIDDEN_SIZE * 2],
}

impl NnueInferenceBuffer {
    #[inline]
    pub fn clear(&mut self) {
        self.activated_inputs.fill(0);
    }
}

impl Default for NnueInferenceBuffer {
    fn default() -> Self {
        Self {
            activated_inputs: [0i8; HIDDEN_SIZE * 2],
        }
    }
}
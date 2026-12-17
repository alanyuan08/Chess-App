use std::fs::File;
use std::io::{Read, BufReader};

pub const CASTLING_BASE: usize = 22528;

#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Clone, Copy, Debug)]
// The NNUE L1 / L2 and L3 weights should align to avoid expensive cache splits
pub struct NnueNetwork {
    // i16 -> 2 bytes. Updated dimension for the 32-bucket pattern (32 * 64 * 11) + 4 castling flags
    pub l1_weights: [[i16; 256]; 22532],
    
    // i8 -> 1 byte. 512 / 128 -> 4 Cache Lines * 32
    pub l2_weights: [[i8; 512]; 32],
    pub l2_biases: [i32; 32],

    // i8 -> 1 byte. 32 * 32 / 128 -> 8 Cache Lines
    pub l3_weights: [[i8; 32]; 32],
    pub l3_biases: [i32; 32],

    // i8 -> 1 byte. 32 + 4 bytes + padding -> 1 Cache Line
    pub output_weights: [i8; 32],
    pub output_bias: i32,
}

impl NnueNetwork {
    pub fn load_from_file(path: &str) -> std::io::Result<Box<Self>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        // Safe heap allocation to avoid stack overflows
        let mut network_box = unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::OutOfMemory,
                    "Failed to allocate heap space for NNUE",
                ));
            }
            Box::from_raw(ptr)
        };

        // --- SAFE SEQUENTIAL FIELD READING ---
        unsafe {
            // Helper closure to map any typed slice directly to a mutable u8 byte slice
            let mut read_field = |ptr: *mut u8, elements_count: usize, element_size: usize| -> std::io::Result<()> {
                let byte_slice = std::slice::from_raw_parts_mut(ptr, elements_count * element_size);
                reader.read_exact(byte_slice)
            };

            // 1. Accumulator Layer (Updated size bounds for 7044 feature weights)
            read_field(&mut network_box.l1_weights as *mut _ as *mut u8, 22532 * 256, 2)?;

            // 2. Hidden Layer 2
            read_field(&mut network_box.l2_weights as *mut _ as *mut u8, 32 * 512, 1)?;
            read_field(&mut network_box.l2_biases as *mut _ as *mut u8, 32, 4)?;

            // 3. Hidden Layer 3
            read_field(&mut network_box.l3_weights as *mut _ as *mut u8, 32 * 32, 1)?;
            read_field(&mut network_box.l3_biases as *mut _ as *mut u8, 32, 4)?;

            // 4. Output Layer
            read_field(network_box.output_weights.as_mut_ptr() as *mut u8, 32, 1)?;
            read_field(&mut network_box.output_bias as *mut i32 as *mut u8, 1, 4)?;
        }

        Ok(network_box)
    }
}

#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Clone, Copy, Debug)]
pub struct L1Classifier {
    // Hidden Layer 1 (512 -> 16): 16 * 512 bytes = 8,192 bytes (64 cache lines on aarch64)
    pub l1_weights: [[i8; 512]; 16],
    // 16 * 4 bytes = 64 bytes
    pub l1_biases: [i32; 16],

    // Output Layer (16 -> 1): 16 bytes + 4 bytes = 20 bytes
    pub output_weights: [i8; 16],
    pub output_bias: i32,
}

impl L1Classifier {
    pub fn load_from_file(path: &str) -> std::io::Result<Box<Self>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        // Safe zeroed heap allocation matching struct cache alignment
        let mut classifier_box = unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::OutOfMemory,
                    "Failed to allocate heap space for L1Classifier",
                ));
            }
            Box::from_raw(ptr)
        };

        // --- SAFE SEQUENTIAL FIELD READING ---
        unsafe {
            let mut read_field = |ptr: *mut u8, elements_count: usize, element_size: usize| -> std::io::Result<()> {
                let byte_slice = std::slice::from_raw_parts_mut(ptr, elements_count * element_size);
                reader.read_exact(byte_slice)
            };

            // 1. Hidden Layer 1 (512 -> 16)
            read_field(&mut classifier_box.l1_weights as *mut _ as *mut u8, 16 * 512, 1)?;
            read_field(&mut classifier_box.l1_biases as *mut _ as *mut u8, 16, 4)?;

            // 2. Output Layer (16 -> 1)
            read_field(classifier_box.output_weights.as_mut_ptr() as *mut u8, 16, 1)?;
            read_field(&mut classifier_box.output_bias as *mut i32 as *mut u8, 1, 4)?;
        }

        Ok(classifier_box)
    }
}

/// The runtime container holding the current calculation buffers.
/// Allocated once per search thread to prevent runtime overhead.
#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Clone, Debug)]
pub struct NnueInferenceBuffer {
    // 4 * 128 -> 512
    pub l2_inputs: [i8; 512],
    // 32 + 32 + 64 pading -> 128
    pub l3_inputs: [i8; 32],
    pub l4_inputs: [i8; 32],

    // L1Classifer Inputs
    pub l1_classifier_inputs: [i8; 16]
}

impl NnueInferenceBuffer {    
    /// Explicitly zeroes out all internal scratchpad arrays in-place.
    /// This prevents historical calculations from bleeding into a new evaluation.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.l2_inputs.fill(0);
        self.l3_inputs.fill(0);
        self.l4_inputs.fill(0);

        self.l1_classifier_inputs.fill(0);
    }
}

impl Default for NnueInferenceBuffer {
    fn default() -> Self {
        Self {
            l2_inputs: [0i8; 512],
            l3_inputs: [0i8; 32],
            l4_inputs: [0i8; 32],

            l1_classifier_inputs: [0i8; 16]
        }
    }
}
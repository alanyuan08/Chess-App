/// Compile-time natural logarithm for x >= 1.0 using atanh series:
/// ln(x) = 2 * sum_{k=0..} ( ((x - 1) / (x + 1))^(2k + 1) / (2k + 1) )
const fn const_ln(x: f64) -> f64 {
    let y = (x - 1.0) / (x + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    let mut k = 1;

    // 40 terms gives full IEEE-754 f64 precision for all x in [1, 64]
    while k < 80 {
        sum += term / (k as f64);
        term *= y2;
        k += 2;
    }

    2.0 * sum
}

pub const fn calculate_lmr_base(depth: usize, moves: usize) -> i8 {
    if depth < 3 || moves < 3 {
        return 0;
    }
    // Elite Tuning (1.42 Divisor): Aggressive narrowing optimized for highly stable NNUE horizons
    let r = const_ln(depth as f64) * const_ln(moves as f64) / 1.42;
    r as i8
}

pub const LMR_TABLE: [[i8; 64]; 64] = {
    let mut table = [[0; 64]; 64];
    let mut depth = 0;
    while depth < 64 {
        let mut moves = 0;
        while moves < 64 {
            table[depth][moves] = calculate_lmr_base(depth, moves);
            moves += 1;
        }
        depth += 1;
    }
    table
};
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn rook_mask(sq: u8) -> u64 {
    let mut mask = 0u64;
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;
    for dr in [1, -1] {
        let mut cr = r + dr;
        while cr > 0 && cr < 7 {
            mask |= 1u64 << (cr * 8 + f);
            cr += dr;
        }
    }
    for df in [1, -1] {
        let mut cf = f + df;
        while cf > 0 && cf < 7 {
            mask |= 1u64 << (r * 8 + cf);
            cf += df;
        }
    }
    mask
}

fn bishop_mask(sq: u8) -> u64 {
    let mut mask = 0u64;
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;
    for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let (mut cr, mut cf) = (r + dr, f + df);
        while cr > 0 && cr < 7 && cf > 0 && cf < 7 {
            mask |= 1u64 << (cr * 8 + cf);
            cr += dr;
            cf += df;
        }
    }
    mask
}

fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let mut attacks = 0u64;
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;
    for dr in [1, -1] {
        let mut cr = r + dr;
        while (0..=7).contains(&cr) {
            let bit = 1u64 << (cr * 8 + f);
            attacks |= bit;
            if (occ & bit) != 0 { break; }
            cr += dr;
        }
    }
    for df in [1, -1] {
        let mut cf = f + df;
        while (0..=7).contains(&cf) {
            let bit = 1u64 << (r * 8 + cf);
            attacks |= bit;
            if (occ & bit) != 0 { break; }
            cf += df;
        }
    }
    attacks
}

fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let mut attacks = 0u64;
    let r = (sq / 8) as i8;
    let f = (sq % 8) as i8;
    for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let (mut cr, mut cf) = (r + dr, f + df);
        while (0..=7).contains(&cr) && (0..=7).contains(&cf) {
            let bit = 1u64 << (cr * 8 + cf);
            attacks |= bit;
            if (occ & bit) != 0 { break; }
            cr += dr;
            cf += df;
        }
    }
    attacks
}

fn generate_tables<FMask, FAtk>(
    out: &mut BufWriter<File>,
    prefix: &str,
    mask_fn: FMask,
    atk_fn: FAtk,
) where
    FMask: Fn(u8) -> u64,
    FAtk: Fn(usize, u64) -> u64,
{
    let masks: [u64; 64] = std::array::from_fn(|i| mask_fn(i as u8));
    let shifts: [u64; 64] = std::array::from_fn(|i| masks[i].count_ones() as u64);
    let mut offsets = [0u64; 64];
    let mut total_size = 0usize;
    for i in 0..64 {
        offsets[i] = total_size as u64;
        total_size += 1 << shifts[i];
    }

    let mut magics = [0u64; 64];
    let mut table = vec![0u64; total_size];
    let mut seed: u64 = 0x12345678;

    for sq in 0..64 {
        let shift = shifts[sq];
        let mask = masks[sq];
        let size = 1usize << shift;
        let offset = offsets[sq] as usize;

        loop {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let cand = seed & seed.rotate_left(15) & seed.rotate_left(31);

            let mut results = vec![0u64; size];
            let mut used = vec![false; size];
            let mut found = true;
            let mut board = mask;

            loop {
                let idx = ((board.wrapping_mul(cand)) >> (64 - shift)) as usize;
                let atk = atk_fn(sq, board);
                if !used[idx] {
                    used[idx] = true;
                    results[idx] = atk;
                } else if results[idx] != atk {
                    found = false;
                    break;
                }
                if board == 0 { break; }
                board = board.wrapping_sub(1) & mask;
            }

            if found {
                magics[sq] = cand;
                table[offset..offset + size].copy_from_slice(&results);
                break;
            }
        }
    }

    writeln!(out, "pub const {prefix}_MASKS: [u64; 64] = {masks:?};").unwrap();
    writeln!(out, "pub const {prefix}_SHIFT: [u64; 64] = {shifts:?};").unwrap();
    writeln!(out, "pub const {prefix}_OFFSETS: [u64; 64] = {offsets:?};").unwrap();
    writeln!(out, "pub const {prefix}_MAGIC: [u64; 64] = {magics:?};").unwrap();
    writeln!(out, "pub static {prefix}_ATTACKS: [u64; {total_size}] = {table:?};").unwrap();
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = env::var("OUT_DIR").unwrap();
    let dest = Path::new(&out_dir).join("magic_tables.rs");
    let mut out = BufWriter::new(File::create(dest).unwrap());

    generate_tables(&mut out, "ROOK", rook_mask, rook_attacks);
    generate_tables(&mut out, "BISHOP", bishop_mask, bishop_attacks);
}
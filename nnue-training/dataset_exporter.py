import os
import sys
import glob
import random
import numpy as np
import argparse

import chess
import multiprocessing
import pandas as pd
import pyarrow.parquet as pq

from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import rust_compute

# --- INITIALIZATION ENGINE CONSTANTS ---
DATA_SIZE = 2_000_000
MAX_ACTIVE_FEATURES = 35

# 11 Active Pices * 64 Squares = 704
FEATURES_PER_BUCKET = 11 * 64 # 704

# 32 Buckets * 11 Active Pieces (excluding own King) * 64 Squares = 22528
CASTLING_BASE = 32 * 11 * 64 # 22528

INPUT_FEATURES = 32 * 11 * 64 + 4  # Dual-Perspective HalfKA Dimension (22532)

# Map FEN character to an integer type 0-11
PIECE_MAP = {
    'P': 0, 'B': 1, 'N': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'b': 7, 'n': 8, 'r': 9, 'q': 10, 'k': 11
}

NUM_WORKERS = 6

# --- DIRECTORY PATH AUTO-RESOLUTION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
BINARY_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "processed_shards")
INPUT_DIR = "data"

# The 32-bucket coordinate mapping layout array with strict horizontal mirroring.
KING_BUCKET_MAP = [
    0,  1,  2,  3,    3,  2,  1,  0,
    4,  5,  6,  7,    7,  6,  5,  4,
    8,  9,  10, 11,   11, 10, 9,  8,
    12, 13, 14, 15,   15, 14, 13, 12,
    16, 17, 18, 19,   19, 18, 17, 16,
    20, 21, 22, 23,   23, 22, 21, 20,
    24, 25, 26, 27,   27, 26, 25, 24,
    28, 29, 30, 31,   31, 30, 29, 28
]

def canonicalize_board_white_and_mirror(
    board: chess.Board, white_rel_score: float
) -> tuple[chess.Board, float]:
    """
    Canonicalizes a validated standard-chess board using native python-chess transforms:
    1. If Black to move, calls `board.mirror()` so `board.turn == chess.WHITE` and negates score.
    2. If White's king is on files 0..3 (A..D), calls `board.transform(chess.flip_horizontal)`
       to normalize onto files 4..7 (E..H) — naturally leaving `e1` (file 4) castling boards untouched.
    """
    score = white_rel_score

    # Step 1: Normalize to White-to-move (vertical flip + color swap)
    if board.turn == chess.BLACK:
        board = board.mirror()
        score = -score

    # Step 2: Normalize left-wing positions (files 0..3) onto files 4..7
    # Queen Side is permanently Left Side / King Side is peramently Right Side. Caslting Rights isn't flipped
    w_king_sq = board.king(chess.WHITE)
    if (
        w_king_sq is not None
        and chess.square_file(w_king_sq) < 4
        and not board.castling_rights
    ):
        board = board.transform(chess.flip_horizontal)

    return board, score

def parse_fen_to_features(fen_string):
    """
    Parses a standard FEN string into sparse categorical feature indices for a
    10-bucket, horizontally mirrored HalfKA NNUE layout using Side-to-Move (Us)
    and Opponent (Them) perspectives.

    Appends 4 castling right nodes to the end of the feature transformer array:
      +0: Side-to-Move Kingside (mirrored to Queenside if own king file >= 4)
      +1: Side-to-Move Queenside (mirrored to Kingside if own king file >= 4)
      +2: Opponent Kingside (mirrored to Queenside if own king file >= 4)
      +3: Opponent Queenside (mirrored to Kingside if own king file >= 4)

    Returns:
        tuple: (stm_indices, opp_indices)
               Each list contains integer indices ranging from 0 to 7043.
    """
    parts = fen_string.split()
    board_part = parts[0]
    turn_part = parts[1]
    castling_part = parts[2] if len(parts) > 2 else "-"
    stm_is_black = (turn_part == 'b')

    # Process FEN ranks from Rank 1 (bottom) to Rank 8 (top): Square 0 = A1, Square 63 = H8
    rows = board_part.split('/')
    rows.reverse()

    clean_board = ""
    for row in rows:
        for char in row:
            if char.isdigit():
                clean_board += '.' * int(char)
            else:
                clean_board += char

    pieces = []
    stm_king_sq = 0
    opp_king_sq = 0

    stm_king_char = 'k' if stm_is_black else 'K'
    opp_king_char = 'K' if stm_is_black else 'k'

    # Scan the board to collect pieces and isolate both King positions
    for sq in range(64):
        char = clean_board[sq]
        if char == '.':
            continue
        piece_type_id = PIECE_MAP[char]
        pieces.append((piece_type_id, char, sq))
        if char == stm_king_char:
            stm_king_sq = sq
        elif char == opp_king_char:
            opp_king_sq = sq

    def build_perspective_indices(perspective_is_black, own_king_sq, own_k, own_q, enemy_k, enemy_q):
        # Orient king square relative to this perspective's own home rank (Rank 1..8)
        oriented_king_sq = (own_king_sq ^ 56) if perspective_is_black else own_king_sq
        mirror_horiz = (oriented_king_sq % 8) >= 4  # True if King is on files E, F, G, or H

        lookup_king_sq = (oriented_king_sq ^ 7) if mirror_horiz else oriented_king_sq
        king_bucket = KING_BUCKET_MAP[lookup_king_sq]

        indices = []
        for p_type, _, p_sq in pieces:
            # Map piece type so 0..5 = own pieces (own King == 5), 6..11 = enemy pieces
            rel_type = ((p_type + 6) % 12) if perspective_is_black else p_type

            if rel_type == 5:  # Skip own King (encoded via king_bucket)
                continue

            compressed_type = rel_type if rel_type < 5 else rel_type - 1
            oriented_sq = (p_sq ^ 56) if perspective_is_black else p_sq
            final_sq = (oriented_sq ^ 7) if mirror_horiz else oriented_sq

            idx = (king_bucket * FEATURES_PER_BUCKET) + (compressed_type * 64) + final_sq
            indices.append(idx)

        # Mirror BOTH own and enemy Kingside/Queenside castling rights when this view mirrors horizontally
        if mirror_horiz:
            final_own_k, final_own_q = own_q, own_k
            final_enemy_k, final_enemy_q = enemy_q, enemy_k
        else:
            final_own_k, final_own_q = own_k, own_q
            final_enemy_k, final_enemy_q = enemy_k, enemy_q

        if final_own_k:   indices.append(CASTLING_BASE + 0)
        if final_own_q:   indices.append(CASTLING_BASE + 1)
        if final_enemy_k: indices.append(CASTLING_BASE + 2)
        if final_enemy_q: indices.append(CASTLING_BASE + 3)

        return indices

    has_w_k = 'K' in castling_part
    has_w_q = 'Q' in castling_part
    has_b_k = 'k' in castling_part
    has_b_q = 'q' in castling_part

    if stm_is_black:
        stm_indices = build_perspective_indices(True, stm_king_sq, has_b_k, has_b_q, has_w_k, has_w_q)
        opp_indices = build_perspective_indices(False, opp_king_sq, has_w_k, has_w_q, has_b_k, has_b_q)
    else:
        stm_indices = build_perspective_indices(False, stm_king_sq, has_w_k, has_w_q, has_b_k, has_b_q)
        opp_indices = build_perspective_indices(True, opp_king_sq, has_b_k, has_b_q, has_w_k, has_w_q)

    return stm_indices, opp_indices

def is_invalid_training_row(depth_val: int, knodes: int) -> bool:
    """
    Elite Quality Gate for Middlegame Positions (> 8 Pieces).
    Completely eliminates the lenient Depth 21 core pool. Enforces a strict
    minimum baseline of Depth 26+ and massive node verification to guarantee 
    universal positional stability.
    """
    try:
        # 1. Immediate rejection of absolute low-resource or corrupted rows
        if knodes <= 0:
            return True

        # 2. THE CLASSICAL WALL: 
        # Over 1 Billion nodes (1,000,000 KNodes) is too specific/inaccurate for general training
        if knodes > 1_000_000:
            return True

        # 3. THE ANALYTICAL WALL: 
        # Ban anything below Depth 26 entirely for shallow depth
        if depth_val < 26:
            return True
            
        # Guardrail for Moderate High-Depth (Depths 26 to 32)
        # 400 KNodes = 400,000 nodes searched. Keeps your elite depth 30 transpositions.
        if 26 <= depth_val <= 32:
            return knodes < 400
            
        # Guardrail for Master-Class Analysis (Depth 33+)
        # 1200 KNodes = 1.2 Million nodes searched. Safely saves the 42M node / Depth 42 gem!
        else:
            return knodes < 1200
        
    except (ValueError, TypeError):
        # Defensively mark corrupt structural strings as invalid
        return True

def pad_indices(a_idx, p_idx):
    a_pad = np.full(MAX_ACTIVE_FEATURES, INPUT_FEATURES, dtype=np.int16)
    p_pad = np.full(MAX_ACTIVE_FEATURES, INPUT_FEATURES, dtype=np.int16)
    a_pad[:min(len(a_idx), MAX_ACTIVE_FEATURES)] = a_idx[:min(len(a_idx), MAX_ACTIVE_FEATURES)]
    p_pad[:min(len(p_idx), MAX_ACTIVE_FEATURES)] = p_idx[:min(len(p_idx), MAX_ACTIVE_FEATURES)]
    return a_pad.tolist(), p_pad.tolist()

def save_parquet_shard(batch_records, output_dir, base_name, shard_idx):
    """Helper function to build a structured dataframe and write to Parquet format."""
    output_path = os.path.join(output_dir, f"{base_name}_shard_{shard_idx}.parquet")
    df = pd.DataFrame(batch_records)
    df.to_parquet(output_path, compression="snappy", index=False)
    print(f"[Worker] Saved {len(df)} clean positions -> {output_path}")

# =====================================================================
# WORKER EXECUTION TASK
# =====================================================================
def run_parquet_cleaning_pass(
    file_path: str,
    output_dir: str,
    samples_per_file: int,
    cut: bool = False
) -> int:
    """
    Processes a single raw Parquet file in 65,536-row batches using vectorized
    Pandas pre-filters, canonical White-to-move + horizontal-mirror normalization,
    and multi-threaded Rust 50-cp NNUE/material qsearch validation.
    """
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    parquet_file = pq.ParquetFile(file_path)

    batch_records = []
    local_shard_counter = 0
    file_processed_count = 0

    NNUE_MODEL_PATH = os.path.abspath(
        os.path.join(SCRIPT_DIR, "..", "nnue-training", "nnue_weights.bin")
    )
    L1_CLASSIFER_PATH = os.path.abspath(
        os.path.join(SCRIPT_DIR, "..", "nnue-training", "nnue_q_search_weights.bin")
    )

    for pyarrow_batch in parquet_file.iter_batches(
        batch_size=65536, columns=["fen", "cp", "depth", "mate", "knodes"]
    ):
        chunk_df = pyarrow_batch.to_pandas()

        # 1. Vectorized structural FEN & workload pre-filtering
        chunk_df = chunk_df[chunk_df["fen"].notna()].copy()
        chunk_df["fen"] = chunk_df["fen"].astype(str).str.strip()

        valid_fen_mask = (
            ~chunk_df["fen"].str.contains("\x00", regex=False)
            & (chunk_df["fen"].str.count("/") == 7)
            & (chunk_df["fen"].str.split().str.len() >= 4)
        )
        chunk_df = chunk_df[valid_fen_mask]
        if chunk_df.empty:
            continue

        if not cut and "depth" in chunk_df.columns and "knodes" in chunk_df.columns:
            depth_arr = chunk_df["depth"].fillna(0).astype(int).to_numpy()
            knodes_arr = chunk_df["knodes"].fillna(0).astype(int).to_numpy()

            valid_work_mask = np.array(
                [not is_invalid_training_row(d, k) for d, k in zip(depth_arr, knodes_arr)],
                dtype=bool,
            )
            chunk_df = chunk_df[valid_work_mask]
            depth_arr = depth_arr[valid_work_mask]
            knodes_arr = knodes_arr[valid_work_mask]
            if chunk_df.empty:
                continue
        else:
            n = len(chunk_df)
            depth_arr = np.full(n, 26, dtype=int)
            knodes_arr = np.full(n, 1000, dtype=int)

        # 2. Vectorized Mate & Positional Centipawn Scoring
        has_mate = chunk_df["mate"].notna() & (chunk_df["mate"] != 0)
        has_cp = ~has_mate & chunk_df["cp"].notna()
        valid_score_mask = (has_mate | has_cp).to_numpy()

        chunk_df = chunk_df[valid_score_mask]
        depth_arr = depth_arr[valid_score_mask]
        if chunk_df.empty:
            continue

        mate_vals = chunk_df["mate"].to_numpy(dtype=np.float64)
        cp_vals = chunk_df["cp"].to_numpy(dtype=np.float64)

        is_mate_row = ~np.isnan(mate_vals)
        mate_sign = np.sign(mate_vals)
        mate_scores = mate_sign * (30000.0 - ((np.abs(mate_vals) - 1.0) * 20.0))
        cp_scores = np.round(cp_vals)

        active_pawn_scores = np.where(is_mate_row, mate_scores, cp_scores)

        # 3. Canonical Normalization (White-to-move + File 4+ Horizontal Mirror) & Terminal Gate
        raw_fens = []
        candidate_fens = []
        candidate_scores = []
        candidate_depths = []

        for raw_fen, score, depth_val in zip(
            chunk_df["fen"].tolist(), active_pawn_scores.tolist(), depth_arr.tolist()
        ):
            board = chess.Board(raw_fen)

            # 1. Standard-chess piece count limits (blocks 35-piece stress-test mazes)
            if (
                board.occupied.bit_count() > 32
                or board.occupied_co[chess.WHITE].bit_count() > 16
                or board.occupied_co[chess.BLACK].bit_count() > 16
                or board.pawns.bit_count() > 16
            ):
                continue

            # 2. Full python-chess legality validation (kings, backrank pawns, castling, ep, opposite check)
            if not board.is_valid():
                continue

            if (
                board.is_check()
                or board.is_stalemate()
                or board.is_insufficient_material()
                or board.has_legal_en_passant()
            ):
                continue

            # 3. Canonicalize valid board to White-to-move + right-wing (files 4..7)
            # This is used for HalfKA horizontally Mirrored Deduplication
            canon_board, canon_score = canonicalize_board_white_and_mirror(board, score)
            canon_fen = canon_board.fen()

            raw_fens.append(raw_fen)
            candidate_fens.append(canon_fen)
            candidate_scores.append(canon_score)
            candidate_depths.append(int(depth_val))

        if not candidate_fens:
            continue

        # 4. Batched Rust 55-cp Q-Search Gate / Classifier Target Generator
        # Pass `raw_fens` (un-mirrored) so en passant and castling rights remain intact
        unsafe_flags = rust_compute.compute_volatility_batch_qsearch(
            raw_fens, NNUE_MODEL_PATH, L1_CLASSIFER_PATH, cut
        )

        # 5. Perspective Feature Generation & Shard Batching
        # Note: `board.turn` is always `chess.WHITE` after canonicalization, so `canon_score`
        # is already oriented from the side-to-move's perspective.
        for fen_str, active_player_target, depth_val, volatility_target in zip(
            candidate_fens,
            candidate_scores,
            candidate_depths,
            unsafe_flags,
        ):
            if cut:
                # Skip ambiguous 41..69 cp gray-zone positions (-1.0)
                if volatility_target < 0.0:
                    continue

                # Subsample clearly quiet positions (<= 40 cp -> 0.05) at 25% to balance classes,
                # while keeping 100% of noisy positions (>= 70 cp -> 0.95)
                if volatility_target <= 0.051 and random.random() >= 0.25:
                    continue

                active_player_target = volatility_target
            else:
                # Hard filter for static NNUE training: reject >= 55 cp volatile positions
                if volatility_target >= 0.50:
                    continue

            active_indices, passive_indices = parse_fen_to_features(fen_str)
            active_orig, passive_orig = pad_indices(active_indices, passive_indices)

            if len(batch_records) + 1 > samples_per_file:
                save_parquet_shard(
                    batch_records, output_dir, base_name, local_shard_counter
                )
                file_processed_count += len(batch_records)
                batch_records = []
                local_shard_counter += 1

            clean_orig_fen = " ".join(fen_str.split()[:3])
            batch_records.append(
                {
                    "active_indices": active_orig,
                    "passive_indices": passive_orig,
                    "target": active_player_target,
                    "depth": depth_val,
                    "fen": clean_orig_fen,
                }
            )

    # Flush remaining records
    if len(batch_records) > 0:
        save_parquet_shard(batch_records, output_dir, base_name, local_shard_counter)
        file_processed_count += len(batch_records)

    # Delete the source file
    try:
        os.remove(file_path)
        print(f"[Deleted] Removed source file: {file_path}")
    except OSError as e:
        print(f"[Error] Could not delete {file_path}: {e}")

    print(
        f"[Finished] Shard {base_name} complete. Total cleaned: {file_processed_count}"
    )
    return file_processed_count

# =====================================================================
# GLOBAL ENVELOPE EXECUTION MAIN FUNCTION
# =====================================================================
def main(cut=False):
    os.makedirs(BINARY_OUTPUT_DIR, exist_ok=True)

    raw_parquet_pattern = os.path.join(SCRIPT_DIR, INPUT_DIR, "*.parquet")
    raw_files = sorted(glob.glob(raw_parquet_pattern))

    if not raw_files:
        print("[CRITICAL ERROR] No source Parquet files detected matching *.parquet")
        print("Please run your shell download script to seed the data_dedup/ directory first!")
        sys.exit(1)

    print(f"Detected {len(raw_files)} raw shards ready for feature cleaning.")
    print(f"Spawning {NUM_WORKERS} worker processes (cut={cut})")

    total_global_processed = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {
            executor.submit(
                run_parquet_cleaning_pass, file_path, BINARY_OUTPUT_DIR, DATA_SIZE, cut
            ): file_path
            for file_path in raw_files
        }

        for future in as_completed(futures):
            file_path = futures[future]
            try:
                count = future.result()
                total_global_processed += count
            except Exception as exc:
                print(
                    f"[CRITICAL WORKER EXCEPTION] {file_path} generated an exception: {exc}"
                )

    print(f"\n[ALL COMPLETE] Total cleaned positions generated: {total_global_processed:,}")

                
    print("\n=====================================================================")
    print("   ALL RAW PARQUET SHARDS FULLY GUARDRAILED, CLEANED, AND EXPORTED   ")
    print(f"   Grand Total Clean Positions Serialized Across Workers: {total_global_processed}")
    print("=====================================================================")

if __name__ == "__main__":
    if sys.platform == "darwin":
        multiprocessing.set_start_method("spawn", force=True)
        
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cut",
        action="store_true",
        help="Enable cut mode (defaults to False)",
    )
    args = parser.parse_args()

    main(cut=args.cut)
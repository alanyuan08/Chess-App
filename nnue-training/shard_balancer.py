import os
import sys
import glob
import gc
import time
import shutil
import polars as pl

# =========================================================================
# GLOBAL CONFIGURATION
# =========================================================================
DEDUP_DATA_DIR = "./data_dedup"
FINAL_OUTPUT_DIR = "./balanced_shards"
TRAIN_DIR = os.path.join(FINAL_OUTPUT_DIR, "training")
VAL_DIR = os.path.join(FINAL_OUTPUT_DIR, "validation")

FILE_BATCH_SIZE = 10            # Process 10 input files per wave
READ_SLICE_ROWS = 500_000       # Max rows read into RAM per slice (caps memory)
BATCH_SIZE = 8192
RUN_WORKERS = 6
IDEAL_ROWS_PER_SHARD = BATCH_SIZE * 20
CANONICAL_COLUMNS = ["active_indices", "passive_indices", "target", "depth", "fen"]


def compute_wave_geometry(estimated_rows):
    """Calculates shard count (multiple of RUN_WORKERS) and rows/shard (multiple of BATCH_SIZE)."""
    shards = estimated_rows // IDEAL_ROWS_PER_SHARD
    target_count = ((shards + RUN_WORKERS - 1) // RUN_WORKERS) * RUN_WORKERS
    if target_count == 0:
        target_count = RUN_WORKERS

    rows_per_shard = (estimated_rows // target_count)
    rows_per_shard = max(BATCH_SIZE, (rows_per_shard // BATCH_SIZE) * BATCH_SIZE)
    return target_count, rows_per_shard


def flush_shard(df, out_dir, prefix, shard_idx, seed):
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=seed + shard_idx)
    out_path = os.path.join(out_dir, f"{prefix}_balanced_s{shard_idx}.parquet")
    shuffled.write_parquet(out_path, compression="snappy")


def run_zero_temp_wave_mixer():
    for d in (TRAIN_DIR, VAL_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=False)

    all_fragments = sorted(glob.glob(os.path.join(DEDUP_DATA_DIR, "*.parquet")))
    if not all_fragments:
        print(f"[ERROR] No raw fragment data found in {DEDUP_DATA_DIR}.")
        sys.exit(1)

    total_files = len(all_fragments)
    num_waves = (total_files + FILE_BATCH_SIZE - 1) // FILE_BATCH_SIZE
    print(f"=== Zero-Temp Streamer: {total_files} Files in {num_waves} Waves of {FILE_BATCH_SIZE} ===")

    train_shard_idx = 0
    val_shard_idx = 0
    base_seed = int(time.time()) % 2**32

    for wave_idx in range(num_waves):
        wave_files = all_fragments[wave_idx * FILE_BATCH_SIZE : (wave_idx + 1) * FILE_BATCH_SIZE]
        print(f"\n--- Wave {wave_idx + 1}/{num_waves} ({len(wave_files)} files) ---")

        # 1. Fast metadata-only row count for this 10-file wave
        wave_total_rows = sum(
            pl.scan_parquet(f).select(pl.len()).collect().item() for f in wave_files
        )
        est_train_rows = int(wave_total_rows * 0.95)
        est_val_rows = max(BATCH_SIZE * RUN_WORKERS, wave_total_rows - est_train_rows)

        train_target_shards, train_rows_per_shard = compute_wave_geometry(est_train_rows)
        val_target_shards, val_rows_per_shard = compute_wave_geometry(est_val_rows)

        train_wave_emitted = 0
        val_wave_emitted = 0

        schema = pl.scan_parquet(wave_files[0]).select(CANONICAL_COLUMNS).collect_schema()
        train_buf = pl.DataFrame([], schema=schema)
        val_buf = pl.DataFrame([], schema=schema)

        # 2. Stream each file in the 10-file batch and delete immediately after reading
        for f_i, frag in enumerate(wave_files):
            lf = pl.scan_parquet(frag).select(CANONICAL_COLUMNS)
            file_rows = lf.select(pl.len()).collect().item()
            print(f"   Reading & deleting [{f_i + 1}/{len(wave_files)}]: {os.path.basename(frag)} ({file_rows:,} rows)")

            for offset in range(0, file_rows, READ_SLICE_ROWS):
                df_slice = (
                    lf.slice(offset, READ_SLICE_ROWS)
                    .with_columns(pl.col("fen").hash().alias("split_hash"))
                    .collect()
                )

                t_part = df_slice.filter(pl.col("split_hash") % 100 < 95).drop("split_hash")
                v_part = df_slice.filter(pl.col("split_hash") % 100 >= 95).drop("split_hash")

                if t_part.height > 0:
                    t_part = t_part.sample(fraction=1.0, shuffle=True, seed=base_seed + offset)
                    train_buf = pl.concat([train_buf, t_part]) if train_buf.height > 0 else t_part

                if v_part.height > 0:
                    v_part = v_part.sample(fraction=1.0, shuffle=True, seed=base_seed + offset + 1)
                    val_buf = pl.concat([val_buf, v_part]) if val_buf.height > 0 else v_part

                del df_slice, t_part, v_part

                # Flush full training shards (keep last shard open to absorb wave tail)
                while train_buf.height >= train_rows_per_shard and train_wave_emitted < train_target_shards - 1:
                    flush_shard(train_buf.slice(0, train_rows_per_shard), TRAIN_DIR, "train", train_shard_idx, base_seed)
                    train_buf = train_buf.slice(train_rows_per_shard)
                    train_shard_idx += 1
                    train_wave_emitted += 1

                # Flush full validation shards (keep last shard open to absorb wave tail)
                while val_buf.height >= val_rows_per_shard and val_wave_emitted < val_target_shards - 1:
                    flush_shard(val_buf.slice(0, val_rows_per_shard), VAL_DIR, "val", val_shard_idx, base_seed + 5000)
                    val_buf = val_buf.slice(val_rows_per_shard)
                    val_shard_idx += 1
                    val_wave_emitted += 1

                gc.collect()

            # File has been completely read into RAM buffers -> delete from disk immediately
            os.remove(frag)

        # 3. Flush remaining wave buffers into the wave's final shard(s)
        if train_buf.height > 0:
            flush_shard(train_buf, TRAIN_DIR, "train", train_shard_idx, base_seed)
            train_shard_idx += 1
            train_wave_emitted += 1
            train_buf = pl.DataFrame([], schema=schema)

        if val_buf.height > 0:
            flush_shard(val_buf, VAL_DIR, "val", val_shard_idx, base_seed + 5000)
            val_shard_idx += 1
            val_wave_emitted += 1
            val_buf = pl.DataFrame([], schema=schema)

        gc.collect()
        print(f"   [Wave {wave_idx + 1} Done] Emitted {train_wave_emitted} train shards & {val_wave_emitted} val shards.")

    print(f"\n=== Completed: {train_shard_idx} Total Train Shards | {val_shard_idx} Total Val Shards ===")


if __name__ == "__main__":
    run_zero_temp_wave_mixer()

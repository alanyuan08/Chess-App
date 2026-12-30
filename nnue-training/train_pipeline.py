import os
import glob
import gc
import random
import polars as pl

import numpy as np
import tensorflow as tf

# Standardized Keras 3 public modules
import keras
from keras import Model
from keras import layers

# Import your newly written modular classes
from permanent_dataset_manager import InfiniteConveyorDatasetManager

# --- Global Configurations ---
# 32 Buckets * 11 Active Pieces (excluding own King) * 64 Squares + 4 Castling Squares = 22532
INPUT_FEATURES = 32 * 11 * 64 + 4  # Dual-Perspective HalfKA Dimension (22532)
MAX_ACTIVE_FEATURES = 35               # Uniform layout array padding bound
SCALE_MAX = 1.0                # Bounded Clipped ReLU limit 

# --- Step-Based Architecture Configuration ---
# Auto-calculate exact step parameters from compiled files
BATCH_SIZE = 8192
TOTAL_EPOCHS = 30  

HIDDEN_SIZE = 1024
NUM_BUCKETS = 8
EVAL_SCALE = 360.0

# Quantization scales:
# - QA = 127.0: accumulator values clamp cleanly to [0, 127] (so SCReLU 127^2 = 16,129 fits in i16)
# - QB = 64.0:  output bucket weights quantize cleanly to i8 [-128, 127]
QA = 127.0
QB = 64.0

# Mixed Data Sets
CLEAN_DATASET_DIR = "./balanced_shards" 
BIN_SAVE_PATH = "nnue_weights.bin"

def compute_dynamic_epoch_geometry(train_dir="./balanced_shards/training", 
                                   val_dir="./balanced_shards/validation", 
                                   batch_size=BATCH_SIZE):
    """
    Scans the compiled parquet sharding directories to instantly compute
    flawless, exact step parameters based on physical file constraints.
    Rounds down step counts to guarantee clean epoch-boundary recycles.
    """
    print("-> Dynamically calculating training universe step geometry...")
    
    # 1. Gather file listings
    train_files = glob.glob(os.path.join(train_dir, "*.parquet"))
    val_files = glob.glob(os.path.join(val_dir, "*.parquet"))
    
    if not train_files:
        raise FileNotFoundError(f"No production shards found in {train_dir}!")
        
    # 2. Extract total row footings instantly via metadata scans (zero RAM overhead)
    total_train_rows = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in train_files)
    total_val_rows = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in val_files) if val_files else 0
    
    # 3. Apply strict block geometry calculations (Floor division rounds down explicitly)
    steps_per_epoch = total_train_rows // batch_size
    validation_per_epoch = total_val_rows // batch_size
    
    # Calculate leftovers to verify drop alignment
    train_leftovers = total_train_rows % batch_size
    val_leftovers = total_val_rows % batch_size
    
    print(f"   [TRAIN UNIVERSE] Physical Rows: {total_train_rows:,} -> Steps/Epoch: {steps_per_epoch} (Dropped trailing remainder: {train_leftovers:,} rows)")
    print(f"   [VAL UNIVERSE]   Physical Rows: {total_val_rows:,} -> Steps/Epoch: {validation_per_epoch} (Dropped trailing remainder: {val_leftovers:,} rows)")
    
    return steps_per_epoch, validation_per_epoch
        
def get_local_shard_directories():
    """
    Defines the storage locations for your exported clean Parquet files.
    Modify these strings to point directly to your dataset output directories.
    """
    train_dir = "./balanced_shards/training/"
    val_dir = "./balanced_shards/validation/"
    return train_dir, val_dir

# Fallback structures for metric and loop calculations
class AggressiveMemoryCleanup(keras.callbacks.Callback):
    """Safely frees dead CPU worker references to prevent RAM accumulation."""
    def on_epoch_end(self, epoch, logs=None):
        gc.collect() 

class SmoothPositionDecayCallback(keras.callbacks.Callback):
    """
    Holds 100% natural data through Epoch 4 (`warmup_epochs=4`), begins ramping
    `decay_strength` on Epoch 5, and aggressively prunes decisive/extreme blowouts
    while preserving a 1.5% tail floor for endgame fortresses and zugzwang.
    """
    def __init__(
        self,
        decay_strength_var,
        scale_cp=260.0,
        power=4.0,
        tail_floor=0.015,
        warmup_epochs=4,   # Epochs 1..4 at strength 0.0; ramp starts on Epoch 5 (index 4)
        decay_epochs=12,
        verbose=1,
    ):
        super().__init__()
        self.decay_strength_var = decay_strength_var
        self.scale_cp = scale_cp
        self.power = power
        self.tail_floor = tail_floor
        self.warmup_epochs = warmup_epochs
        self.decay_epochs = decay_epochs
        self.verbose = verbose

    def _keep_rate(self, cp, strength):
        base_curve = self.tail_floor + (1.0 - self.tail_floor) / (
            1.0 + (cp / self.scale_cp) ** self.power
        )
        return 1.0 - strength * (1.0 - base_curve)

    def on_epoch_begin(self, epoch, logs=None):
        # Epoch 1..4 (epoch 0..3): strength = 0.0
        # Epoch 5 (epoch 4): ramp begins
        if epoch < self.warmup_epochs:
            strength = 0.0
        else:
            strength = min((epoch - self.warmup_epochs + 1) / max(self.decay_epochs, 1), 1.0)

        self.decay_strength_var.assign(strength)

        if self.verbose > 0:
            slight_p = self._keep_rate(225.0, strength)   # Midpoint of 150-300 cp
            mid_p = self._keep_rate(400.0, strength)      # Midpoint of 300-500 cp
            ext_p = self._keep_rate(750.0, strength)      # Representative >500 cp

            print(
                f"\n[Curriculum] Epoch {epoch + 1} (Strength={strength:.2f}): "
                f"Slight(~225cp)={slight_p:.2f} | "
                f"Mid(~400cp)={mid_p:.2f} | "
                f"Extreme(~750cp)={ext_p:.2f}"
            )

class StockfishNNUE(Model):
    def __init__(
        self,
        input_features,
        hidden_size=1024,
        num_buckets=8,
        scale_max=1.0,
        alpha_leak=0.01,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_buckets = num_buckets
        self.scale_max = scale_max
        self.alpha_leak = float(alpha_leak)
        self.max_active_features = MAX_ACTIVE_FEATURES

        # Dynamic non-trainable variable so changing alpha_leak mid-training
        # updates the compiled TF graph immediately without retracing
        self.alpha_leak_var = keras.Variable(
            self.alpha_leak, trainable=False, dtype="float32", name="alpha_leak_var"
        )

        # --- 1. Accumulator Embedding Layer (1024 neurons per perspective) ---
        # Scale init std by 1/sqrt(32) (~0.025) so summing ~32 active features stays near unit variance
        nnue_accumulator_init = keras.initializers.RandomNormal(mean=0.0, stddev=0.025, seed=42)

        self.embedding_layer = layers.Embedding(
            input_dim=self.input_features + 1,
            output_dim=self.hidden_size,
            mask_zero=True,
            embeddings_initializer=nnue_accumulator_init,
            name="accumulator_layer",
        )

        self.concat = layers.Concatenate(name="perspective_multiplex")

        # --- 2. 8 Output Weight Heads (selected by piece-count bucket 0..7) ---
        # Input width = 2048 (1024 active + 1024 passive), output = 8 bucket scores
        output_init = keras.initializers.HeNormal(seed=42)
        self.output_buckets = layers.Dense(
            self.num_buckets,
            activation=None,
            use_bias=True,
            kernel_initializer=output_init,
            name="output_buckets",
        )

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_features": self.input_features,
            "hidden_size": self.hidden_size,
            "num_buckets": self.num_buckets,
            "scale_max": self.scale_max,
            "alpha_leak": float(keras.ops.convert_to_numpy(self.alpha_leak_var)),
        })
        return config

    def set_alpha_leak(self, new_alpha: float):
        """Updates the live leak slope in-place without recompiling the graph."""
        self.alpha_leak = float(new_alpha)
        self.alpha_leak_var.assign(self.alpha_leak)

    def safe_leaky_clipped_relu(self, x):
        # When alpha_leak_var == 0.0, reduces identically to hard clamp(x, 0.0, scale_max)
        alpha = self.alpha_leak_var
        floor_handled = keras.ops.maximum(x, 0.0) + alpha * keras.ops.minimum(x, 0.0)
        capped = keras.ops.minimum(floor_handled, self.scale_max)
        overshoot = keras.ops.maximum(floor_handled - self.scale_max, 0.0)
        return capped + (alpha * overshoot)

    def compute_output_bucket(self, active_input, inputs):
        """
        Resolves the output bucket (0..7) from piece count.
        Uses `inputs["output_bucket"]` if provided by your data loader, otherwise
        derives it directly from active feature count (assuming 1 feature per piece + castling).
        """
        if "output_bucket" in inputs:
            bucket = keras.ops.cast(inputs["output_bucket"], "int32")
            return keras.ops.clip(bucket, 0, self.num_buckets - 1)

        # Fallback: approximate piece count from non-zero active features (minus ~1-4 castling tokens)
        # Standard Stockfish 8-bucket formula: (piece_count - 2) // 4
        non_zero_count = keras.ops.sum(keras.ops.cast(active_input != 0, "int32"), axis=-1)
        approx_pieces = keras.ops.clip(non_zero_count, 2, 32)
        return (approx_pieces - 2) // 4

    def call(self, inputs):
        active_input = inputs["active_features"]
        passive_input = inputs["passive_features"]

        # Create binary masks (1.0 for valid features, 0.0 for padding index 0)
        a_mask = keras.ops.expand_dims(keras.ops.cast(active_input != 0, "float32"), -1)
        p_mask = keras.ops.expand_dims(keras.ops.cast(passive_input != 0, "float32"), -1)

        # Sum active features into 1024-wide White/Black accumulators
        a_acc_raw = keras.ops.sum(self.embedding_layer(active_input) * a_mask, axis=1)
        p_acc_raw = keras.ops.sum(self.embedding_layer(passive_input) * p_mask, axis=1)

        # Activate & concatenate into [batch, 2048]
        a_act = self.safe_leaky_clipped_relu(a_acc_raw)
        p_act = self.safe_leaky_clipped_relu(p_acc_raw)
        merged = self.concat([a_act, p_act])

        # Compute all 8 bucket outputs [batch, 8] and select the active piece-count bucket
        all_bucket_evals = self.output_buckets(merged)
        bucket_idx = self.compute_output_bucket(active_input, inputs)
        bucket_mask = keras.ops.one_hot(bucket_idx, num_classes=self.num_buckets, dtype="float32")

        raw_eval = keras.ops.sum(all_bucket_evals * bucket_mask, axis=-1, keepdims=True)
        return raw_eval * 360.0

    def train_step(self, data):
        x, y = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred)

        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        for metric in self.metrics:
            if metric.name != "loss":
                metric.update_state(y, y_pred)

        results = {m.name: m.result() for m in self.metrics if m.name != "loss"}
        results["loss"] = loss
        return results

    def test_step(self, data):
        x, y = data
        y_pred = self(x, training=False)
        loss = self.compute_loss(x=x, y=y, y_pred=y_pred)

        for metric in self.metrics:
            if metric.name != "loss":
                metric.update_state(y, y_pred)

        results = {m.name: m.result() for m in self.metrics if m.name != "loss"}
        results["loss"] = loss
        return results

class LeakAnnealingCallback(keras.callbacks.Callback):
    def __init__(
        self,
        checkpoint_callback=None,
        initial_alpha=0.01,
        anneal_start_epoch=24,
        hard_start_epoch=27,
    ):
        super().__init__()
        self.checkpoint_callback = checkpoint_callback
        self.initial_alpha = float(initial_alpha)
        self.anneal_start_epoch = anneal_start_epoch
        self.hard_start_epoch = hard_start_epoch

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.anneal_start_epoch:
            new_alpha = self.initial_alpha
        elif epoch >= self.hard_start_epoch:
            new_alpha = 0.0
        else:
            span = max(1, self.hard_start_epoch - self.anneal_start_epoch)
            progress = (epoch - self.anneal_start_epoch) / span
            new_alpha = self.initial_alpha * (1.0 - progress)

        self.model.set_alpha_leak(new_alpha)

        # Reset best tracker once hard ClippedReLU starts so saved weights match Rust 100%
        if epoch == self.hard_start_epoch and self.checkpoint_callback is not None:
            self.checkpoint_callback.best = float("inf")
            print(f"[Activation] Epoch {epoch + 1}: Resetting checkpoint best for HARD ClippedReLU phase")

        mode = "HARD ClippedReLU" if new_alpha == 0.0 else f"Leaky (alpha={new_alpha:.5f})"
        print(f"[Activation] Epoch {epoch + 1}: {mode}")

# =========================================================================
# COMPLETED REWRITTEN NEWBOB SCHEDULER CALLBACK
# =========================================================================
class NewbobLearningRateScheduler(keras.callbacks.Callback):
    """
    Curriculum-Aware NNUE Newbob Learning Rate Scheduler.
    Holds `initial_lr` steady while `SmoothPositionDecayCallback` ramps up,
    then decays LR by `decay_factor` when `val_close_position_error` plateaus.
    """
    def __init__(
        self,
        initial_lr=1.0e-3,
        decay_factor=0.5,
        threshold=0.15,
        min_lr=1.0e-5,
        start_decay_epoch=8,
        patience=2,
        monitor="val_close_position_error",
        verbose=1,
    ):
        super().__init__()
        self.initial_lr = initial_lr
        self.decay_factor = decay_factor
        self.threshold = threshold
        self.min_lr = min_lr
        self.start_decay_epoch = start_decay_epoch
        self.patience = patience
        self.monitor = monitor
        self.verbose = verbose

        self.best_metric = np.inf
        self.current_lr = initial_lr
        self.wait = 0

    def on_train_begin(self, logs=None):
        if hasattr(self.model.optimizer, "learning_rate"):
            self.model.optimizer.learning_rate.assign(self.initial_lr)
            self.current_lr = self.initial_lr
        if self.verbose > 0:
            print(f"\n[Newbob] Training initiated. Initial LR: {self.current_lr:.1e} (LR decay locked until Epoch {self.start_decay_epoch + 1})")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        metric_val = logs.get(self.monitor)

        if metric_val is None:
            if self.verbose > 0:
                print(f"\n[Newbob Warning] '{self.monitor}' not found in logs for epoch {epoch + 1}. Skipping step.")
            return

        # Track best metric continuously, but do not decay LR while curriculum is still ramping
        if (epoch + 1) <= self.start_decay_epoch:
            if metric_val < self.best_metric:
                self.best_metric = metric_val
            if self.verbose > 0:
                print(
                    f"\n[Newbob Warmup/Ramp] Epoch {epoch + 1}/{self.start_decay_epoch}: "
                    f"{self.monitor}={metric_val:.4f} (Best={self.best_metric:.4f}). Holding LR at {self.current_lr:.1e}"
                )
            return

        improvement = self.best_metric - metric_val

        if improvement > self.threshold:
            self.best_metric = metric_val
            self.wait = 0
            if self.verbose > 0:
                print(
                    f"\n[Newbob] {self.monitor} improved by {improvement:.4f} (Threshold: {self.threshold}). "
                    f"New best: {self.best_metric:.4f}. Keeping LR: {self.current_lr:.1e}"
                )
        else:
            self.wait += 1
            if self.wait < self.patience:
                if self.verbose > 0:
                    print(
                        f"\n[Newbob Wait] Improvement ({improvement:.4f}) <= threshold ({self.threshold}). "
                        f"Patience {self.wait}/{self.patience}. Keeping LR: {self.current_lr:.1e}"
                    )
                return

            self.wait = 0
            old_lr = self.current_lr
            new_lr = max(old_lr * self.decay_factor, self.min_lr)

            if new_lr >= old_lr:
                if self.verbose > 0:
                    print(f"\n[Newbob] Plateau detected, LR locked at min_lr boundary: {self.min_lr:.1e}")
            else:
                self.current_lr = new_lr
                if hasattr(self.model.optimizer, "learning_rate"):
                    self.model.optimizer.learning_rate.assign(self.current_lr)

                if self.verbose > 0:
                    print(
                        f"\n[Newbob Plateau] {self.monitor} stalled ({improvement:.4f} <= {self.threshold}) for {self.patience} epochs. "
                        f"Decaying LR from {old_lr:.1e} to {self.current_lr:.1e}"
                    )

# --- Export NNUE Weights for Rust ---
def export_dense_nnue_v2_for_rust(model, file_path="nnue_weights_v2.bin", use_screlu=False):
    """
    Serializes the `(22532 -> 1024) x 2 -> 1 x 8` StockfishNNUE Keras model into
    the exact binary byte layout expected by Rust `NnueNetwork::load_from_file`:
      1. l1_weights:     [22532, 1024] i16
      2. output_weights: [8, 2048]     i8
      3. output_biases:  [8]           i32
    """
    with open(file_path, "wb") as f:
        print("--- Commencing NNUE v2 Weight Quantization & Serialization for Rust ---")

        # 1. Accumulator Layer: [22532, 1024] -> i16
        # Slice [1 : INPUT_FEATURES + 1] skips padding index 0
        acc_layer = model.get_layer("accumulator_layer")
        embedding_weights = acc_layer.get_weights()[0]

        w1_real = embedding_weights[1 : INPUT_FEATURES + 1, :]
        assert w1_real.shape == (INPUT_FEATURES, HIDDEN_SIZE), f"Unexpected L1 shape: {w1_real.shape}"

        w1_quant = np.ascontiguousarray(np.clip(np.round(w1_real * QA), -32768, 32767)).astype(np.int16)
        f.write(w1_quant.tobytes())
        print(f"-> Accumulator Layer serialized. Shape: {w1_quant.shape} | dtype: i16 | bytes: {w1_quant.nbytes}")

        # 2. Output Bucket Layer: Keras Dense(8) has kernel [2048, 8] and bias [8]
        # Transpose kernel to [8, 2048] so each bucket row is contiguous in Rust memory!
        out_layer = model.get_layer("output_buckets")
        w_out, b_out = out_layer.get_weights()
        assert w_out.shape == (HIDDEN_SIZE * 2, NUM_BUCKETS), f"Unexpected output weight shape: {w_out.shape}"
        assert b_out.shape == (NUM_BUCKETS,), f"Unexpected output bias shape: {b_out.shape}"

        # Fold `EVAL_SCALE` (360.0) and right-shift compensation (`1024` for `>> 10`) into the
        # quantized weights & biases so Rust only needs a single `(sum >> 10) as i16`!
        #
        # Math check:
        #   In Keras:   eval_cp = (dot(act, w_out) + b_out) * 360.0
        #   In Rust:    act_q = round(act * act_scale), where act_scale = QA (CReLU) or QA^2 (SCReLU)
        #               w_q   = round(w_out * weight_scale)
        #               b_q   = round(b_out * act_scale * weight_scale)
        #               eval_cp = (dot(act_q, w_q) + b_q) >> 10
        #   Therefore:  (act_scale * weight_scale) / 1024.0 == 360.0
        act_scale = (QA * QA) if use_screlu else QA
        weight_scale = (EVAL_SCALE * 1024.0) / act_scale

        # Warn if any output weight saturates i8 [-128, 127]
        max_scaled_w = np.max(np.abs(w_out * weight_scale))
        if max_scaled_w > 127.0:
            print(f"[WARNING] Max scaled output weight is {max_scaled_w:.2f} (> 127.0); consider increasing right-shift!")

        w_out_quant = np.ascontiguousarray(np.clip(np.round(w_out.T * weight_scale), -128, 127)).astype(np.int8)
        b_out_quant = np.ascontiguousarray(np.round(b_out * act_scale * weight_scale)).astype(np.int32)

        f.write(w_out_quant.tobytes())
        f.write(b_out_quant.tobytes())

        print(f"-> Output Weights serialized.    Shape: {w_out_quant.shape} | dtype: i8  | bytes: {w_out_quant.nbytes}")
        print(f"-> Output Biases serialized.     Shape: {b_out_quant.shape} | dtype: i32 | bytes: {b_out_quant.nbytes}")

    total_bytes = w1_quant.nbytes + w_out_quant.nbytes + b_out_quant.nbytes
    print(f"\n[SUCCESS] NNUE v2 binary written to '{file_path}' ({total_bytes:,} bytes total)")

def centipawn_probability_mse_loss(y_true, y_pred):
    """
    Tuned for your 32-neuron bottleneck outputting CENTIPAWN units.
    Ensures gradients heavily prioritize precision between -200 and +200 centipawns.
    """
    SF_SCALE = 360.0 
    
    # Mathematical conversion factor: ln(10) / 360.0
    # 2.30258509299 / 360.0 ≈ 0.00639607
    scale_factor = 2.30258509299 / SF_SCALE
    
    y_true_float = keras.ops.cast(y_true, "float32")
    y_pred_float = keras.ops.cast(y_pred, "float32")
    
    y_true_prob = keras.ops.sigmoid(y_true_float * scale_factor)
    y_pred_prob = keras.ops.sigmoid(y_pred_float * scale_factor)
    
    # 2.5 exponent for sharper tactical/positional precision
    diff = keras.ops.abs(y_true_prob - y_pred_prob) + 1e-7
    return keras.ops.mean(keras.ops.power(diff, 2.5))

def close_position_error_all(y_true, y_pred):
    """
    Calculates Mean Absolute Error only for Non-Mate positions evaluating 
    within standard tactical play boundaries (up to 1000 centipawns / 10 pawns).
    """
    y_true_float = keras.ops.cast(y_true, "float32")
    y_pred_float = keras.ops.cast(y_pred, "float32")

    # 1. Compute raw absolute error per position
    raw_error = keras.ops.abs(y_true_float - y_pred_float)
    
    # 2. Create a mask for positions within the 0 to 1000 centipawn range (absolute value)
    is_close_position = keras.ops.abs(y_true_float) <= 1000.0
    mask = keras.ops.cast(is_close_position, "float32")
    
    # 3. Filter the error using the mask
    masked_error = raw_error * mask
    
    # 4. Compute the mean using only the valid filtered positions
    total_error = keras.ops.sum(masked_error)
    valid_count = keras.ops.sum(mask)
    
    # Avoid division by zero if a batch happens to contain zero close positions
    return total_error / (valid_count + 1e-8)

def close_position_error(y_true, y_pred):
    """
    Calculates MAE only for critical competitive positions with a true evaluation 
    between 0 and 250 centipawns (2.5 pawns), where engine choice matters most.
    """
    y_true_float = keras.ops.cast(y_true, "float32")
    y_pred_float = keras.ops.cast(y_pred, "float32")

    # 1. Compute raw absolute error per position
    raw_error = keras.ops.abs(y_true_float - y_pred_float)
    
    # 2. Create a mask for positions within the 0 to 150 centipawn range (absolute value)
    is_close_position = keras.ops.abs(y_true_float) <= 150.0
    mask = keras.ops.cast(is_close_position, "float32")
    
    # 3. Filter the error using the mask
    masked_error = raw_error * mask
    
    # 4. Compute the mean using only the valid filtered positions
    total_error = keras.ops.sum(masked_error)
    valid_count = keras.ops.sum(mask)
    
    # Avoid division by zero if a batch happens to contain zero close positions
    return total_error / (valid_count + 1e-8)

def train_nnue_on_fens():
    # Setup Model
    model = StockfishNNUE(input_features=INPUT_FEATURES, scale_max=SCALE_MAX)

    # 2. Bind directly to your engineered AdamW
    STEPS_PER_EPOCH, VALIDATION_PER_EPOCH = compute_dynamic_epoch_geometry(
        train_dir="./balanced_shards/training",
        val_dir="./balanced_shards/validation",
        batch_size=BATCH_SIZE
    )
    
    stockfish_optimizer = keras.optimizers.AdamW(
        learning_rate=1.0e-3,
        weight_decay=1e-5,
        epsilon=1e-5,
        global_clipnorm=1.0 
    )

    model.compile(
        optimizer=stockfish_optimizer,
        loss=centipawn_probability_mse_loss,
        metrics=[close_position_error_all, close_position_error]
    )

    train_dir, val_dir = get_local_shard_directories()
    optimal_train_workers = 7
    
    # 1. Instantiate both managers with identical lowercase tracking keys
    train_manager = InfiniteConveyorDatasetManager(
        shard_directory=train_dir, 
        shard_pattern="*.parquet", 
        num_workers=optimal_train_workers, 
        queue_size=32, 
        batch_size=BATCH_SIZE, 
        name="training"
    )
    val_manager = InfiniteConveyorDatasetManager(
        shard_directory=val_dir, 
        shard_pattern="*.parquet", 
        num_workers=2,
        queue_size=32, 
        batch_size=BATCH_SIZE, 
        name="validation"  
    )

    # 2. Named generator bindings (No loops, no inline lambdas)
    def train_generator_wrapper():
        return train_manager.generator_fn()

    def val_generator_wrapper():
        return val_manager.generator_fn()

    decay_strength = tf.Variable(0.0, dtype=tf.float32, trainable=False)
    def vectorized_batch_filter(features, targets):
        # targets shape: (BATCH_SIZE, 1) -> abs_y shape: (BATCH_SIZE,)
        abs_y = tf.abs(tf.squeeze(targets, axis=-1))

        # Matches SmoothPositionDecayCallback (scale_cp=260.0, power=4.0, tail_floor=0.015):
        # At Strength=1.00: ~100cp=0.98 | ~225cp=0.65 | ~400cp=0.16 | ~750cp=0.029
        base_curve = 0.015 + 0.985 / (1.0 + tf.pow(abs_y / 260.0, 4.0))
        keep_prob = 1.0 - decay_strength * (1.0 - base_curve)
        mask = tf.random.uniform(tf.shape(keep_prob)) < keep_prob

        return (
            {
                "active_features": tf.boolean_mask(features["active_features"], mask),
                "passive_features": tf.boolean_mask(features["passive_features"], mask),
            },
            tf.boolean_mask(targets, mask),
        )

    def get_fresh_train_dataset():
        return (
            tf.data.Dataset.from_generator(
                generator=train_generator_wrapper,
                output_signature=(
                    {
                        "active_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                        "passive_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                    },
                    tf.TensorSpec(shape=(BATCH_SIZE, 1), dtype=tf.float32),
                ),
            )
            .map(vectorized_batch_filter, num_parallel_calls=tf.data.AUTOTUNE)
            .rebatch(BATCH_SIZE, drop_remainder=True)
            .prefetch(tf.data.AUTOTUNE)
        )


    def get_fresh_val_dataset():
        return (
            tf.data.Dataset.from_generator(
                generator=val_generator_wrapper,
                output_signature=(
                    {
                        "active_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                        "passive_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                    },
                    tf.TensorSpec(shape=(BATCH_SIZE, 1), dtype=tf.float32),
                ),
            )
            .prefetch(tf.data.AUTOTUNE)
        )

    # 4. Instantiate static, backend-agnostic dataset graphs
    train_dataset = get_fresh_train_dataset()
    val_dataset = get_fresh_val_dataset()

    print(f"\n--- Model compilation complete. Commencing Training with {optimal_train_workers} Workers ---")

    # 5. Core callback lifecycle infrastructure
    checkpoint_path = "best_chess_nnue.keras"
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_close_position_error',
        mode='min',
        save_best_only=True,
        verbose=1
    )

    cleanup_cb = AggressiveMemoryCleanup()

    newbob_callback = NewbobLearningRateScheduler(
        initial_lr=1.0e-3,
        decay_factor=0.5,
        threshold=0.15,
        min_lr=1.0e-5,
        start_decay_epoch=8,
        patience=2,
        monitor="val_close_position_error",
        verbose=1,
    )

    smooth_decay_cb = SmoothPositionDecayCallback(
        decay_strength_var=decay_strength,
        warmup_epochs=3,
        decay_epochs=15,
        verbose=1
    )

    leak_annealing_cb = LeakAnnealingCallback(
        checkpoint_callback=checkpoint_cb,
        initial_alpha=0.01,
        anneal_start_epoch=19,
        hard_start_epoch=22,
    )

    # 6. Fit Execution: Runs perfectly synchronized across all 30 epochs
    model.fit(
        train_dataset,
        epochs=TOTAL_EPOCHS,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_data=val_dataset,
        validation_steps=VALIDATION_PER_EPOCH,
        shuffle=False, 
        callbacks=[leak_annealing_cb, smooth_decay_cb, newbob_callback, checkpoint_cb, cleanup_cb]
    )

    print("\nTraining complete. Terminating background workers cleanly...")
    train_manager.stop_epoch_stream()
    val_manager.stop_epoch_stream()

    return model

if __name__ == "__main__":
    # Ensure system multiprocessing primitives initialize cleanly across Windows/Linux architectures
    import multiprocessing as mp
    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass  # Method already assigned by context execution

    # Execute full pipeline initialization
    trained_model = train_nnue_on_fens()

    # Export the Model
    export_dense_nnue_for_rust(trained_model, BIN_SAVE_PATH)
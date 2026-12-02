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
TOTAL_EPOCHS = 5

# Mixed Data Sets
CLEAN_DATASET_DIR = "./balanced_shards" 
BIN_SAVE_PATH = "nnue_q_search_weights.bin"

NNUE_WEIGHT_PATH = "nnue_weights.bin"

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

class L1Classifier(Model):
    def __init__(
        self,
        input_features,
        nnue_path="nnue_weights.bin",
        scale_max=1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_features = input_features
        self.nnue_path = nnue_path
        self.scale_max = scale_max
        self.max_active_features = MAX_ACTIVE_FEATURES

        # --- Load Frozen Accumulator ---
        acc_elements = self.input_features * 256
        acc_bytes = acc_elements * 2

        with open(self.nnue_path, "rb") as f:
            raw_bytes = f.read(acc_bytes)

        if len(raw_bytes) != acc_bytes:
            raise ValueError(
                f"Expected {acc_bytes} bytes for accumulator in {self.nnue_path}, got {len(raw_bytes)}"
            )

        w1_quant = np.frombuffer(raw_bytes, dtype=np.int16).reshape((self.input_features, 256))
        w1_real = w1_quant.astype(np.float32) / 128.0

        full_embedding = np.zeros((self.input_features + 1, 256), dtype=np.float32)
        full_embedding[1 : self.input_features + 1, :] = w1_real

        self.embedding_layer = layers.Embedding(
            input_dim=self.input_features + 1,
            output_dim=256,
            mask_zero=True,
            embeddings_initializer=keras.initializers.Constant(full_embedding),
            trainable=False,
            name="accumulator_layer",
        )

        self.concat = layers.Concatenate(name="perspective_multiplex")
        hidden_init = keras.initializers.HeNormal(seed=42)

        # L1-Resident Head: 512 -> 16 -> 32 -> 1 (8,932 bytes / 8.72 KB int8 weights)
        self.dense2 = layers.Dense(
            16,
            activation=None,
            use_bias=True,
            kernel_initializer=hidden_init,
            name="l1_hidden_layer_1",
        )
        self.dense3 = layers.Dense(
            32,
            activation=None,
            use_bias=True,
            kernel_initializer=hidden_init,
            name="l1_hidden_layer_2",
        )
        self.noisy_gate = layers.Dense(
            1,
            activation=None,
            use_bias=True,
            kernel_initializer=hidden_init,
            bias_initializer="zeros",
            name="noisy_gate",
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "input_features": self.input_features,
                "nnue_path": self.nnue_path,
                "scale_max": self.scale_max,
            }
        )
        return config

    def call(self, inputs, training=False):
        active_input = inputs["active_features"]
        passive_input = inputs["passive_features"]

        a_mask = keras.ops.expand_dims(keras.ops.cast(active_input != 0, "float32"), -1)
        p_mask = keras.ops.expand_dims(keras.ops.cast(passive_input != 0, "float32"), -1)

        a_embed = self.embedding_layer(active_input) * a_mask
        p_embed = self.embedding_layer(passive_input) * p_mask

        # Hard clip frozen accumulator to [0.0, 1.0]
        a_act = keras.ops.clip(keras.ops.sum(a_embed, axis=1), 0.0, self.scale_max)
        p_act = keras.ops.clip(keras.ops.sum(p_embed, axis=1), 0.0, self.scale_max)

        merged = self.concat([a_act, p_act])  # 512 features

        # Clipped ReLU [0.0, 1.0] for exact 1:1 parity with Rust u8/i16 SIMD
        x2_act = keras.ops.clip(self.dense2(merged), 0.0, self.scale_max)
        x3_act = keras.ops.clip(self.dense3(x2_act), 0.0, self.scale_max)

        return self.noisy_gate(x3_act)  # Raw logits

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

# --- Export L1-Resident Classifier Weights for Rust ---
def export_l1_classifier_for_rust(model, file_path="l1_classifier.nnue"):
    with open(file_path, "wb") as f:
        # 1. Hidden Layer 1 (512 -> 16)
        # Input: u8/i16 (scale 128) | Weights: i8 (scale 32) | Bias: i32 (scale 4096)
        # Rust: Shift Right by 7 (>> 7) and clip to [0, 32]
        layer1 = model.get_layer("l1_hidden_layer_1")
        w1, b1 = layer1.get_weights()
        w1_quant = np.ascontiguousarray(np.clip(np.round(w1.T * 32.0), -128, 127).astype(np.int8))
        b1_quant = np.round(b1 * 4096.0).astype(np.int32)
        f.write(w1_quant.tobytes())
        f.write(b1_quant.tobytes())

        # 2. Hidden Layer 2 (16 -> 32)
        # Input: u8/i16 (scale 32) | Weights: i8 (scale 32) | Bias: i32 (scale 1024)
        # Rust: Shift Right by 5 (>> 5) and clip to [0, 32]
        layer2 = model.get_layer("l1_hidden_layer_2")
        w2, b2 = layer2.get_weights()
        w2_quant = np.ascontiguousarray(np.clip(np.round(w2.T * 32.0), -128, 127).astype(np.int8))
        b2_quant = np.round(b2 * 1024.0).astype(np.int32)
        f.write(w2_quant.tobytes())
        f.write(b2_quant.tobytes())

        # 3. Output Layer (32 -> 1)
        # Input: u8/i16 (scale 32) | Weights: i8 (scale 32) | Bias: i32 (scale 1024)
        # Rust: Raw i32 sum is (logit * 1024). No final shift needed!
        output_layer = model.get_layer("noisy_gate")
        w3, b3 = output_layer.get_weights()
        w3_quant = np.ascontiguousarray(np.clip(np.round(w3.T * 32.0), -128, 127).astype(np.int8))
        b3_quant = np.round(b3 * 1024.0).astype(np.int32)
        f.write(w3_quant.tobytes())
        f.write(b3_quant.tobytes())

    print(f"[SUCCESS] L1 Classifier (8,932 bytes / 8.72 KB) written to: {file_path}")

class LogitRecall(keras.metrics.Recall):
    def __init__(self, threshold=0.5, name="recall", **kwargs):
        super().__init__(thresholds=threshold, name=name, **kwargs)

    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(y_true, tf.sigmoid(y_pred), sample_weight)

class LogitSkippedRate(keras.metrics.Metric):
    def __init__(self, threshold=0.10, name="skip_rate", **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.skipped = self.add_weight(name="skipped", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        probs = tf.sigmoid(y_pred)
        is_skipped = tf.cast(probs <= self.threshold, tf.float32)
        self.skipped.assign_add(tf.reduce_sum(is_skipped))
        self.total.assign_add(tf.cast(tf.size(y_pred), tf.float32))

    def result(self):
        return self.skipped / self.total

def train_nnue_on_fens():
    # Setup Model
    model = L1Classifier(
        input_features=INPUT_FEATURES,
        nnue_path="nnue_weights.bin",
        scale_max=SCALE_MAX,
    )

    # 2. Bind directly to your engineered AdamW
    STEPS_PER_EPOCH, VALIDATION_PER_EPOCH = compute_dynamic_epoch_geometry(
        train_dir="./balanced_shards/training",
        val_dir="./balanced_shards/validation",
        batch_size=BATCH_SIZE
    )

    total_steps = STEPS_PER_EPOCH * TOTAL_EPOCHS
    warmup_steps = 2000

    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-5,
        decay_steps=total_steps - warmup_steps,
        warmup_target=3e-3,
        warmup_steps=warmup_steps,
        alpha=1e-5 / 3e-3,
    )

    optimizer = keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-5,
    )

    model.compile(
        optimizer=optimizer,
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[
            keras.metrics.BinaryAccuracy(threshold=0.0, name="acc"),
            keras.metrics.AUC(from_logits=True, curve="PR", name="pr_auc"),
        ],
    )

    train_dir, val_dir = get_local_shard_directories()
    optimal_train_workers = 6
    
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

    def get_fresh_train_dataset():
        return tf.data.Dataset.from_generator(
            generator=train_generator_wrapper,
            output_signature=(
                {
                    "active_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                    "passive_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                },
                tf.TensorSpec(shape=(BATCH_SIZE, 1), dtype=tf.float32)
            )
        ).repeat().prefetch(tf.data.AUTOTUNE)
    
    def get_fresh_val_dataset():
        return tf.data.Dataset.from_generator(
            generator=val_generator_wrapper,
            output_signature=(
                {
                    "active_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                    "passive_features": tf.TensorSpec(shape=(BATCH_SIZE, MAX_ACTIVE_FEATURES), dtype=tf.int16),
                },
                tf.TensorSpec(shape=(BATCH_SIZE, 1), dtype=tf.float32)
            )
        ).repeat().prefetch(tf.data.AUTOTUNE) 

    # 4. Instantiate static, backend-agnostic dataset graphs
    train_dataset = get_fresh_train_dataset()
    val_dataset = get_fresh_val_dataset()

    print(f"\n--- Model compilation complete. Commencing Training with {optimal_train_workers} Workers ---")

    # 5. Core callback lifecycle infrastructure
    checkpoint_path = "best_q_search_nnue.keras"
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_loss',
        save_best_only=False,
        verbose=1
    )

    cleanup_cb = AggressiveMemoryCleanup()

    # 6. Fit Execution: Runs perfectly synchronized across all 30 epochs
    model.fit(
        train_dataset,
        epochs=TOTAL_EPOCHS,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_data=val_dataset,
        validation_steps=VALIDATION_PER_EPOCH,
        shuffle=False, 
        callbacks=[checkpoint_cb, cleanup_cb]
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
    export_l1_classifier_for_rust(trained_model, BIN_SAVE_PATH)
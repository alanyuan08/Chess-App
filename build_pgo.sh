#!/usr/bin/env bash
set -euo pipefail

# --- Configuration ---
CRATE_DIR="rust_compute"
BIN_NAME="uci"
PGO_DIR="$(pwd)/.pgo-data"
THREADS=8
HASH_MB=1024

echo "=== 1/4: Preparing PGO directory & verifying llvm-profdata ==="
rm -rf "$PGO_DIR"
mkdir -p "$PGO_DIR"

if [ -x "/opt/homebrew/opt/llvm/bin/llvm-profdata" ]; then
    LLVM_PROFDATA="/opt/homebrew/opt/llvm/bin/llvm-profdata"
elif command -v xcrun >/dev/null 2>&1; then
    LLVM_PROFDATA="$(xcrun --find llvm-profdata)"
else
    SYSROOT=$(rustc --print sysroot)
    HOST=$(rustc -vV | grep '^host:' | awk '{print $2}')
    LLVM_PROFDATA="$SYSROOT/lib/rustlib/$HOST/bin/llvm-profdata"
fi

if [[ ! -x "$LLVM_PROFDATA" ]]; then
    rustup component add llvm-tools
fi

echo "Using llvm-profdata at: $LLVM_PROFDATA"

echo "=== 2/4: Compiling instrumented UCI binary ==="
(
    cd "$CRATE_DIR"
    RUSTFLAGS="-C target-cpu=native -C profile-generate=$PGO_DIR" \
        cargo build --release --bin "$BIN_NAME"
)

BIN_PATH="$CRATE_DIR/target/release/$BIN_NAME"

echo "=== 3/4: Running representative multi-threaded UCI workload ==="
# Sleep 10.5s after each `go movetime 10000` so stdin doesn't send `ucinewgame`/`quit`
# and abort the search before it finishes!
{
    echo "uci"
    echo "setoption name Hash value $HASH_MB"
    echo "setoption name Threads value $THREADS"
    echo "isready"
    sleep 1

    echo "ucinewgame"
    echo "position startpos"
    echo "go movetime 40000"
    sleep 40.5

    echo "ucinewgame"
    echo "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    echo "go movetime 40000"
    sleep 40.5

    echo "ucinewgame"
    echo "position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
    echo "go movetime 40000"
    sleep 40.5

    echo "ucinewgame"
    echo "position fen r2q1rk1/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9"
    echo "go movetime 40000"
    sleep 40.5

    echo "quit"
} | "$BIN_PATH"

echo "=== 4/4: Merging PGO profiles & building final optimized binary ==="
MERGED_PROF="$PGO_DIR/merged.profdata"
"$LLVM_PROFDATA" merge -o "$MERGED_PROF" "$PGO_DIR"/*.profraw

(
    cd "$CRATE_DIR"
    RUSTFLAGS="-C target-cpu=native -C profile-use=$MERGED_PROF -C llvm-args=-pgo-warn-missing-function" \
        cargo build --release --bin "$BIN_NAME"
)

echo "=== Done! Final PGO-optimized binary ready at: $BIN_PATH ==="
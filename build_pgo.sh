#!/usr/bin/env bash
set -euo pipefail

# --- Configuration ---
CRATE_DIR="rust_compute"
BIN_NAME="uci"
PGO_DIR="$(pwd)/.pgo-data"
THREADS=8
HASH_MB=256

echo "=== 1/4: Preparing PGO directory & verifying llvm-profdata ==="
rm -rf "$PGO_DIR"
mkdir -p "$PGO_DIR"

# Locate llvm-profdata (check rustup sysroot first, fallback to macOS Xcode tools)
SYSROOT=$(rustc --print sysroot)
HOST=$(rustc -vV | grep '^host:' | awk '{print $2}')
LLVM_PROFDATA="$SYSROOT/lib/rustlib/$HOST/bin/llvm-profdata"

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
# Feeds realistic opening, middlegame (Kiwipete), tactical, and endgame positions
# using your exact 8-thread Lazy SMP & 256MB TT settings so branch weights match real games.
"$BIN_PATH" <<EOF
uci
setoption name Hash value $HASH_MB
setoption name Threads value $THREADS
isready
ucinewgame
position startpos
go movetime 3000
ucinewgame
position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1
go movetime 3000
ucinewgame
position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1
go movetime 2500
ucinewgame
position fen r2q1rk1/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9
go movetime 2500
quit
EOF

echo "=== 4/4: Merging profile data & compiling final PGO binary ==="
if [[ -x "/opt/homebrew/opt/llvm/bin/llvm-profdata" ]]; then
    LLVM_PROFDATA="/opt/homebrew/opt/llvm/bin/llvm-profdata"
elif command -v llvm-profdata >/dev/null 2>&1; then
    LLVM_PROFDATA=$(command -v llvm-profdata)
else
    echo "Installing Homebrew LLVM for matching llvm-profdata..."
    brew install llvm
    LLVM_PROFDATA="/opt/homebrew/opt/llvm/bin/llvm-profdata"
fi

"$LLVM_PROFDATA" merge -o "$PGO_DIR/merged.profdata" "$PGO_DIR"/*.profraw

(
    cd "$CRATE_DIR"
    RUSTFLAGS="-C target-cpu=native -C profile-use=$PGO_DIR/merged.profdata -C llvm-args=-pgo-warn-missing-function" \
        cargo build --release --bin "$BIN_NAME"
)

echo "=== PGO Build Complete! ==="
echo "UCI binary:  $BIN_PATH"
echo "PGO profile: $PGO_DIR/merged.profdata (ready for maturin develop --release)"
#!/bin/bash
set -e

PGO_DIR="$(pwd)/.pgo-data"
LLVM_PROFDATA="/opt/homebrew/opt/llvm/bin/llvm-profdata"

if [ ! -f "$LLVM_PROFDATA" ]; then
    brew install llvm
fi

# 1. Activate virtual environment
source .venv/bin/activate

# 2. Create directory and remove ONLY old .profraw files (keep previous merged.profdata safe)
mkdir -p "$PGO_DIR"
rm -f "$PGO_DIR"/*.profraw

# 3. Build instrumented Rust extension
RUSTFLAGS="-C target-cpu=native -C profile-generate=$PGO_DIR" maturin develop --release

# 4. Run your chess UI (play a few moves, then close the window cleanly)
python chessApp.py "$@"
sleep 1

# 5. Verify new .profraw files were generated
if ! ls "$PGO_DIR"/*.profraw 1> /dev/null 2>&1; then
    echo "Error: No .profraw files created in $PGO_DIR."
    exit 1
fi

# 6. Merge new .profraw files (overwriting merged.profdata only once merge succeeds)
"$LLVM_PROFDATA" merge -o "$PGO_DIR/merged.profdata" "$PGO_DIR"/*.profraw

# 7. Rebuild final PGO-optimized Rust extension
RUSTFLAGS="-C target-cpu=native -C profile-use=$PGO_DIR/merged.profdata" maturin develop --release

echo "PGO-optimized Rust extension installed!"
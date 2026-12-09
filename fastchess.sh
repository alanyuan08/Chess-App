#!/bin/bash
set -e

# 1. Check if ./fastchess exists; if not, clone & compile Disservin/fastchess
if [ ! -f "./fastchess" ]; then
    echo "fastchess binary not found — cloning and compiling..."
    rm -rf fastchess_repo
    git clone --depth 1 "https://github.com""/Disservin/fastchess.git" fastchess_repo
    make -C fastchess_repo -j"$(sysctl -n hw.ncpu)"
    cp fastchess_repo/fastchess ./fastchess
    chmod +x ./fastchess
fi

# 2. Activate venv so macOS resolves Python framework symbols for PyO3
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

# 3. Activate and Install
source .venv/bin/activate
pip install --upgrade pip
pip install .

# 4. Build the standalone native UCI binary
cd rust_compute
RUSTFLAGS="-C target-cpu=native" maturin develop --release
cd ..

# 5. Run Fastchess compliance test from APP_DIR so relative MODEL_PATH paths resolve
./fastchess --compliance ./rust_compute/target/release/uci
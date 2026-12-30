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
PGO_PROFILE="$(pwd)/.pgo-data/merged.profdata"
(
    cd rust_compute
    PYO3_PYTHON="$(which python3)" RUSTFLAGS="-C target-cpu=native -C profile-use=$PGO_PROFILE" cargo build --release --bin uci
)

# 1. Shallow-clone Stockfish's official books repository
git clone --depth 1 "https://github.com/official-stockfish/books.git" /tmp/sf_books

# 2. Extract UHO_Lichess_4852_v1.epd into your chessApp folder and clean up
unzip -o /tmp/sf_books/UHO_Lichess_4852_v1.epd.zip -d .
rm -rf /tmp/sf_books

# Run 100 games (50 openings x 2 colors) in Fastchess
./fastchess \
  -engine cmd=./rust_compute/target/release/uci dir="$(pwd)" name="AlanBot" option.Hash=512 option.Threads=8 \
  -engine cmd="$(which stockfish)" name="SF_3000" option.Hash=512 option.Threads=8 option.UCI_LimitStrength=true option.UCI_Elo=3000 \
  -each tc=10+0.1 proto=uci \
  -openings file=UHO_Lichess_4852_v1.epd format=epd order=random \
  -rounds 5 -repeat \
  -concurrency 1 \
  -pgnout file=alanbot_vs_sf3000.pgn \
  -recover

  
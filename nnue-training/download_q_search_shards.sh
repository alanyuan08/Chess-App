#!/bin/bash
# Exit immediately if any command fails
set -e

START_YEAR=2013
END_YEAR=2019

START_MONTH=1
END_MONTH=12

# Configuration
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
DATA_DIR="$SCRIPT_DIR/data"
mkdir -p "$DATA_DIR"

BASE_URL="https://huggingface.co/datasets/Lichess/fishnet-evals/resolve/main"

echo "=== Downloading Lichess fishnet-evals shards for $START_YEAR..$END_YEAR (months $START_MONTH..$END_MONTH) ==="

for year in $(seq "$START_YEAR" "$END_YEAR"); do
    echo "--- Processing Year: $year ---"
    for month in $(seq -f "%02g" "$START_MONTH" "$END_MONTH"); do
        FILENAME="standard_rated_${year}_${month}.parquet"
        URL="$BASE_URL/$FILENAME"
        DEST="$DATA_DIR/$FILENAME"
        PART_DEST="${DEST}.part"

        if [ -f "$DEST" ]; then
            echo "[SKIP] $FILENAME already exists locally in data/."
            continue
        fi

        echo "Streaming $FILENAME down from Hugging Face..."
        # Download to a .part file first so interrupted downloads are never mistaken for complete files
        if curl -L -C - --fail "$URL" -o "$PART_DEST"; then
            mv "$PART_DEST" "$DEST"
            echo "[SUCCESS] Saved $FILENAME cleanly."
        else
            echo "[MISS] $FILENAME not found on remote (or failed), skipping."
            rm -f "$PART_DEST"
        fi
    done
done

echo "Download complete for $START_YEAR..$END_YEAR! Files saved in: $DATA_DIR"

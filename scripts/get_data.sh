#!/bin/bash
# Download RepoRT and METLIN-SMRT into <repo>/data/ and build the graphs (preprocess_graph.py).
#   bash scripts/get_data.sh   (from any directory)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$REPO_ROOT/data"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# Clone RepoRT repository
if [ ! -d "RepoRT" ]; then
    git clone https://github.com/michaelwitting/RepoRT.git
else
    echo "RepoRT already cloned, skipping."
fi

# Download SMRT dataset (METLIN-SMRT: upstream for the conventional-TL baseline on GIN)
if [ ! -f "SMRT_dataset.sdf" ]; then
    wget https://figshare.com/ndownloader/files/18130625 -O SMRT_dataset.sdf
else
    echo "SMRT_dataset.sdf already exists, skipping."
fi

# Build the 2D molecular graphs
cd "$SCRIPT_DIR"
python preprocess_graph.py

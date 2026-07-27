#!/bin/bash
# Download and preprocess the RepoRT dataset.
# (SMRT is no longer used by the current method — its download is commented out below.)
# Data is stored at the repository root: <repo>/data/
#
# Usage: bash get_data.sh   (from any directory)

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

# Run preprocessing (2D graph only; 3D conformation/geom preprocessing removed — no 3D model)
cd "$SCRIPT_DIR"
python preprocess_graph.py

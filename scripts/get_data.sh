#!/bin/bash
# Download RepoRT and METLIN-SMRT into <repo>/data/ and build the graphs (preprocess_graph.py).
#   bash scripts/get_data.sh   (from any directory)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$REPO_ROOT/data"
REPO_RT_COMMIT="420b550eca799be282a69c5cd7c2911a1593cbfa"
SMRT_MD5="0d1986c56666d0ce4d23008c9279cc5b"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# Clone RepoRT repository
if [ ! -d "RepoRT" ]; then
    git clone https://github.com/michaelwitting/RepoRT.git
else
    echo "RepoRT already cloned, skipping."
fi
git -C RepoRT fetch origin "$REPO_RT_COMMIT"
git -C RepoRT checkout --detach "$REPO_RT_COMMIT"

# Download SMRT dataset (METLIN-SMRT: upstream for the conventional-TL baseline on GIN)
if [ ! -f "SMRT_dataset.sdf" ]; then
    wget https://figshare.com/ndownloader/files/18130625 -O SMRT_dataset.sdf.part
    python -c 'import hashlib, pathlib, sys; p = pathlib.Path(sys.argv[1]); actual = hashlib.md5(p.read_bytes()).hexdigest(); expected = sys.argv[2]; sys.exit(0 if actual == expected else f"MD5 mismatch for {p}: expected {expected}, got {actual}")' \
        SMRT_dataset.sdf.part "$SMRT_MD5"
    mv SMRT_dataset.sdf.part SMRT_dataset.sdf
else
    echo "SMRT_dataset.sdf already exists, skipping."
fi
python -c 'import hashlib, pathlib, sys; p = pathlib.Path(sys.argv[1]); actual = hashlib.md5(p.read_bytes()).hexdigest(); expected = sys.argv[2]; sys.exit(0 if actual == expected else f"MD5 mismatch for {p}: expected {expected}, got {actual}")' \
    SMRT_dataset.sdf "$SMRT_MD5"

# Build the 2D molecular graphs
cd "$SCRIPT_DIR"
python preprocess_graph.py

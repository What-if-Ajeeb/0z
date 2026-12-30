#!/usr/bin/env bash
# Placeholder downloader for public dumps (Wikipedia/Wikisource) used by the
# 0z dataset pipeline. Actual fetching logic lives in zero-data (P-data phase).
set -euo pipefail

DATA_DIR="${1:-data/raw}"
mkdir -p "$DATA_DIR"
echo "0z fetch_dumps: scaffold only — see crates/zero-data and configs/data/sources.toml"

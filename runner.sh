#!/usr/bin/env sh
set -eu

ROOT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
OUTPUT_DIR="$ROOT_DIR/outputs"

mkdir -p "$OUTPUT_DIR"
docker build --tag risk-aware-pm25-map "$ROOT_DIR"
docker run --rm -u "$(id -u):$(id -g)" -v "$OUTPUT_DIR":/results risk-aware-pm25-map

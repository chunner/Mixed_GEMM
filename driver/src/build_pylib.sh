#!/usr/bin/env bash
BUILD_DIR="./app"

echo "[INFO] Build dir is ${BUILD_DIR}"

python3 setup.py build_ext --build-lib ./app

echo "[INFO] Build complete."
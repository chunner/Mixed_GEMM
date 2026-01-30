#!/usr/bin/env bash
BUILD_DIR="./app"

echo "[INFO] Build dir is ${BUILD_DIR}"

python setup.py build_ext --build-lib ./app

echo "[INFO] Build complete."
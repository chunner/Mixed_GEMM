#!/usr/bin/env bash
BUILD_DIR="../python_api"

echo "[INFO] Build dir is ${BUILD_DIR}"

python3 setup.py build_ext --build-lib "${BUILD_DIR}"

echo "[INFO] Build complete."

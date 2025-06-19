#!/bin/bash
set -e
mkdir -p build
cd build
echo "Building project..."
echo "Running CMake to configure the project..."
cmake ..
echo "Building the project using make on $nproc threads..."
make -j$(nproc)
echo "Build complete."
cd ..
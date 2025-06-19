#!/bin/bash
set -e
cd build
echo "Building project..."
echo "Running CMake to configure the project..."
cmake ..
echo "Building the project using make on $nproc threads..."
make -j$(nproc)
echo "Build complete."
cd ..